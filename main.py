"""Full-scale RAD-A v1.0 runner (Table I benchmark on CelebA-HQ / FFHQ with --resume & multi-device sharding)."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from config import RADAConfig, REGION_NAMES
from rad_a.controller import compute_spatial_field
from rad_a.datasets import prepare_dataset_splits
from rad_a.device import empty_device_cache, get_device_summary, resolve_device_and_dtype
from rad_a.diffusion import RADADiffusionEngine
from rad_a.metrics import (
    RADAEvaluator,
    compute_fid_from_features,
    compute_identification_and_verification,
)
from rad_a.parser import SemanticFaceParser
from rad_a.steering import OnManifoldIdentitySteerer
from rad_a.visualize import save_teaser_grid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run full-scale standalone RAD-A v1.0 evaluation.")
    p.add_argument("--dataset", type=str, default="celebahq", choices=["celebahq", "ffhq", "custom"])
    p.add_argument("--local_dir", type=str, default=None, help="Optional local folder of face images.")
    p.add_argument("--max_images", type=int, default=None, help="Override full test size (default: 4852 CHQ / 4722 FFHQ).")
    p.add_argument("--start_idx", type=int, default=0, help="Shard start index for multi-laptop parallel runs.")
    p.add_argument("--end_idx", type=int, default=None, help="Shard end index (exclusive).")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "xpu", "mps", "cpu"])
    p.add_argument("--adaface_ckpt", type=str, default="", help="Optional TorchScript AdaFace checkpoint.")
    p.add_argument("--save_raw_images", action="store_true", help="Save all anonymized PNGs locally (gitignored).")
    p.add_argument("--resume", action="store_true", default=True, help="Resume from existing per_image_metrics.csv.")
    p.add_argument("--out_tag", type=str, default="", help="Optional output folder suffix (e.g., shard0).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RADAConfig(device=args.device, adaface_ckpt=args.adaface_ckpt, save_raw_images=args.save_raw_images)
    device, dtype = resolve_device_and_dtype(cfg.device)
    print(f"[RAD-A] Hardware: {get_device_summary(device)} | dtype={dtype}")

    default_test = cfg.celebahq_test_size if args.dataset == "celebahq" else cfg.ffhq_test_size
    test_size = args.max_images if args.max_images is not None else default_test

    dev_paths, test_paths = prepare_dataset_splits(
        dataset=args.dataset,
        data_root=cfg.data_root,
        dev_size=cfg.dev_gallery_size,
        test_size=test_size,
        image_size=cfg.image_size,
        local_dir=args.local_dir,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
    )
    print(f"[RAD-A] Dataset={args.dataset} | Dev gallery={len(dev_paths)} | Test shard={len(test_paths)}")

    suffix = f"_{args.out_tag}" if args.out_tag else ""
    out_dir = Path(cfg.results_root) / f"main_{args.dataset}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw_images"
    if cfg.save_raw_images:
        raw_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "per_image_metrics.csv"
    emb_path = out_dir / "embeddings_cache.npz"

    # Load existing completed rows & cached embeddings if resuming
    completed_ids = set()
    rows: List[Dict[str, object]] = []
    cached_arrays: Dict[str, List[np.ndarray]] = {
        k: [] for k in ["arc_orig", "arc_anon", "fn_orig", "fn_anon", "bb2_orig", "bb2_anon", "inc_orig", "inc_anon"]
    }
    if args.resume and csv_path.exists():
        df_prev = pd.read_csv(csv_path)
        rows = df_prev.to_dict(orient="records")
        completed_ids = set(df_prev["image"].astype(str).tolist())
        if emb_path.exists():
            prev_npz = np.load(emb_path)
            for k in cached_arrays:
                if k in prev_npz and len(prev_npz[k]) > 0:
                    cached_arrays[k] = list(prev_npz[k])
        print(f"[RAD-A] Resuming from {len(completed_ids)} already-completed images.")

    evaluator = RADAEvaluator(cfg, device)
    parser = SemanticFaceParser(cfg, device)
    steerer = OnManifoldIdentitySteerer.build_or_load(
        dev_paths=dev_paths,
        cache_path=Path(cfg.data_root) / args.dataset / "dev_donor_gallery.npz",
        face_analyzer=evaluator,
        cfg=cfg,
    )
    engine = RADADiffusionEngine(cfg, device, dtype)

    qual_samples: List[Dict[str, object]] = []

    for img_path in tqdm(test_paths, desc=f"RAD-A {args.dataset}"):
        if img_path.name in completed_ids:
            continue

        orig = Image.open(img_path).convert("RGB").resize((cfg.image_size, cfg.image_size), Image.BICUBIC)
        orig_attrs = evaluator.extract_arcface_attributes(orig)
        if orig_attrs is None:
            continue

        t0 = time.perf_counter()
        parsed = parser.parse(orig)
        ctrl = compute_spatial_field(orig, parsed, orig_attrs["embedding"], evaluator.get_arcface_embedding, cfg)
        target_id, steer_info = steerer.compute_target_embedding(
            orig_attrs["embedding"], orig_attrs["gender"], image_key=img_path.name, age=orig_attrs["age"]
        )

        timesteps, xts, zs = engine.edit_friendly_ddpm_invert(orig)
        anon = engine.denoise_spatially_modulated(
            timesteps=timesteps,
            xts=xts,
            zs=zs,
            target_id_np=target_id,
            spatial_map_np=ctrl["M_map"],
        )
        elapsed = time.perf_counter() - t0

        if cfg.save_raw_images:
            anon.save(raw_dir / img_path.name)

        pair_metrics, pair_art = evaluator.evaluate_pair(orig, anon, orig_attrs=orig_attrs)
        row: Dict[str, object] = {
            "image": img_path.name,
            "dataset": args.dataset,
            "runtime_sec": elapsed,
            **steer_info,
            **pair_metrics,
        }
        for r in REGION_NAMES:
            row[f"alpha_{r}"] = ctrl["alphas"][r]
        rows.append(row)
        completed_ids.add(img_path.name)

        for k in cached_arrays:
            arr = pair_art[k]
            if arr is not None:
                cached_arrays[k].append(arr)
            else:
                dim = 2048 if k.startswith("inc_") else 512
                cached_arrays[k].append(np.full((dim,), np.nan, dtype=np.float32))

        if len(qual_samples) < cfg.save_qualitative_count:
            qual_samples.append({
                "orig": orig,
                "colorful_vis": parsed["colorful_vis"],
                "M_map": ctrl["M_map"],
                "anon": anon,
            })

        # Checkpoint every 10 images
        if len(rows) % 10 == 0:
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            np.savez_compressed(emb_path, **{k: np.stack(v, axis=0) for k, v in cached_arrays.items() if v})
            empty_device_cache(device)

    # Final save
    df_final = pd.DataFrame(rows)
    df_final.to_csv(csv_path, index=False)
    if any(cached_arrays.values()):
        np.savez_compressed(emb_path, **{k: np.stack(v, axis=0) for k, v in cached_arrays.items() if v})

    # Compute dataset-level 1:N Identification, 1:1 Verification, and FID
    summary: Dict[str, object] = {
        "dataset": args.dataset,
        "n_images": len(df_final),
        "per_image_means": df_final.mean(numeric_only=True).to_dict(),
        "per_image_stds": df_final.std(numeric_only=True).to_dict(),
    }

    for tag, ko, ka in [
        ("whitebox_arcface", "arc_orig", "arc_anon"),
        ("blackbox_facenet", "fn_orig", "fn_anon"),
        ("blackbox_secondary", "bb2_orig", "bb2_anon"),
    ]:
        if cached_arrays[ko] and cached_arrays[ka]:
            O = np.stack(cached_arrays[ko], axis=0)
            A = np.stack(cached_arrays[ka], axis=0)
            valid = np.isfinite(O).all(axis=1) & np.isfinite(A).all(axis=1)
            summary[tag] = compute_identification_and_verification(O, A, valid_mask=valid)

    if cached_arrays["inc_orig"] and cached_arrays["inc_anon"]:
        summary["fid"] = compute_fid_from_features(
            np.stack(cached_arrays["inc_orig"], axis=0),
            np.stack(cached_arrays["inc_anon"], axis=0),
        )

    summary_path = out_dir / "summary_table1.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[RAD-A] Completed {len(df_final)} images -> {summary_path}")

    if qual_samples:
        fig_path = Path(cfg.figures_root) / f"fig01_teaser_{args.dataset}{suffix}.png"
        save_teaser_grid(qual_samples, fig_path)
        print(f"[RAD-A] Saved qualitative teaser grid -> {fig_path}")


if __name__ == "__main__":
    main()
