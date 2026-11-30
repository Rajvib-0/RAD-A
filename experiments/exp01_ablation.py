"""Experiment 01: Full 6-Row Component Ablation Study (Shared DDPM Inversion, n=1,000 default).

Isolates every RAD-A module on identical inverted latents:
  1. baseline_binary_antipodal : Binary Eyes+Mouth mask + antipodal -e_id (NullFace baseline)
  2. adaptive_no_areanorm      : Adaptive M(x,y) without area normalization (beta=0) + -e_id
  3. adaptive_with_areanorm    : Adaptive M(x,y) with area normalization (beta=0.5) + -e_id
  4. plus_random_orth          : Adaptive M(x,y) + off-manifold random Gaussian orthogonal
  5. plus_mean_template        : Adaptive M(x,y) + on-manifold same-gender mean template
  6. plus_single_donor_nodecay : Adaptive M(x,y) + on-manifold single-donor tilted (w_t = 1)
  7. full_rad_a                : Full RAD-A v1.0 (+ timestep decay w_t)
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RADAConfig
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
from rad_a.visualize import save_strip_grid


ABLATION_VARIANTS = [
    "1_baseline_binary_antipodal",
    "2_adaptive_no_areanorm",
    "3_adaptive_with_areanorm",
    "4_plus_random_orth",
    "5_plus_mean_template",
    "6_plus_single_donor_nodecay",
    "7_full_rad_a",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run RAD-A 7-variant component ablation (shared inversion).")
    p.add_argument("--dataset", type=str, default="celebahq", choices=["celebahq", "ffhq", "custom"])
    p.add_argument("--local_dir", type=str, default=None)
    p.add_argument("--max_images", type=int, default=1000, help="Matches NullFace Table II scale (1,000).")
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--end_idx", type=int, default=None)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "xpu", "mps", "cpu"])
    p.add_argument("--adaface_ckpt", type=str, default="")
    p.add_argument("--resume", action="store_true", default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RADAConfig(device=args.device, adaface_ckpt=args.adaface_ckpt)
    device, dtype = resolve_device_and_dtype(cfg.device)
    print(f"[Exp01 Ablation] Hardware: {get_device_summary(device)} | dtype={dtype}")

    dev_paths, test_paths = prepare_dataset_splits(
        dataset=args.dataset,
        data_root=cfg.data_root,
        dev_size=cfg.dev_gallery_size,
        test_size=args.max_images,
        image_size=cfg.image_size,
        local_dir=args.local_dir,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
    )

    out_dir = Path(cfg.results_root) / f"exp01_ablation_{args.dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "per_image_ablation.csv"

    rows: List[Dict[str, object]] = []
    done_images = set()
    if args.resume and csv_path.exists():
        df_prev = pd.read_csv(csv_path)
        rows = df_prev.to_dict(orient="records")
        counts = df_prev.groupby("image")["variant"].nunique()
        done_images = set(counts[counts >= len(ABLATION_VARIANTS)].index.astype(str).tolist())
        rows = [r for r in rows if str(r["image"]) in done_images]
        print(f"[Exp01 Ablation] Resuming with {len(done_images)} completed images.")

    evaluator = RADAEvaluator(cfg, device)
    parser = SemanticFaceParser(cfg, device)
    steerer = OnManifoldIdentitySteerer.build_or_load(
        dev_paths, Path(cfg.data_root) / args.dataset / "dev_donor_gallery.npz", evaluator, cfg
    )
    engine = RADADiffusionEngine(cfg, device, dtype)

    # Track embeddings per variant for 1:N Re-ID, 1:1 TAR@FAR, and FID
    emb_store: Dict[str, Dict[str, List[np.ndarray]]] = {
        v: {k: [] for k in ["arc_orig", "arc_anon", "fn_orig", "fn_anon", "bb2_orig", "bb2_anon", "inc_orig", "inc_anon"]}
        for v in ABLATION_VARIANTS
    }
    saved_strips = 0

    for img_path in tqdm(test_paths, desc=f"Exp01 Ablation ({args.dataset})"):
        if img_path.name in done_images:
            continue

        orig = Image.open(img_path).convert("RGB").resize((cfg.image_size, cfg.image_size), Image.BICUBIC)
        orig_attrs = evaluator.extract_arcface_attributes(orig)
        if orig_attrs is None:
            continue

        parsed = parser.parse(orig)
        ctrl_no_an = compute_spatial_field(
            orig, parsed, orig_attrs["embedding"], evaluator.get_arcface_embedding, cfg, use_area_norm=False
        )
        ctrl_full = compute_spatial_field(
            orig, parsed, orig_attrs["embedding"], evaluator.get_arcface_embedding, cfg, use_area_norm=True
        )

        # Shared DDPM inversion computed ONCE per image
        timesteps, xts, zs = engine.edit_friendly_ddpm_invert(orig)

        e_antipodal, _ = steerer.compute_target_embedding(orig_attrs["embedding"], orig_attrs["gender"], img_path.name, mode="antipodal")
        e_rand_orth, _ = steerer.compute_target_embedding(orig_attrs["embedding"], orig_attrs["gender"], img_path.name, mode="random_orth")
        e_mean_tmpl, _ = steerer.compute_target_embedding(orig_attrs["embedding"], orig_attrs["gender"], img_path.name, mode="mean_template")
        e_single, _ = steerer.compute_target_embedding(orig_attrs["embedding"], orig_attrs["gender"], img_path.name, mode="single_donor_tilted")

        variant_specs = [
            ("1_baseline_binary_antipodal", e_antipodal, parsed["binary_eyes_mouth_mask"], False, 5, parsed["face_mask"], 10.0),
            ("2_adaptive_no_areanorm", e_antipodal, ctrl_no_an["M_map"], False, 0, None, cfg.guidance_scale),
            ("3_adaptive_with_areanorm", e_antipodal, ctrl_full["M_map"], False, 0, None, cfg.guidance_scale),
            ("4_plus_random_orth", e_rand_orth, ctrl_full["M_map"], False, 0, None, cfg.guidance_scale),
            ("5_plus_mean_template", e_mean_tmpl, ctrl_full["M_map"], False, 0, None, cfg.guidance_scale),
            ("6_plus_single_donor_nodecay", e_single, ctrl_full["M_map"], False, 0, None, cfg.guidance_scale),
            ("7_full_rad_a", e_single, ctrl_full["M_map"], True, 0, None, cfg.guidance_scale),
        ]

        strip_items = []
        for v_name, t_emb, s_map, decay_on, delay_st, fb_mask, g_scale in variant_specs:
            t0 = time.perf_counter()
            anon = engine.denoise_spatially_modulated(
                timesteps=timesteps,
                xts=xts,
                zs=zs,
                target_id_np=t_emb,
                spatial_map_np=s_map,
                guidance_scale=g_scale,
                use_timestep_decay=decay_on,
                delay_steps=delay_st,
                fallback_mask_np=fb_mask,
            )
            dt = time.perf_counter() - t0
            met, art = evaluator.evaluate_pair(orig, anon, orig_attrs=orig_attrs)
            rows.append({"image": img_path.name, "variant": v_name, "denoise_sec": dt, **met})

            for k in emb_store[v_name]:
                arr = art[k]
                if arr is not None:
                    emb_store[v_name][k].append(arr)
                else:
                    dim = 2048 if k.startswith("inc_") else 512
                    emb_store[v_name][k].append(np.full((dim,), np.nan, dtype=np.float32))

            if saved_strips < 4:
                short = v_name.split("_", 1)[1].replace("_", " ")
                strip_items.append((f"{short}\nFN={met['facenet_cos_bb']:.2f}", anon))

        if saved_strips < 4:
            save_strip_grid(
                orig,
                strip_items,
                Path(cfg.figures_root) / f"fig_ablation_strip_{args.dataset}_{saved_strips:02d}.png",
                suptitle=f"Component Ablation ({args.dataset}: {img_path.name})",
            )
            saved_strips += 1

        done_images.add(img_path.name)
        if len(done_images) % 10 == 0:
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            empty_device_cache(device)

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    # Aggregate Table II summary per variant
    summary: Dict[str, object] = {}
    for v_name in ABLATION_VARIANTS:
        sub = df[df["variant"] == v_name]
        v_sum: Dict[str, object] = {
            "n_images": int(len(sub)),
            "means": sub.mean(numeric_only=True).to_dict(),
        }
        for tag, ko, ka in [
            ("whitebox_arcface", "arc_orig", "arc_anon"),
            ("blackbox_facenet", "fn_orig", "fn_anon"),
            ("blackbox_secondary", "bb2_orig", "bb2_anon"),
        ]:
            if emb_store[v_name][ko]:
                O = np.stack(emb_store[v_name][ko], axis=0)
                A = np.stack(emb_store[v_name][ka], axis=0)
                valid = np.isfinite(O).all(axis=1) & np.isfinite(A).all(axis=1)
                v_sum[tag] = compute_identification_and_verification(O, A, valid_mask=valid)
        if emb_store[v_name]["inc_orig"]:
            v_sum["fid"] = compute_fid_from_features(
                np.stack(emb_store[v_name]["inc_orig"], axis=0),
                np.stack(emb_store[v_name]["inc_anon"], axis=0),
            )
        summary[v_name] = v_sum

    (out_dir / "summary_ablation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Exp01 Ablation] Saved -> {out_dir / 'summary_ablation.json'}")


if __name__ == "__main__":
    main()
