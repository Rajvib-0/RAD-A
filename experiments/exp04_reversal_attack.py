"""Experiment 04: Identity Reversal / Recovery Attack Robustness (Matches NullFace Table IV & Fig. 14, n=1,000 default).

Tests whether an attacker who re-applies diffusion inversion + negative/orthogonal steering
to an anonymized RAD-A image (without access to the secret donor e_ref or original z_t)
can recover the source identity. Logs 1:N Rank-1/Rank-5 Re-ID and 1:1 TAR@FAR before and after attack.
"""

import argparse
import json
import sys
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
from rad_a.metrics import RADAEvaluator, compute_identification_and_verification
from rad_a.parser import SemanticFaceParser
from rad_a.steering import OnManifoldIdentitySteerer
from rad_a.visualize import save_strip_grid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run RAD-A identity reversal attack robustness benchmark.")
    p.add_argument("--dataset", type=str, default="celebahq", choices=["celebahq", "ffhq", "custom"])
    p.add_argument("--local_dir", type=str, default=None)
    p.add_argument("--max_images", type=int, default=1000)
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--end_idx", type=int, default=None)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "xpu", "mps", "cpu"])
    p.add_argument("--resume", action="store_true", default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RADAConfig(device=args.device)
    device, dtype = resolve_device_and_dtype(cfg.device)
    print(f"[Exp04 Reversal Attack] Hardware: {get_device_summary(device)}")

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

    out_dir = Path(cfg.results_root) / f"exp04_attack_{args.dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "per_image_attack.csv"

    rows: List[Dict[str, object]] = []
    done = set()
    if args.resume and csv_path.exists():
        df_prev = pd.read_csv(csv_path)
        rows = df_prev.to_dict(orient="records")
        done = set(df_prev["image"].astype(str).tolist())
        print(f"[Exp04 Reversal Attack] Resuming from {len(done)} images.")

    evaluator = RADAEvaluator(cfg, device)
    parser = SemanticFaceParser(cfg, device)
    steerer = OnManifoldIdentitySteerer.build_or_load(
        dev_paths, Path(cfg.data_root) / args.dataset / "dev_donor_gallery.npz", evaluator, cfg
    )
    engine = RADADiffusionEngine(cfg, device, dtype)

    fn_orig_list, fn_anon_list, fn_atk_neg_list, fn_atk_orth_list = [], [], [], []
    strips_saved = 0

    for img_path in tqdm(test_paths, desc=f"Exp04 Attack ({args.dataset})"):
        if img_path.name in done:
            continue

        orig = Image.open(img_path).convert("RGB").resize((cfg.image_size, cfg.image_size), Image.BICUBIC)
        orig_attrs = evaluator.extract_arcface_attributes(orig)
        if orig_attrs is None:
            continue

        # 1. Standard RAD-A anonymization
        parsed = parser.parse(orig)
        ctrl = compute_spatial_field(orig, parsed, orig_attrs["embedding"], evaluator.get_arcface_embedding, cfg)
        target_id, _ = steerer.compute_target_embedding(orig_attrs["embedding"], orig_attrs["gender"], img_path.name)
        ts, xts, zs = engine.edit_friendly_ddpm_invert(orig)
        anon = engine.denoise_spatially_modulated(ts, xts, zs, target_id, ctrl["M_map"])

        # 2. Attacker receives ONLY 'anon' (no donor e_ref, no original z_t)
        anon_attrs = evaluator.extract_arcface_attributes(anon)
        if anon_attrs is None:
            continue
        anon_parsed = parser.parse(anon)
        anon_ctrl = compute_spatial_field(anon, anon_parsed, anon_attrs["embedding"], evaluator.get_arcface_embedding, cfg)
        ts_a, xts_a, zs_a = engine.edit_friendly_ddpm_invert(anon, seed=cfg.seed + 999)

        # Attack A: Antipodal reversal (-e_anon), matching NullFace Sec. IX
        atk_neg = engine.denoise_spatially_modulated(ts_a, xts_a, zs_a, -anon_attrs["embedding"], anon_ctrl["M_map"])

        # Attack B: Adaptive orthogonal reversal with unknown donor
        e_atk_orth, _ = steerer.compute_target_embedding(
            anon_attrs["embedding"], anon_attrs["gender"], f"attack_{img_path.name}"
        )
        atk_orth = engine.denoise_spatially_modulated(ts_a, xts_a, zs_a, e_atk_orth, anon_ctrl["M_map"])

        m_anon, a_anon = evaluator.evaluate_pair(orig, anon, orig_attrs=orig_attrs)
        m_neg, a_neg = evaluator.evaluate_pair(orig, atk_neg, orig_attrs=orig_attrs)
        m_orth, a_orth = evaluator.evaluate_pair(orig, atk_orth, orig_attrs=orig_attrs)

        rows.append({
            "image": img_path.name,
            "anon_arc_cos": m_anon["arcface_cos_wb"],
            "anon_fn_cos": m_anon["facenet_cos_bb"],
            "atk_neg_arc_cos": m_neg["arcface_cos_wb"],
            "atk_neg_fn_cos": m_neg["facenet_cos_bb"],
            "atk_orth_arc_cos": m_orth["arcface_cos_wb"],
            "atk_orth_fn_cos": m_orth["facenet_cos_bb"],
        })

        if a_anon["fn_orig"] is not None and a_anon["fn_anon"] is not None and a_neg["fn_anon"] is not None and a_orth["fn_anon"] is not None:
            fn_orig_list.append(a_anon["fn_orig"])
            fn_anon_list.append(a_anon["fn_anon"])
            fn_atk_neg_list.append(a_neg["fn_anon"])
            fn_atk_orth_list.append(a_orth["fn_anon"])

        if strips_saved < 4:
            save_strip_grid(
                orig,
                [
                    (f"Anonymized\nFN={m_anon['facenet_cos_bb']:.2f}", anon),
                    (f"Attacked (-e_anon)\nFN={m_neg['facenet_cos_bb']:.2f}", atk_neg),
                    (f"Attacked (Orth)\nFN={m_orth['facenet_cos_bb']:.2f}", atk_orth),
                ],
                Path(cfg.figures_root) / f"fig08b_attack_{args.dataset}_{strips_saved:02d}.png",
                suptitle=f"Identity Reversal Robustness ({args.dataset}: {img_path.name})",
            )
            strips_saved += 1

        done.add(img_path.name)
        if len(done) % 10 == 0:
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            empty_device_cache(device)

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    summary: Dict[str, object] = {"n_images": int(len(df)), "means": df.mean(numeric_only=True).to_dict()}
    if fn_orig_list:
        O = np.stack(fn_orig_list, axis=0)
        summary["anonymized_facenet"] = compute_identification_and_verification(O, np.stack(fn_anon_list, axis=0))
        summary["attacked_neg_facenet"] = compute_identification_and_verification(O, np.stack(fn_atk_neg_list, axis=0))
        summary["attacked_orth_facenet"] = compute_identification_and_verification(O, np.stack(fn_atk_orth_list, axis=0))

    (out_dir / "summary_attack.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Exp04 Reversal Attack] Saved -> {out_dir / 'summary_attack.json'}")


if __name__ == "__main__":
    main()
