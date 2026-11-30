"""Experiment 03: 8-Region Sensitivity/Utility Analysis & Localized Clinical/Behavioral Control (n=1,000 default).

Directly addresses NullFace Table III's open question ("why does the nose carry disproportionate identity?")
by quantifying per-region S_i, U_i, and learned alpha_i across 1,000 faces, and demonstrates localized
region-preserving masks (keep_eyes, keep_mouth, keep_nose, keep_cheek) without mask_delay hacks.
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

from config import RADAConfig, REGION_NAMES
from rad_a.controller import compute_spatial_field
from rad_a.datasets import prepare_dataset_splits
from rad_a.device import empty_device_cache, get_device_summary, resolve_device_and_dtype
from rad_a.diffusion import RADADiffusionEngine
from rad_a.metrics import RADAEvaluator
from rad_a.parser import SemanticFaceParser, apply_localized_keep_constraint
from rad_a.steering import OnManifoldIdentitySteerer
from rad_a.visualize import save_strip_grid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 8-region S_i/U_i/alpha_i analysis and localized demos.")
    p.add_argument("--dataset", type=str, default="celebahq", choices=["celebahq", "ffhq", "custom"])
    p.add_argument("--local_dir", type=str, default=None)
    p.add_argument("--max_images", type=int, default=1000)
    p.add_argument("--localized_demo_count", type=int, default=6, help="Number of faces to render full localized strips.")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "xpu", "mps", "cpu"])
    p.add_argument("--resume", action="store_true", default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RADAConfig(device=args.device)
    device, dtype = resolve_device_and_dtype(cfg.device)
    print(f"[Exp03 Regions] Hardware: {get_device_summary(device)}")

    dev_paths, test_paths = prepare_dataset_splits(
        dataset=args.dataset,
        data_root=cfg.data_root,
        dev_size=cfg.dev_gallery_size,
        test_size=args.max_images,
        image_size=cfg.image_size,
        local_dir=args.local_dir,
    )

    out_dir = Path(cfg.results_root) / f"exp03_regions_{args.dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "region_stats_per_image.csv"

    rows: List[Dict[str, object]] = []
    done = set()
    if args.resume and csv_path.exists():
        df_prev = pd.read_csv(csv_path)
        rows = df_prev.to_dict(orient="records")
        done = set(df_prev["image"].astype(str).tolist())
        print(f"[Exp03 Regions] Resuming from {len(done)} images.")

    evaluator = RADAEvaluator(cfg, device)
    parser = SemanticFaceParser(cfg, device)

    # Part A: Fast 8-region S_i / U_i / alpha_i measurement across 1,000 faces (no diffusion needed!)
    for img_path in tqdm(test_paths, desc=f"Region S_i/U_i/alpha_i ({args.dataset})"):
        if img_path.name in done:
            continue
        orig = Image.open(img_path).convert("RGB").resize((cfg.image_size, cfg.image_size), Image.BICUBIC)
        emb = evaluator.get_arcface_embedding(orig)
        if emb is None:
            continue
        parsed = parser.parse(orig)
        ctrl = compute_spatial_field(orig, parsed, emb, evaluator.get_arcface_embedding, cfg)
        row: Dict[str, object] = {"image": img_path.name}
        for r in REGION_NAMES:
            row[f"raw_S_{r}"] = ctrl["raw_S"][r]
            row[f"S_{r}"] = ctrl["norm_S"][r]
            row[f"U_{r}"] = ctrl["norm_U"][r]
            row[f"alpha_{r}"] = ctrl["alphas"][r]
        rows.append(row)
        done.add(img_path.name)
        if len(rows) % 25 == 0:
            pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    region_summary = {}
    for r in REGION_NAMES:
        region_summary[r] = {
            "raw_S_mean": float(df[f"raw_S_{r}"].mean()),
            "S_mean": float(df[f"S_{r}"].mean()),
            "S_std": float(df[f"S_{r}"].std()),
            "U_mean": float(df[f"U_{r}"].mean()),
            "U_std": float(df[f"U_{r}"].std()),
            "alpha_mean": float(df[f"alpha_{r}"].mean()),
            "alpha_std": float(df[f"alpha_{r}"].std()),
        }
    (out_dir / "summary_regions.json").write_text(json.dumps(region_summary, indent=2), encoding="utf-8")
    print(f"[Exp03 Regions] Saved 8-region statistics -> {out_dir / 'summary_regions.json'}")

    # Part B: Localized Clinical / Behavioral Control visual demonstrations
    if args.localized_demo_count > 0:
        steerer = OnManifoldIdentitySteerer.build_or_load(
            dev_paths, Path(cfg.data_root) / args.dataset / "dev_donor_gallery.npz", evaluator, cfg
        )
        engine = RADADiffusionEngine(cfg, device, dtype)
        keep_modes = [None, "keep_eyes", "keep_mouth", "keep_nose", "keep_cheek"]

        rendered = 0
        for img_path in test_paths:
            if rendered >= args.localized_demo_count:
                break
            orig = Image.open(img_path).convert("RGB").resize((cfg.image_size, cfg.image_size), Image.BICUBIC)
            orig_attrs = evaluator.extract_arcface_attributes(orig)
            if orig_attrs is None:
                continue
            parsed = parser.parse(orig)
            ctrl = compute_spatial_field(orig, parsed, orig_attrs["embedding"], evaluator.get_arcface_embedding, cfg)
            target_id, _ = steerer.compute_target_embedding(orig_attrs["embedding"], orig_attrs["gender"], img_path.name)
            timesteps, xts, zs = engine.edit_friendly_ddpm_invert(orig)

            strip = []
            for km in keep_modes:
                m_loc = apply_localized_keep_constraint(ctrl["M_map"], parsed, keep_mode=km, sigma=cfg.mask_feather_sigma)
                anon = engine.denoise_spatially_modulated(timesteps, xts, zs, target_id, m_loc)
                lbl = "RAD-A Full" if km is None else km.replace("_", " ").title()
                strip.append((lbl, anon))

            save_strip_grid(
                orig,
                strip,
                Path(cfg.figures_root) / f"fig08a_localized_{args.dataset}_{rendered:02d}.png",
                suptitle=f"RAD-A Localized Control ({args.dataset}: {img_path.name})",
            )
            rendered += 1
            empty_device_cache(device)


if __name__ == "__main__":
    main()
