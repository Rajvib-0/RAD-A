"""Experiment 02: Hyperparameter Sensitivity Sweeps (Matches NullFace Fig. 6 & Figs. 3-5, n=1,000 default).

Sweeps four core RAD-A hyperparameters using shared DDPM inversion per image:
  1. tilt_angle     : (1.0, 0.0) [90 deg] -> (0.85, 0.35) [110 deg] -> (0.60, 0.80) [143 deg] -> (0.0, 1.0) [180 deg]
  2. alpha_min      : 0.00, 0.12, 0.25, 0.50
  3. guidance_scale : 5.0, 7.5, 10.0, 15.0
  4. skip           : 25, 30, 35, 40
"""

import argparse
import copy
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


SWEEP_GRID = {
    "tilt_angle": [
        ("90deg", (1.00, 0.00)),
        ("110deg", (0.85, 0.35)),
        ("143deg", (0.60, 0.80)),
        ("180deg", (0.00, 1.00)),
    ],
    "alpha_min": [("0.00", 0.00), ("0.12", 0.12), ("0.25", 0.25), ("0.50", 0.50)],
    "guidance_scale": [("5.0", 5.0), ("7.5", 7.5), ("10.0", 10.0), ("15.0", 15.0)],
    "skip": [("13", 13), ("15", 15), ("17", 17), ("20", 20)],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run RAD-A hyperparameter sensitivity sweeps (shared inversion).")
    p.add_argument("--dataset", type=str, default="celebahq", choices=["celebahq", "ffhq", "custom"])
    p.add_argument("--local_dir", type=str, default=None)
    p.add_argument("--max_images", type=int, default=1000)
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--end_idx", type=int, default=None)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "xpu", "mps", "cpu"])
    p.add_argument("--sweeps", nargs="+", default=list(SWEEP_GRID.keys()), choices=list(SWEEP_GRID.keys()))
    p.add_argument("--resume", action="store_true", default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RADAConfig(device=args.device)
    device, dtype = resolve_device_and_dtype(cfg.device)
    print(f"[Exp02 Sweeps] Hardware: {get_device_summary(device)} | Sweeps={args.sweeps}")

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

    out_dir = Path(cfg.results_root) / f"exp02_sweeps_{args.dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "per_image_sweeps.csv"

    rows: List[Dict[str, object]] = []
    done_images = set()
    expected_per_img = sum(len(SWEEP_GRID[s]) for s in args.sweeps)
    if args.resume and csv_path.exists():
        df_prev = pd.read_csv(csv_path)
        rows = df_prev.to_dict(orient="records")
        counts = df_prev.groupby("image").size()
        done_images = set(counts[counts >= expected_per_img].index.astype(str).tolist())
        rows = [r for r in rows if str(r["image"]) in done_images]
        print(f"[Exp02 Sweeps] Resuming with {len(done_images)} completed images.")

    evaluator = RADAEvaluator(cfg, device)
    parser = SemanticFaceParser(cfg, device)
    steerer = OnManifoldIdentitySteerer.build_or_load(
        dev_paths, Path(cfg.data_root) / args.dataset / "dev_donor_gallery.npz", evaluator, cfg
    )
    engine = RADADiffusionEngine(cfg, device, dtype)

    fn_store: Dict[str, Dict[str, List[np.ndarray]]] = {}
    for s_name in args.sweeps:
        for val_lbl, _ in SWEEP_GRID[s_name]:
            fn_store[f"{s_name}={val_lbl}"] = {"orig": [], "anon": []}

    visual_saved = False

    for img_path in tqdm(test_paths, desc=f"Exp02 Sweeps ({args.dataset})"):
        if img_path.name in done_images:
            continue

        orig = Image.open(img_path).convert("RGB").resize((cfg.image_size, cfg.image_size), Image.BICUBIC)
        orig_attrs = evaluator.extract_arcface_attributes(orig)
        if orig_attrs is None:
            continue

        parsed = parser.parse(orig)
        base_ctrl = compute_spatial_field(orig, parsed, orig_attrs["embedding"], evaluator.get_arcface_embedding, cfg)
        base_target, _ = steerer.compute_target_embedding(orig_attrs["embedding"], orig_attrs["gender"], img_path.name)

        # Shared DDPM inversion computed ONCE per image
        timesteps, xts, zs = engine.edit_friendly_ddpm_invert(orig)

        for s_name in args.sweeps:
            strip_outputs = []
            for val_lbl, val in SWEEP_GRID[s_name]:
                t_id = base_target
                m_map = base_ctrl["M_map"]
                g_scale = cfg.guidance_scale
                sk = cfg.skip

                if s_name == "tilt_angle":
                    w_orth, w_repel = val
                    mode = "antipodal" if w_orth == 0.0 else "single_donor_tilted"
                    t_id, _ = steerer.compute_target_embedding(
                        orig_attrs["embedding"], orig_attrs["gender"], img_path.name,
                        mode=mode, orth_weight=w_orth, repel_weight=w_repel,
                    )
                elif s_name == "alpha_min":
                    c_tmp = copy.deepcopy(cfg)
                    c_tmp.alpha_min = float(val)
                    m_map = compute_spatial_field(orig, parsed, orig_attrs["embedding"], evaluator.get_arcface_embedding, c_tmp)["M_map"]
                elif s_name == "guidance_scale":
                    g_scale = float(val)
                elif s_name == "skip":
                    sk = int(val)

                anon = engine.denoise_spatially_modulated(
                    timesteps=timesteps,
                    xts=xts,
                    zs=zs,
                    target_id_np=t_id,
                    spatial_map_np=m_map,
                    skip=sk,
                    guidance_scale=g_scale,
                )
                met, art = evaluator.evaluate_pair(orig, anon, orig_attrs=orig_attrs)
                rows.append({"image": img_path.name, "sweep": s_name, "value": val_lbl, **met})

                key = f"{s_name}={val_lbl}"
                if art["fn_orig"] is not None and art["fn_anon"] is not None:
                    fn_store[key]["orig"].append(art["fn_orig"])
                    fn_store[key]["anon"].append(art["fn_anon"])

                if not visual_saved:
                    strip_outputs.append((f"{s_name}={val_lbl}\nFN L2={met['facenet_l2_bb']:.2f}", anon))

            if not visual_saved and strip_outputs:
                save_strip_grid(
                    orig,
                    strip_outputs,
                    Path(cfg.figures_root) / f"fig04_sweep_{s_name}_{args.dataset}.png",
                    suptitle=f"RAD-A Sensitivity Sweep: {s_name} ({img_path.name})",
                )

        visual_saved = True
        done_images.add(img_path.name)
        if len(done_images) % 10 == 0:
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            empty_device_cache(device)

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    summary: Dict[str, object] = {}
    for (s_name, val_lbl), sub in df.groupby(["sweep", "value"]):
        key = f"{s_name}={val_lbl}"
        entry: Dict[str, object] = {"n": int(len(sub)), "means": sub.mean(numeric_only=True).to_dict()}
        if fn_store[key]["orig"]:
            entry["blackbox_facenet"] = compute_identification_and_verification(
                np.stack(fn_store[key]["orig"], axis=0),
                np.stack(fn_store[key]["anon"], axis=0),
            )
        summary[key] = entry

    (out_dir / "summary_sweeps.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Exp02 Sweeps] Saved -> {out_dir / 'summary_sweeps.json'}")


if __name__ == "__main__":
    main()
