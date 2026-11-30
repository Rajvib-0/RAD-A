"""Merge sharded multi-laptop main.py outputs into one unified full-dataset summary_table1.json."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rad_a.metrics import compute_fid_from_features, compute_identification_and_verification


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge multi-laptop shards for full-dataset Table I metrics.")
    p.add_argument("--dataset", type=str, required=True, choices=["celebahq", "ffhq", "custom"])
    p.add_argument("--shard_dirs", nargs="+", required=True, help="List of results/main_<ds>_shard* directories.")
    p.add_argument("--out_dir", type=str, default=None, help="Output directory (default: results/main_<dataset>).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else Path("results") / f"main_{args.dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs = []
    keys = ["arc_orig", "arc_anon", "fn_orig", "fn_anon", "bb2_orig", "bb2_anon", "inc_orig", "inc_anon"]
    merged_embs: Dict[str, List[np.ndarray]] = {k: [] for k in keys}

    for sd in args.shard_dirs:
        p = Path(sd)
        csv_p = p / "per_image_metrics.csv"
        npz_p = p / "embeddings_cache.npz"
        if csv_p.exists():
            dfs.append(pd.read_csv(csv_p))
        if npz_p.exists():
            data = np.load(npz_p)
            for k in keys:
                if k in data and len(data[k]) > 0:
                    merged_embs[k].append(data[k])

    df_all = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["image"])
    df_all.to_csv(out_dir / "per_image_metrics.csv", index=False)

    summary: Dict[str, object] = {
        "dataset": args.dataset,
        "n_images": int(len(df_all)),
        "per_image_means": df_all.mean(numeric_only=True).to_dict(),
        "per_image_stds": df_all.std(numeric_only=True).to_dict(),
    }

    stacked = {k: np.concatenate(v, axis=0) for k, v in merged_embs.items() if v}
    if stacked:
        np.savez_compressed(out_dir / "embeddings_cache.npz", **stacked)

    for tag, ko, ka in [
        ("whitebox_arcface", "arc_orig", "arc_anon"),
        ("blackbox_facenet", "fn_orig", "fn_anon"),
        ("blackbox_secondary", "bb2_orig", "bb2_anon"),
    ]:
        if ko in stacked and ka in stacked:
            O, A = stacked[ko], stacked[ka]
            valid = np.isfinite(O).all(axis=1) & np.isfinite(A).all(axis=1)
            summary[tag] = compute_identification_and_verification(O, A, valid_mask=valid)

    if "inc_orig" in stacked and "inc_anon" in stacked:
        summary["fid"] = compute_fid_from_features(stacked["inc_orig"], stacked["inc_anon"])

    out_json = out_dir / "summary_table1.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Merge] Merged {len(df_all)} images across {len(args.shard_dirs)} shards -> {out_json}")


if __name__ == "__main__":
    main()
