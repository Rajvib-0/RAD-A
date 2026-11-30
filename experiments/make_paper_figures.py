"""Auto-generate publication-ready 300-DPI paper figures and LaTeX tables from results/."""

import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import REGION_NAMES

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Published NullFace Table I baselines on CelebA-HQ (for Fig. 5 optimal-zone scatter)
PUBLISHED_CHQ_BASELINES = {
    "NullFace": {"reid_fn": 0.289, "fid": 8.223, "marker": "o", "color": "#1D4ED8"},
    "FAMS":     {"reid_fn": 0.866, "fid": 17.128, "marker": "s", "color": "#64748B"},
    "FALCO":    {"reid_fn": 0.100, "fid": 39.168, "marker": "^", "color": "#64748B"},
    "LDFA":     {"reid_fn": 4.275, "fid": 8.058,  "marker": "v", "color": "#64748B"},
    "DP2":      {"reid_fn": 0.722, "fid": 16.935, "marker": "P", "color": "#64748B"},
}


def plot_fig03_sweeps(dataset: str = "celebahq") -> None:
    p = RESULTS_DIR / f"exp02_sweeps_{dataset}" / "summary_sweeps.json"
    if not p.exists():
        print(f"[Figures] Skipping Fig 3 ({p} not found)")
        return
    data = json.loads(p.read_text(encoding="utf-8"))

    sweeps = ["tilt_angle", "alpha_min", "guidance_scale", "skip"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)
    for ax, s_name in zip(axes.ravel(), sweeps):
        items = [(k.split("=", 1)[1], v) for k, v in data.items() if k.startswith(f"{s_name}=")]
        if not items:
            ax.set_visible(False)
            continue
        xs = [it[0] for it in items]
        reid = [it[1].get("blackbox_facenet", {}).get("rank1_reid_pct", np.nan) for it in items]
        ssim = [it[1].get("means", {}).get("ssim", np.nan) for it in items]
        g_acc = [it[1].get("means", {}).get("gender_match", np.nan) * 100.0 for it in items]

        ax.plot(xs, reid, marker="o", lw=2.0, color="#1D4ED8", label="FaceNet Re-ID (%) ↓")
        ax.set_ylabel("FaceNet Rank-1 Re-ID (%)", color="#1D4ED8", fontsize=10)
        ax.set_xlabel(s_name.replace("_", " ").title(), fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)

        ax2 = ax.twinx()
        if s_name == "tilt_angle":
            ax2.plot(xs, g_acc, marker="s", lw=2.0, linestyle="--", color="#0F766E", label="Gender Match (%) ↑")
            ax2.set_ylabel("Gender Match (%)", color="#0F766E", fontsize=10)
        else:
            ax2.plot(xs, ssim, marker="s", lw=2.0, linestyle="--", color="#0F766E", label="SSIM ↑")
            ax2.set_ylabel("SSIM", color="#0F766E", fontsize=10)

        ax.set_title(f"Sweep: {s_name}", fontsize=11, fontweight="bold")

    plt.tight_layout()
    out = FIGURES_DIR / f"fig03_sweeps_{dataset}.png"
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Figures] Saved {out}")


def plot_fig05_tradeoff_scatter(dataset: str = "celebahq") -> None:
    p = RESULTS_DIR / f"main_{dataset}" / "summary_table1.json"
    if not p.exists():
        print(f"[Figures] Skipping Fig 5 ({p} not found)")
        return
    rad = json.loads(p.read_text(encoding="utf-8"))
    rad_reid = rad.get("blackbox_facenet", {}).get("rank1_reid_pct", np.nan)
    rad_fid = rad.get("fid", np.nan)

    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=300)
    # Subtle lower-left optimal zone shading
    gx, gy = np.meshgrid(np.linspace(0, 1, 200), np.linspace(0, 1, 200))
    dist = np.sqrt(gx ** 2 + gy ** 2)
    ax.imshow(dist, extent=[0, 5.2, 0, 45], origin="lower", aspect="auto", cmap="RdYlGn_r", alpha=0.22)

    for name, b in PUBLISHED_CHQ_BASELINES.items():
        ax.scatter(b["reid_fn"], b["fid"], s=85, marker=b["marker"], color=b["color"], zorder=4, label=name)
        ax.annotate(name, (b["reid_fn"], b["fid"]), xytext=(6, 4), textcoords="offset points", fontsize=9.5)

    if np.isfinite(rad_reid) and np.isfinite(rad_fid):
        ax.scatter(rad_reid, rad_fid, s=130, marker="*", color="#0F766E", edgecolor="black", lw=0.8, zorder=5, label="RAD-A (Ours)")
        ax.annotate("RAD-A (Ours)", (rad_reid, rad_fid), xytext=(8, -10), textcoords="offset points",
                    fontsize=10, fontweight="bold", color="#115E59")

    ax.set_xlim(0, 5.2)
    ax.set_ylim(0, 45)
    ax.set_xlabel("FaceNet Rank-1 Re-ID (%) ↓", fontsize=11)
    ax.set_ylabel("FID (Image Quality) ↓", fontsize=11)
    ax.set_title(f"Privacy–Utility Trade-Off ({dataset.upper()})", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=9)

    out = FIGURES_DIR / f"fig05_tradeoff_{dataset}.png"
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Figures] Saved {out}")


def plot_fig06_region_sensitivity(dataset: str = "celebahq") -> None:
    p = RESULTS_DIR / f"exp03_regions_{dataset}" / "summary_regions.json"
    if not p.exists():
        print(f"[Figures] Skipping Fig 6 ({p} not found)")
        return
    reg = json.loads(p.read_text(encoding="utf-8"))

    labels = [r.replace("_", " ").title() for r in REGION_NAMES]
    S_vals = [reg[r]["S_mean"] for r in REGION_NAMES]
    U_vals = [reg[r]["U_mean"] for r in REGION_NAMES]
    A_vals = [reg[r]["alpha_mean"] for r in REGION_NAMES]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    ax.bar(x - w, S_vals, width=w, color="#1D4ED8", label=r"Identity Sensitivity ($S_i$)")
    ax.bar(x,     U_vals, width=w, color="#64748B", label=r"Facial Utility ($U_i$)")
    ax.bar(x + w, A_vals, width=w, color="#0F766E", label=r"Learned Weight ($\alpha_i$)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Normalized Score / Weight", fontsize=10.5)
    ax.set_title(f"8-Region Sensitivity, Utility & Learned Weights ({dataset.upper()})", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, ncol=3, loc="upper center")

    out = FIGURES_DIR / f"fig06_regions_{dataset}.png"
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Figures] Saved {out}")


def export_ablation_latex(dataset: str = "celebahq") -> None:
    p = RESULTS_DIR / f"exp01_ablation_{dataset}" / "summary_ablation.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Component Ablation of RAD-A on " + dataset.upper() + r".}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Variant & FN Re-ID (\%) $\downarrow$ & FN TAR@1\% $\downarrow$ & Gender (\%) $\uparrow$ & Pose ($^\circ$) $\downarrow$ & SSIM $\uparrow$ & FID $\downarrow$ \\",
        r"\midrule",
    ]
    for v_name, entry in data.items():
        m = entry.get("means", {})
        fn = entry.get("blackbox_facenet", {})
        clean = v_name.replace("_", r"\_")
        lines.append(
            f"{clean} & {fn.get('rank1_reid_pct', float('nan')):.2f} & "
            f"{fn.get('tar_at_far_1pct', float('nan')):.2f} & "
            f"{m.get('gender_match', float('nan')) * 100.0:.1f} & "
            f"{m.get('pose_mae_deg', float('nan')):.2f} & "
            f"{m.get('ssim', float('nan')):.4f} & "
            f"{entry.get('fid', float('nan')):.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out = FIGURES_DIR / f"table2_ablation_{dataset}.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Figures] Saved LaTeX table -> {out}")


def main() -> None:
    for ds in ["celebahq", "ffhq"]:
        plot_fig03_sweeps(ds)
        plot_fig05_tradeoff_scatter(ds)
        plot_fig06_region_sensitivity(ds)
        export_ablation_latex(ds)


if __name__ == "__main__":
    main()
