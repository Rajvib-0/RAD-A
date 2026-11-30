"""Qualitative visual grid utilities for RAD-A paper figures."""

from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def save_teaser_grid(samples: List[Dict[str, object]], out_path: Path) -> None:
    """Save a clean N x 4 qualitative grid: Original | 8-Region Map | Spatial Map M(x,y) | RAD-A Output."""
    if not samples:
        return
    n = len(samples)
    fig, axes = plt.subplots(n, 4, figsize=(13.5, 3.3 * n), dpi=220)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Original", "8-Region Parser", "Spatial Map M(x,y)", "RAD-A (Ours)"]
    for r, s in enumerate(samples):
        axes[r, 0].imshow(s["orig"])
        axes[r, 1].imshow(s["colorful_vis"])
        im = axes[r, 2].imshow(s["M_map"], cmap="magma", vmin=0.0, vmax=1.0)
        axes[r, 3].imshow(s["anon"])
        if r == 0:
            for c, title in enumerate(col_titles):
                axes[r, c].set_title(title, fontsize=11, fontweight="bold")
        for c in range(4):
            axes[r, c].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_strip_grid(
    orig: Image.Image,
    labeled_outputs: List[tuple],
    out_path: Path,
    suptitle: str = "",
) -> None:
    """Save a 1-row visual sweep strip (Original + each variant with its metric subtitle)."""
    ncols = 1 + len(labeled_outputs)
    fig, axes = plt.subplots(1, ncols, figsize=(3.0 * ncols, 3.4), dpi=220)
    axes[0].imshow(orig)
    axes[0].set_title("Original", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    for idx, (label, im) in enumerate(labeled_outputs, start=1):
        axes[idx].imshow(im)
        axes[idx].set_title(label, fontsize=9.5)
        axes[idx].axis("off")

    if suptitle:
        fig.suptitle(suptitle, fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
