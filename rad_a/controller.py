"""Modules 2 & 3: Area-Normalized Identity Sensitivity S_i, Facial Utility U_i, and Continuous Spatial Field M(x,y)."""

from typing import Callable, Dict, Optional
import cv2
import numpy as np
from PIL import Image

from config import EXPRESSION_UTILITY_PRIOR, REGION_NAMES, RADAConfig


def _minmax_normalize(values: Dict[str, float]) -> Dict[str, float]:
    arr = np.array([values[r] for r in REGION_NAMES], dtype=np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if (hi - lo) <= 1e-8:
        return {r: 0.5 for r in REGION_NAMES}
    return {r: float((values[r] - lo) / (hi - lo + 1e-8)) for r in REGION_NAMES}


def compute_spatial_field(
    img: Image.Image,
    parsed: Dict[str, object],
    emb_orig: np.ndarray,
    embed_fn: Callable[[Image.Image], Optional[np.ndarray]],
    cfg: RADAConfig,
    use_area_norm: bool = True,
    use_utility_term: bool = True,
) -> Dict[str, object]:
    """Compute per-region S_i, U_i, closed-form alpha_i, and continuous spatial field M(x,y) in [0, 1]."""
    img_np = np.array(img).astype(np.float32)
    soft_masks: Dict[str, np.ndarray] = parsed["soft_masks"]  # type: ignore[assignment]
    face_mask: np.ndarray = parsed["face_mask"]  # type: ignore[assignment]
    cheek_only: np.ndarray = parsed["cheek_only"]  # type: ignore[assignment]

    # --- Module 2a: Identity Sensitivity S_i via region occlusion ---
    blurred = cv2.GaussianBlur(img_np, (0, 0), sigmaX=cfg.neutralize_blur_sigma)
    raw_S: Dict[str, float] = {}
    for r in REGION_NAMES:
        m = soft_masks[r][..., None]
        occluded = np.clip((1.0 - m) * img_np + m * blurred, 0, 255).astype(np.uint8)
        emb_occ = embed_fn(Image.fromarray(occluded))
        raw_S[r] = 1.0 if emb_occ is None else max(0.0, float(1.0 - np.dot(emb_orig, emb_occ)))

    face_area = float(face_mask.sum()) + 1e-6
    if use_area_norm and cfg.area_norm_beta > 0.0:
        scaled_S = {
            r: raw_S[r] / (((float(soft_masks[r].sum()) / face_area) + 0.01) ** cfg.area_norm_beta)
            for r in REGION_NAMES
        }
    else:
        scaled_S = dict(raw_S)

    # --- Module 2b: Facial Utility U_i via Sobel edge energy + anatomical prior ---
    gray = cv2.cvtColor(img_np.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    raw_edge = {
        r: float((grad * soft_masks[r]).sum() / (float(soft_masks[r].sum()) + 1e-6))
        for r in REGION_NAMES
    }

    norm_S = _minmax_normalize(scaled_S)
    norm_edge = _minmax_normalize(raw_edge)
    if use_utility_term:
        norm_U = _minmax_normalize(
            {
                r: cfg.utility_prior_weight * EXPRESSION_UTILITY_PRIOR[r] + cfg.utility_edge_weight * norm_edge[r]
                for r in REGION_NAMES
            }
        )
    else:
        norm_U = {r: 0.5 for r in REGION_NAMES}

    # --- Module 3: Closed-form convex controller & budget-conserving spatial map M(x,y) ---
    alphas_raw: Dict[str, float] = {}
    for r in REGION_NAMES:
        num = cfg.lambda_privacy * norm_S[r] + cfg.gamma_reg * cfg.target_face_mean
        den = 2.0 * cfg.lambda_utility * norm_U[r] + cfg.gamma_reg + 1e-8
        alphas_raw[r] = float(np.clip(num / den, cfg.alpha_min, cfg.alpha_max))

    M_regions = sum(alphas_raw[r] * soft_masks[r] for r in REGION_NAMES)
    M_raw = M_regions + cfg.target_face_mean * cheek_only

    # Normalize mean edit strength inside face to target_face_mean
    face_pixels = face_mask > 0.2
    mean_inside = float(M_raw[face_pixels].mean()) if np.any(face_pixels) else 1.0
    scale = cfg.target_face_mean / (mean_inside + 1e-6)
    M_map = np.clip(M_raw * scale * face_mask, 0.0, cfg.alpha_max).astype(np.float32)

    alphas = {
        r: float(np.clip(alphas_raw[r] * scale, cfg.alpha_min, cfg.alpha_max))
        for r in REGION_NAMES
    }

    return {
        "raw_S": raw_S,
        "norm_S": norm_S,
        "norm_U": norm_U,
        "alphas": alphas,
        "M_map": M_map,
    }
