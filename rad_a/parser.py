"""Module 1: 8-Region Semantic Face Parsing (SegFormer) with Boundary-Normalized Feathering."""

from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

from config import PARSING_LABELS, REGION_COLORS, REGION_NAMES, RADAConfig


class SemanticFaceParser:
    """Parses a 512x512 face into 8 disjoint semantic regions plus remaining facial skin."""

    def __init__(self, cfg: RADAConfig, device: str):
        self.cfg = cfg
        self.device = "cuda" if device == "cuda" else "cpu"
        self.processor = SegformerImageProcessor.from_pretrained(cfg.segformer_model_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(cfg.segformer_model_id).to(self.device).eval()

    @torch.no_grad()
    def parse(self, img: Image.Image) -> Dict[str, object]:
        H, W = img.height, img.width
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits
        seg_map = (
            F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
            .argmax(dim=1)[0]
            .cpu()
            .numpy()
        )

        skin = np.isin(seg_map, PARSING_LABELS["skin"]).astype(np.float32)
        brows = np.isin(seg_map, PARSING_LABELS["left_eyebrow"] + PARSING_LABELS["right_eyebrow"])
        mouth = np.isin(seg_map, PARSING_LABELS["mouth"])

        raw_masks: Dict[str, np.ndarray] = {
            r: np.isin(seg_map, PARSING_LABELS[r]).astype(np.float32)
            for r in ["left_eye", "right_eye", "nose", "mouth", "left_eyebrow", "right_eyebrow"]
        }

        # Forehead = facial skin above upper eyebrow boundary
        brow_ys = np.where(brows)[0]
        brow_y = int(np.min(brow_ys)) if len(brow_ys) > 0 else int(0.32 * H)
        forehead = skin.copy()
        forehead[brow_y:, :] = 0.0
        raw_masks["forehead"] = forehead

        # Jawline contour = outer rim of lower facial skin below mouth top
        mouth_ys = np.where(mouth)[0]
        lower_y = int(np.min(mouth_ys)) if len(mouth_ys) > 0 else int(0.60 * H)
        eroded = cv2.erode(skin.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(np.float32)
        jawline = np.clip(skin - eroded, 0.0, 1.0)
        jawline[:lower_y, :] = 0.0
        raw_masks["jawline_contour"] = jawline

        # Gaussian feathering + boundary partition normalization (sum <= 1.0)
        sigma = self.cfg.mask_feather_sigma
        soft_masks: Dict[str, np.ndarray] = {}
        for r in REGION_NAMES:
            m = cv2.GaussianBlur(raw_masks[r], (0, 0), sigmaX=sigma)
            if m.max() > 1e-6:
                m = np.clip(m / max(float(m.max()), 1.0), 0.0, 1.0)
            soft_masks[r] = m.astype(np.float32)

        stack = np.stack([soft_masks[r] for r in REGION_NAMES], axis=0)
        stack = stack / np.maximum(stack.sum(axis=0, keepdims=True), 1.0)
        for idx, r in enumerate(REGION_NAMES):
            soft_masks[r] = stack[idx]

        # Full face mask & remaining cheeks mask
        full_face_bin = np.isin(seg_map, [1, 2, 4, 5, 6, 7, 10, 11, 12]).astype(np.float32)
        face_mask = np.clip(cv2.GaussianBlur(full_face_bin, (0, 0), sigmaX=sigma), 0.0, 1.0).astype(np.float32)
        region_union = np.clip(sum(soft_masks[r] for r in REGION_NAMES), 0.0, 1.0)
        cheek_only = np.clip(face_mask - region_union, 0.0, 1.0).astype(np.float32)

        # Binary baseline mask (used only in exp01_ablation Row 1)
        eyes_mouth_bin = np.isin(seg_map, [4, 5, 10, 11, 12]).astype(np.uint8)
        eyes_mouth_dil = cv2.dilate(eyes_mouth_bin, np.ones((15, 15), np.uint8)).astype(np.float32)
        binary_eyes_mouth_mask = np.clip(
            cv2.GaussianBlur(np.clip(full_face_bin * (1.0 - eyes_mouth_dil), 0.0, 1.0), (0, 0), sigmaX=sigma),
            0.0, 1.0,
        ).astype(np.float32)

        return {
            "seg_map": seg_map,
            "skin": skin,
            "raw_masks": raw_masks,
            "soft_masks": soft_masks,
            "face_mask": face_mask,
            "cheek_only": cheek_only,
            "binary_eyes_mouth_mask": binary_eyes_mouth_mask,
            "colorful_vis": render_colorful_semantic_map(img, raw_masks, skin),
        }


def render_colorful_semantic_map(
    img: Image.Image, raw_masks: Dict[str, np.ndarray], skin_mask: np.ndarray
) -> np.ndarray:
    """Render a clean 8-region semantic overlay for paper visualizations."""
    base = np.array(img).astype(np.float32) / 255.0
    overlay = base.copy()
    skin_bool = skin_mask > 0.5
    overlay[skin_bool] = 0.45 * overlay[skin_bool] + 0.55 * np.array([0.20, 0.45, 0.92])
    for r in REGION_NAMES:
        m = raw_masks[r] > 0.5
        if np.any(m):
            col = np.array(REGION_COLORS[r], dtype=np.float32)
            overlay[m] = 0.35 * base[m] + 0.65 * col
    return np.clip(overlay, 0.0, 1.0)


def apply_localized_keep_constraint(
    spatial_map: np.ndarray,
    parsed: Dict[str, object],
    keep_mode: Optional[str] = None,
    sigma: float = 3.5,
) -> np.ndarray:
    """Optionally zero-out a specific clinical/behavioral region (keep_eyes, keep_mouth, keep_nose, keep_cheek)."""
    if not keep_mode:
        return spatial_map
    raw_masks: Dict[str, np.ndarray] = parsed["raw_masks"]  # type: ignore[assignment]
    if keep_mode == "keep_eyes":
        keep = np.clip(raw_masks["left_eye"] + raw_masks["right_eye"], 0.0, 1.0)
    elif keep_mode == "keep_mouth":
        keep = raw_masks["mouth"]
    elif keep_mode == "keep_nose":
        keep = raw_masks["nose"]
    elif keep_mode == "keep_cheek":
        keep = parsed["cheek_only"]  # type: ignore[assignment]
    else:
        raise ValueError(f"Unknown keep_mode '{keep_mode}'.")

    keep_soft = np.clip(cv2.GaussianBlur(keep.astype(np.float32), (0, 0), sigmaX=sigma), 0.0, 1.0)
    return np.clip(spatial_map * (1.0 - keep_soft), 0.0, 1.0).astype(np.float32)
