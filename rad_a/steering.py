"""Module 4: On-Manifold Tilted Orthogonal Identity Steering with Disjoint Dev Donor Gallery."""

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
from tqdm import tqdm

from config import RADAConfig


def _normalize(v: np.ndarray) -> np.ndarray:
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def _deterministic_seed(base_seed: int, key: str) -> int:
    h = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


class OnManifoldIdentitySteerer:
    """Maintains a leak-free Dev donor gallery and computes on-manifold orthogonal target embeddings."""

    def __init__(self, male_embs: np.ndarray, female_embs: np.ndarray, cfg: RADAConfig):
        self.cfg = cfg
        self.male_embs = male_embs.astype(np.float32) if len(male_embs) else np.zeros((0, 512), dtype=np.float32)
        self.female_embs = female_embs.astype(np.float32) if len(female_embs) else np.zeros((0, 512), dtype=np.float32)
        self.all_embs = (
            np.vstack([self.male_embs, self.female_embs])
            if (len(self.male_embs) + len(self.female_embs)) > 0
            else np.zeros((0, 512), dtype=np.float32)
        )

    @classmethod
    def build_or_load(
        cls,
        dev_paths: List[Path],
        cache_path: Path,
        face_analyzer,
        cfg: RADAConfig,
    ) -> "OnManifoldIdentitySteerer":
        """Build (or load cached) gender-stratified ArcFace embeddings from the disjoint Dev split."""
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            data = np.load(cache_path)
            return cls(data["male_embs"], data["female_embs"], cfg)

        male_list: List[np.ndarray] = []
        female_list: List[np.ndarray] = []
        for p in tqdm(dev_paths, desc="Building Dev donor gallery"):
            img = Image.open(p).convert("RGB").resize((cfg.image_size, cfg.image_size), Image.BICUBIC)
            attrs = face_analyzer.extract_arcface_attributes(img)
            if attrs is None:
                continue
            emb = attrs["embedding"]
            g = attrs["gender"]
            if g == 1:
                male_list.append(emb)
            elif g == 0:
                female_list.append(emb)

        male_arr = np.stack(male_list, axis=0) if male_list else np.zeros((0, 512), dtype=np.float32)
        female_arr = np.stack(female_list, axis=0) if female_list else np.zeros((0, 512), dtype=np.float32)
        np.savez_compressed(cache_path, male_embs=male_arr, female_embs=female_arr)
        print(f"[Steering] Saved Dev gallery to {cache_path} | Male: {len(male_arr)} | Female: {len(female_arr)}")
        return cls(male_arr, female_arr, cfg)

    def _get_pool(self, gender: Optional[int]) -> np.ndarray:
        if gender == 1 and len(self.male_embs) > 0:
            return self.male_embs
        if gender == 0 and len(self.female_embs) > 0:
            return self.female_embs
        return self.all_embs

    def compute_target_embedding(
        self,
        emb_orig: np.ndarray,
        gender: Optional[int],
        image_key: str,
        mode: Optional[str] = None,
        orth_weight: Optional[float] = None,
        repel_weight: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Compute target ArcFace embedding e_target cleanly (no double-negative hacks).

        Modes:
          - 'single_donor_tilted' (RAD-A v1.0 default): picks one real same-gender donor with |cos| < 0.25,
            orthogonalizes via Gram-Schmidt, and tilts by (orth_weight, -repel_weight).
          - 'mean_template': averages qualifying same-gender donors, then Gram-Schmidt + tilt.
          - 'random_orth': off-manifold Gaussian Gram-Schmidt orthogonal vector (ablation).
          - 'antipodal': raw -e_orig negation (NullFace baseline ablation).
        """
        m = mode or self.cfg.steering_mode
        w_orth = self.cfg.orth_weight if orth_weight is None else orth_weight
        w_repel = self.cfg.repel_weight if repel_weight is None else repel_weight
        e_orig = _normalize(emb_orig)

        if m == "antipodal":
            e_target = -e_orig
            return e_target, {"cos_orig_target": float(np.dot(e_orig, e_target)), "donor_pool_size": 0.0}

        rng = np.random.default_rng(_deterministic_seed(self.cfg.seed, f"{m}:{image_key}"))

        if m == "random_orth":
            r = rng.standard_normal(e_orig.shape).astype(np.float32)
            e_orth = _normalize(r - float(np.dot(r, e_orig)) * e_orig)
            e_target = _normalize(w_orth * e_orth - w_repel * e_orig)
            return e_target, {"cos_orig_target": float(np.dot(e_orig, e_target)), "donor_pool_size": 0.0}

        pool = self._get_pool(gender)
        if len(pool) == 0:
            # Safe fallback if Dev pool is empty
            r = rng.standard_normal(e_orig.shape).astype(np.float32)
            e_orth = _normalize(r - float(np.dot(r, e_orig)) * e_orig)
            e_target = _normalize(w_orth * e_orth - w_repel * e_orig)
            return e_target, {"cos_orig_target": float(np.dot(e_orig, e_target)), "donor_pool_size": 0.0}

        sims = np.abs(pool @ e_orig)
        valid_idx = np.where(sims < self.cfg.donor_max_abs_cos)[0]
        if len(valid_idx) == 0:
            # Pick least similar donors if threshold is too tight on a tiny gallery
            valid_idx = np.argsort(sims)[: max(1, min(5, len(pool)))]

        if m == "mean_template":
            e_ref = _normalize(pool[valid_idx].mean(axis=0))
        elif m == "single_donor_tilted":
            chosen = int(rng.choice(valid_idx))
            e_ref = _normalize(pool[chosen])
        else:
            raise ValueError(f"Unknown steering mode '{m}'.")

        # Gram-Schmidt orthogonalization + slight repulsion tilt
        e_orth = _normalize(e_ref - float(np.dot(e_ref, e_orig)) * e_orig)
        e_target = _normalize(w_orth * e_orth - w_repel * e_orig)
        return e_target, {
            "cos_orig_target": float(np.dot(e_orig, e_target)),
            "donor_pool_size": float(len(valid_idx)),
        }
