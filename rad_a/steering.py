"""Module 4: On-Manifold Tilted Orthogonal Identity Steering with Gender+Age-Matched Dev Gallery."""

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
    def __init__(self, male_embs, female_embs, cfg: RADAConfig, male_ages=None, female_ages=None):
        self.cfg = cfg
        self.male_embs = male_embs.astype(np.float32) if len(male_embs) else np.zeros((0, 512), dtype=np.float32)
        self.female_embs = female_embs.astype(np.float32) if len(female_embs) else np.zeros((0, 512), dtype=np.float32)
        self.male_ages = male_ages.astype(np.float32) if male_ages is not None else np.full((len(self.male_embs),), np.nan, dtype=np.float32)
        self.female_ages = female_ages.astype(np.float32) if female_ages is not None else np.full((len(self.female_embs),), np.nan, dtype=np.float32)
        self.all_embs = np.vstack([self.male_embs, self.female_embs]) if (len(self.male_embs) + len(self.female_embs)) > 0 else np.zeros((0, 512), dtype=np.float32)
        self.all_ages = np.concatenate([self.male_ages, self.female_ages]) if len(self.all_embs) > 0 else np.zeros((0,), dtype=np.float32)

    @classmethod
    def build_or_load(cls, dev_paths: List[Path], cache_path: Path, face_analyzer, cfg: RADAConfig):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            data = np.load(cache_path)
            if "male_ages" in data and "female_ages" in data:
                return cls(data["male_embs"], data["female_embs"], cfg, data["male_ages"], data["female_ages"])

        male_list, female_list, male_a, female_a = [], [], [], []
        for p in tqdm(dev_paths, desc="Building Dev donor gallery (gender+age)"):
            img = Image.open(p).convert("RGB").resize((cfg.image_size, cfg.image_size), Image.BICUBIC)
            attrs = face_analyzer.extract_arcface_attributes(img)
            if attrs is None:
                continue
            emb, g, a = attrs["embedding"], attrs["gender"], float(attrs.get("age", np.nan))
            if g == 1:
                male_list.append(emb); male_a.append(a)
            elif g == 0:
                female_list.append(emb); female_a.append(a)

        m_arr = np.stack(male_list, axis=0) if male_list else np.zeros((0, 512), dtype=np.float32)
        f_arr = np.stack(female_list, axis=0) if female_list else np.zeros((0, 512), dtype=np.float32)
        m_age, f_age = np.array(male_a, dtype=np.float32), np.array(female_a, dtype=np.float32)
        np.savez_compressed(cache_path, male_embs=m_arr, female_embs=f_arr, male_ages=m_age, female_ages=f_age)
        print(f"[Steering] Saved Dev gallery | Male: {len(m_arr)} | Female: {len(f_arr)}")
        return cls(m_arr, f_arr, cfg, m_age, f_age)

    def _get_pool(self, gender: Optional[int]):
        if gender == 1 and len(self.male_embs) > 0:
            return self.male_embs, self.male_ages
        if gender == 0 and len(self.female_embs) > 0:
            return self.female_embs, self.female_ages
        return self.all_embs, self.all_ages

    def compute_target_embedding(self, emb_orig, gender, image_key, mode=None, orth_weight=None, repel_weight=None, age=None):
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

        pool, ages = self._get_pool(gender)
        if len(pool) == 0:
            r = rng.standard_normal(e_orig.shape).astype(np.float32)
            e_orth = _normalize(r - float(np.dot(r, e_orig)) * e_orig)
            e_target = _normalize(w_orth * e_orth - w_repel * e_orig)
            return e_target, {"cos_orig_target": float(np.dot(e_orig, e_target)), "donor_pool_size": 0.0}

        sims = np.abs(pool @ e_orig)
        valid_idx = np.where(sims < self.cfg.donor_max_abs_cos)[0]
        if len(valid_idx) == 0:
            valid_idx = np.argsort(sims)[: max(1, min(5, len(pool)))]

        if age is not None and np.isfinite(age):
            age_diffs = np.abs(ages[valid_idx] - float(age))
            finite_mask = np.isfinite(age_diffs)
            if np.any(finite_mask):
                cand, diffs = valid_idx[finite_mask], age_diffs[finite_mask]
                close = cand[diffs <= 12.0]
                valid_idx = close if len(close) > 0 else cand[np.argsort(diffs)[: min(5, len(cand))]]

        if m == "mean_template":
            e_ref = _normalize(pool[valid_idx].mean(axis=0))
        elif m == "single_donor_tilted":
            e_ref = _normalize(pool[int(rng.choice(valid_idx))])
        else:
            raise ValueError(f"Unknown steering mode '{m}'.")

        e_orth = _normalize(e_ref - float(np.dot(e_ref, e_orig)) * e_orig)
        e_target = _normalize(w_orth * e_orth - w_repel * e_orig)
        return e_target, {"cos_orig_target": float(np.dot(e_orig, e_target)), "donor_pool_size": float(len(valid_idx))}
