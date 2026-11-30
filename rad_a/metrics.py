"""Comprehensive White-Box (ArcFace) & Black-Box (FaceNet, Secondary Recognizer) + Utility + FID Evaluation Suite.

Supports both:
  - 1:N Identification: Rank-1 and Rank-5 Re-ID (%)
  - 1:1 Verification: TAR@FAR=1%, TAR@FAR=0.1%, ROC-AUC, Mean Cosine Similarity, L2 Distance
  - Behavioral & Demographic Utility: Head Pose MAE (deg), Expression Landmark Dist, Gender Acc, Age MAE, Detection Rate, BBox IoU
  - Image Quality: SSIM, PSNR, LPIPS (AlexNet), and dataset-level FID (Inception-v3)
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
from scipy import linalg
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim
import torch
import torch.nn.functional as F
from torchvision import models, transforms

from config import RADAConfig


def _l2_norm(v: np.ndarray) -> np.ndarray:
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def compute_bbox_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter + 1e-8
    return float(inter / union)


def compute_identification_and_verification(
    orig_embs: np.ndarray,
    anon_embs: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute 1:N Identification (Rank-1, Rank-5 Re-ID %) and 1:1 Verification (TAR@FAR=1%, 0.1%, ROC-AUC).

    Calibrates FAR thresholds on imposter pairs from orig_embs (off-diagonal pairs), then measures
    how many (orig_i, anon_i) pairs exceed those thresholds.
    """
    if valid_mask is not None:
        orig_embs = orig_embs[valid_mask]
        anon_embs = anon_embs[valid_mask]

    n = len(orig_embs)
    if n < 2:
        return {
            "n_valid": float(n),
            "rank1_reid_pct": float("nan"),
            "rank5_reid_pct": float("nan"),
            "tar_at_far_1pct": float("nan"),
            "tar_at_far_01pct": float("nan"),
            "mean_cosine": float("nan"),
            "mean_l2_dist": float("nan"),
            "roc_auc": float("nan"),
        }

    # L2 normalize rows
    O = orig_embs / (np.linalg.norm(orig_embs, axis=1, keepdims=True) + 1e-8)
    A = anon_embs / (np.linalg.norm(anon_embs, axis=1, keepdims=True) + 1e-8)

    # 1:N Identification: probe = anon_i, gallery = all orig_j
    sim_matrix = A @ O.T  # (N, N)
    sorted_idx = np.argsort(-sim_matrix, axis=1)
    targets = np.arange(n)[:, None]
    rank1 = float(np.mean(sorted_idx[:, :1] == targets) * 100.0)
    k5 = min(5, n)
    rank5 = float(np.mean(np.any(sorted_idx[:, :k5] == targets, axis=1)) * 100.0)

    # 1:1 Verification: genuine scores = cos(orig_i, anon_i); imposter scores = off-diagonal cos(orig_i, orig_j)
    pair_sims = np.sum(O * A, axis=1)
    pair_l2 = np.linalg.norm(O - A, axis=1)

    orig_sim = O @ O.T
    tri_u = orig_sim[np.triu_indices(n, k=1)]
    thr_1pct = float(np.quantile(tri_u, 0.99))
    thr_01pct = float(np.quantile(tri_u, 0.999))
    tar_1pct = float(np.mean(pair_sims >= thr_1pct) * 100.0)
    tar_01pct = float(np.mean(pair_sims >= thr_01pct) * 100.0)

    # Approximate ROC-AUC between anonymized genuine pairs and imposter pairs
    rng = np.random.default_rng(42)
    imp_sample = tri_u if len(tri_u) <= 50000 else rng.choice(tri_u, size=50000, replace=False)
    auc = float(np.mean(pair_sims[:, None] > imp_sample[None, :]) + 0.5 * np.mean(pair_sims[:, None] == imp_sample[None, :]))

    return {
        "n_valid": float(n),
        "rank1_reid_pct": rank1,
        "rank5_reid_pct": rank5,
        "tar_at_far_1pct": tar_1pct,
        "tar_at_far_01pct": tar_01pct,
        "mean_cosine": float(np.mean(pair_sims)),
        "mean_l2_dist": float(np.mean(pair_l2)),
        "roc_auc": auc,
    }


def compute_fid_from_features(feats_real: np.ndarray, feats_fake: np.ndarray) -> float:
    """Compute Fréchet Inception Distance (FID) from two (N, 2048) Inception-v3 feature arrays."""
    if len(feats_real) < 2 or len(feats_fake) < 2:
        return float("nan")
    mu1, sigma1 = np.mean(feats_real, axis=0), np.cov(feats_real, rowvar=False)
    mu2, sigma2 = np.mean(feats_fake, axis=0), np.cov(feats_fake, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff.dot(diff) + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(0.0, fid)


class RADAEvaluator:
    """Unified white-box + black-box + utility + perceptual quality evaluator."""

    def __init__(self, cfg: RADAConfig, device: str):
        self.cfg = cfg
        self.device = device
        # Evaluation encoders run safely in float32 on device (or CPU if XPU lacks an op)
        self.eval_device = device if device == "cuda" else "cpu"

        # 1. White-box ArcFace (InsightFace buffalo_l) — always CPUExecutionProvider for stability
        from insightface.app import FaceAnalysis
        self.arcface = FaceAnalysis(name=cfg.insightface_name, providers=["CPUExecutionProvider"])
        self.arcface.prepare(ctx_id=-1, det_size=(640, 640))

        # 2. Black-box FaceNet (facenet-pytorch InceptionResnetV1 vggface2)
        self.facenet = None
        try:
            from facenet_pytorch import InceptionResnetV1
            self.facenet = InceptionResnetV1(pretrained="vggface2").eval().to(self.eval_device)
        except Exception as exc:
            print(f"[Metrics] Warning: facenet-pytorch not available ({exc}). Install facenet-pytorch for black-box FaceNet.")

        # 3. Black-box Secondary Recognizer (AdaFace checkpoint if provided, else InsightFace antelopev2 / buffalo_s)
        self.adaface_model = None
        self.secondary_bb = None
        if cfg.adaface_ckpt and Path(cfg.adaface_ckpt).exists():
            try:
                self.adaface_model = torch.jit.load(cfg.adaface_ckpt, map_location=self.eval_device).eval()
                print(f"[Metrics] Loaded TorchScript AdaFace checkpoint from {cfg.adaface_ckpt}")
            except Exception as exc:
                print(f"[Metrics] Could not load AdaFace TorchScript ({exc}); falling back to secondary InsightFace.")
        if self.adaface_model is None:
            try:
                self.secondary_bb = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
                self.secondary_bb.prepare(ctx_id=-1, det_size=(640, 640))
            except Exception as exc:
                print(f"[Metrics] Secondary black-box recognizer unavailable ({exc}).")

        # 4. Perceptual LPIPS (AlexNet)
        self.lpips_fn = None
        try:
            import lpips
            self.lpips_fn = lpips.LPIPS(net="alex").eval().to(self.eval_device)
        except Exception as exc:
            print(f"[Metrics] Warning: lpips not available ({exc}).")

        # 5. Inception-v3 feature extractor for dataset-level FID
        weights = models.Inception_V3_Weights.DEFAULT
        inc = models.inception_v3(weights=weights, transform_input=False)
        inc.fc = torch.nn.Identity()
        self.inception = inc.eval().to(self.eval_device)
        self.inc_transform = transforms.Compose([
            transforms.Resize((299, 299), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract_arcface_attributes(self, img: Image.Image) -> Optional[Dict[str, object]]:
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        faces = self.arcface.get(bgr)
        pad = 0
        if not faces:
            pad = 128
            bgr_pad = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            faces = self.arcface.get(bgr_pad)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        if pad > 0:
            face.bbox = np.array(face.bbox, dtype=np.float32) - pad
            if getattr(face, 'landmark_2d_106', None) is not None:
                face.landmark_2d_106 = np.array(face.landmark_2d_106, dtype=np.float32) - pad
        return {
            "embedding": _l2_norm(face.normed_embedding),
            "bbox": np.array(face.bbox, dtype=np.float32),
            "gender": getattr(face, "gender", None),
            "age": float(getattr(face, "age", np.nan)),
            "pose": np.array(face.pose, dtype=np.float32) if getattr(face, "pose", None) is not None else None,
            "kps": np.array(face.landmark_2d_106, dtype=np.float32)
            if getattr(face, "landmark_2d_106", None) is not None
            else None,
        }

    def get_arcface_embedding(self, img: Image.Image) -> Optional[np.ndarray]:
        attrs = self.extract_arcface_attributes(img)
        return None if attrs is None else attrs["embedding"]  # type: ignore[return-value]

    @torch.no_grad()
    def get_facenet_embedding(self, img: Image.Image, bbox: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        if self.facenet is None:
            return None
        crop = img
        if bbox is not None:
            w, h = img.size
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if (x2 - x1) > 20 and (y2 - y1) > 20:
                crop = img.crop((x1, y1, x2, y2))
        crop = crop.resize((160, 160), Image.BICUBIC)
        arr = (np.array(crop).astype(np.float32) - 127.5) / 128.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.eval_device)
        emb = self.facenet(t)[0].detach().float().cpu().numpy()
        return _l2_norm(emb)

    @torch.no_grad()
    def get_secondary_bb_embedding(self, img: Image.Image, bbox: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        if self.adaface_model is not None:
            crop = img
            if bbox is not None:
                w, h = img.size
                x1, y1, x2, y2 = [max(0, int(round(v))) for v in bbox]
                x2, y2 = min(w, x2), min(h, y2)
                if (x2 - x1) > 20 and (y2 - y1) > 20:
                    crop = img.crop((x1, y1, x2, y2))
            crop = crop.resize((112, 112), Image.BICUBIC)
            bgr = np.array(crop)[:, :, ::-1].astype(np.float32) / 255.0
            bgr = (bgr - 0.5) / 0.5
            t = torch.from_numpy(bgr).permute(2, 0, 1).unsqueeze(0).to(self.eval_device)
            out = self.adaface_model(t)
            feat = out[0] if isinstance(out, (tuple, list)) else out
            return _l2_norm(feat[0].detach().float().cpu().numpy())

        if self.secondary_bb is not None:
            bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            faces = self.secondary_bb.get(bgr)
            if not faces:
                return None
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            return _l2_norm(face.normed_embedding)
        return None

    @torch.no_grad()
    def get_inception_features(self, img: Image.Image) -> np.ndarray:
        t = self.inc_transform(img).unsqueeze(0).to(self.eval_device)
        feat = self.inception(t)[0].detach().float().cpu().numpy()
        return feat.astype(np.float32)

    @torch.no_grad()
    def evaluate_pair(
        self,
        orig: Image.Image,
        anon: Image.Image,
        orig_attrs: Optional[Dict[str, object]] = None,
    ) -> Tuple[Dict[str, float], Dict[str, Optional[np.ndarray]]]:
        """Compute all per-image metrics + return embeddings for dataset-level 1:N, 1:1, and FID."""
        o_attr = orig_attrs if orig_attrs is not None else self.extract_arcface_attributes(orig)
        a_attr = self.extract_arcface_attributes(anon)

        o_np, a_np = np.array(orig), np.array(anon)
        ssim_v = float(sk_ssim(o_np, a_np, channel_axis=2, data_range=255))
        psnr_v = float(sk_psnr(o_np, a_np, data_range=255))

        lpips_v = float("nan")
        if self.lpips_fn is not None:
            t_o = torch.from_numpy(o_np.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self.eval_device)
            t_a = torch.from_numpy(a_np.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self.eval_device)
            lpips_v = float(self.lpips_fn(t_o, t_a).item())

        face_detected = 1.0 if a_attr is not None else 0.0
        arc_cos = float("nan")
        bbox_iou = float("nan")
        gender_match = float("nan")
        age_mae = float("nan")
        pose_mae_deg = float("nan")
        expr_lmk_dist = float("nan")

        if o_attr is not None and a_attr is not None:
            arc_cos = float(np.dot(o_attr["embedding"], a_attr["embedding"]))
            bbox_iou = compute_bbox_iou(o_attr["bbox"], a_attr["bbox"])
            if o_attr["gender"] is not None and a_attr["gender"] is not None:
                gender_match = float(o_attr["gender"] == a_attr["gender"])
            if np.isfinite(o_attr["age"]) and np.isfinite(a_attr["age"]):
                age_mae = float(abs(o_attr["age"] - a_attr["age"]))
            if o_attr["pose"] is not None and a_attr["pose"] is not None:
                pose_mae_deg = float(np.mean(np.abs(o_attr["pose"] - a_attr["pose"])))
            if o_attr["kps"] is not None and a_attr["kps"] is not None:
                # Normalize 106-pt landmark shift by inter-ocular/bbox scale
                bw = max(1.0, float(o_attr["bbox"][2] - o_attr["bbox"][0]))
                expr_lmk_dist = float(np.mean(np.linalg.norm(o_attr["kps"] - a_attr["kps"], axis=1)) / bw)

        fn_o = self.get_facenet_embedding(orig, None if o_attr is None else o_attr["bbox"])
        fn_a = self.get_facenet_embedding(anon, None if a_attr is None else a_attr["bbox"])
        fn_cos = float(np.dot(fn_o, fn_a)) if (fn_o is not None and fn_a is not None) else float("nan")
        fn_l2 = float(np.linalg.norm(fn_o - fn_a)) if (fn_o is not None and fn_a is not None) else float("nan")

        bb2_o = self.get_secondary_bb_embedding(orig, None if o_attr is None else o_attr["bbox"])
        bb2_a = self.get_secondary_bb_embedding(anon, None if a_attr is None else a_attr["bbox"])
        bb2_cos = float(np.dot(bb2_o, bb2_a)) if (bb2_o is not None and bb2_a is not None) else float("nan")

        inc_o = self.get_inception_features(orig)
        inc_a = self.get_inception_features(anon)

        metrics = {
            "face_detected": face_detected,
            "arcface_cos_wb": arc_cos,
            "facenet_cos_bb": fn_cos,
            "facenet_l2_bb": fn_l2,
            "secondary_bb_cos": bb2_cos,
            "gender_match": gender_match,
            "age_mae": age_mae,
            "pose_mae_deg": pose_mae_deg,
            "expr_lmk_dist": expr_lmk_dist,
            "bbox_iou": bbox_iou,
            "ssim": ssim_v,
            "psnr": psnr_v,
            "lpips": lpips_v,
        }
        artifacts = {
            "arc_orig": None if o_attr is None else o_attr["embedding"],
            "arc_anon": None if a_attr is None else a_attr["embedding"],
            "fn_orig": fn_o,
            "fn_anon": fn_a,
            "bb2_orig": bb2_o,
            "bb2_anon": bb2_a,
            "inc_orig": inc_o,
            "inc_anon": inc_a,
        }
        return metrics, artifacts
