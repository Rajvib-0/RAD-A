"""Frozen RAD-A v1.0 configuration and hyperparameters."""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


REGION_NAMES: List[str] = [
    "left_eye",
    "right_eye",
    "nose",
    "mouth",
    "left_eyebrow",
    "right_eyebrow",
    "forehead",
    "jawline_contour",
]

PARSING_LABELS: Dict[str, List[int]] = {
    "skin": [1],
    "nose": [2],
    "left_eye": [4],
    "right_eye": [5],
    "left_eyebrow": [6],
    "right_eyebrow": [7],
    "mouth": [10, 11, 12],
}

# Anatomical expression/gaze utility priors combined with image-driven Sobel edge energy
EXPRESSION_UTILITY_PRIOR: Dict[str, float] = {
    "left_eye": 0.90,
    "right_eye": 0.90,
    "mouth": 0.95,
    "left_eyebrow": 0.75,
    "right_eyebrow": 0.75,
    "nose": 0.35,
    "forehead": 0.25,
    "jawline_contour": 0.45,
}

REGION_COLORS: Dict[str, Tuple[float, float, float]] = {
    "left_eye": (0.85, 0.15, 0.75),
    "right_eye": (0.15, 0.85, 0.20),
    "nose": (0.95, 0.35, 0.15),
    "mouth": (0.95, 0.25, 0.65),
    "left_eyebrow": (0.15, 0.80, 0.80),
    "right_eyebrow": (0.65, 0.20, 0.95),
    "forehead": (0.25, 0.55, 0.95),
    "jawline_contour": (0.95, 0.75, 0.15),
}


@dataclass
class RADAConfig:
    # Model checkpoints
    sd_model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    ip_adapter_repo: str = "h94/IP-Adapter-FaceID"
    ip_adapter_weight: str = "ip-adapter-faceid_sd15.bin"
    segformer_model_id: str = "jonathandinu/face-parsing"
    insightface_name: str = "buffalo_l"

    # Image & seed
    image_size: int = 512
    seed: int = 42
    device: str = "auto"  # auto | cuda | xpu | mps | cpu

    # Edit-Friendly DDPM Inversion (Huberman-Spiegelglas et al., CVPR 2024)
    num_diffusion_steps: int = 50
    skip: int = 35
    eta: float = 1.0

    # Adaptive Spatial Field M(x,y)
    mask_feather_sigma: float = 3.5
    neutralize_blur_sigma: float = 15.0
    area_norm_beta: float = 0.50
    lambda_privacy: float = 1.0
    lambda_utility: float = 0.50
    gamma_reg: float = 0.35
    alpha_min: float = 0.12
    alpha_max: float = 1.00
    target_face_mean: float = 0.85
    utility_prior_weight: float = 0.55
    utility_edge_weight: float = 0.45

    # On-Manifold Tilted Orthogonal Identity Steering
    steering_mode: str = "single_donor_tilted"  # single_donor_tilted | mean_template | random_orth | antipodal
    orth_weight: float = 0.85
    repel_weight: float = 0.35
    donor_max_abs_cos: float = 0.25
    id_emb_scale: float = 1.0

    # Spatially-Modulated CFG & Timestep Decay
    guidance_scale: float = 7.5
    ip_adapter_scale: float = 1.0
    cond_prompt: str = ""  # Empty text prompt for controlled, prompt-free evaluation
    use_timestep_decay: bool = True
    decay_floor: float = 0.45
    decay_power: float = 1.2

    # Dataset splits (matching NullFace IEEE FG 2026 scale)
    dev_gallery_size: int = 100
    celebahq_test_size: int = 4852
    ffhq_test_size: int = 4722
    ablation_test_size: int = 1000
    sweep_test_size: int = 1000
    region_test_size: int = 1000
    attack_test_size: int = 1000

    # Output directories
    data_root: str = "data"
    results_root: str = "results"
    figures_root: str = "figures"
    save_raw_images: bool = False
    save_qualitative_count: int = 8

    # Optional external black-box AdaFace checkpoint path (if downloaded)
    adaface_ckpt: str = ""
    extra_tags: Dict[str, str] = field(default_factory=dict)
