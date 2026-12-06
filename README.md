# RAD-A: Region-Adaptive Diffusion Anonymization

Training-free face anonymization on a frozen Stable Diffusion model. RAD-A extends NullFace (Kung et al., IEEE FG 2026) and is implemented from scratch with no NullFace code dependency.

<img src="assets/fig_rada_arch.png" width="700" alt="Architecture diagram">

## What it does

RAD-A replaces three parts of NullFace:

| NullFace | RAD-A | 
| ----- | ----- | 
| Hard binary mask, same edit strength everywhere | **Continuous spatial map** `M(x,y)` in `[0, 1]` from a closed-form convex solution per facial region | 
| Negated identity embedding (`-e_id`, cosine = -1), off the face manifold | **Donor steering**: a real gender- and age-matched donor, made orthogonal to the source via Gram-Schmidt, plus a controlled repulsion tilt | 
| Constant guidance over time | **Timestep-decayed guidance** `w_t` | 

Pipeline:

1. **Region analysis.** SegFormer splits the face into 8 regions (left/right eyes, left/right eyebrows, nose, mouth, forehead, jawline). Each region gets an identity-sensitivity score (area-normalized ArcFace occlusion drop) and a utility score (Sobel edges plus an anatomical prior).

2. **Spatial field.** Sensitivity and utility are combined into a per-region edit strength (`0.12` to `1.0`), then feathered into `M(x,y)`. The nose gets the strongest editing and the eyes the gentlest.

3. **Steering and denoising.** Edit-Friendly DDPM inversion followed by IP-Adapter FaceID denoising, steered toward the donor-based target embedding and modulated by `M(x,y)` and `w_t`.

## Results

Evaluated on 1,000 unseen test images per dataset (8 denoising steps, default steering angle `112.4°`). NullFace numbers are from its published Table II (`n = 1,000`, 30 steps).

| Dataset | Method | FID (↓) | Pose Error (↓) | Gaze Error (rad, ↓) | 
| ----- | ----- | ----- | ----- | ----- | 
| CelebA-HQ | NullFace | 18.84 | 3.32° | **0.214** | 
| CelebA-HQ | **RAD-A** | **10.59** | **0.83°** | 0.255 | 
| FFHQ | NullFace | 21.12 | 3.44° | **0.237** | 
| FFHQ | **RAD-A** | **12.43** | **0.94°** | 0.280 | 

Key findings:

* **Automated region importance:** The nose is ranked highest in identity sensitivity automatically (`S = 0.989`, `alpha = 0.997`), matching NullFace Table III's nose-leakage observation.

* **Component ablation (`n = 500`):** Compared to a binary-mask + antipodal baseline on identical DDPM inversions, LPIPS drops by **32.5%**, pose error by **31.3%**, and expression error by **29.6%**.

* **Privacy–utility control (`n = 100`):** Increasing the steering angle to `180°` (with `M(x,y)` and `w_t` active) reaches **0.0% FaceNet TAR@0.1% FAR** (`ROC-AUC = 0.493`) in 8 steps.

* **Reversal resistance (`n = 500`):** Re-applying antipodal or orthogonal steering without the secret donor strictly lowers similarity and does not recover the original identity.

* **Trade-offs:** Gaze error is slightly higher than NullFace, and raw identity suppression at the balanced default (`112.4°`) is gentler than full antipodal steering; increasing the tilt angle recovers strict privacy.

<img src="assets/fig_teaser_chq.jpg" width="700" alt="Teaser image">
 
## Installation

```
git clone https://github.com/Rajvib-0/RAD-A.git
cd RAD-A
pip install -r requirements.txt

```

Notes:

* **Intel Arc / Core Ultra GPUs (`xpu`):** Install the PyTorch XPU wheel first, then run `pip install -r requirements.txt`.

* If `facenet-pytorch` conflicts with your PyTorch version, install it with `pip install --no-deps facenet-pytorch==2.6.0`.

* Device selection defaults to `cuda → xpu → mps → cpu` (`--device auto`). Override with `--device cuda`, `xpu`, `mps`, or `cpu`.

* Paper benchmarks ran on Google Colab Tesla T4 (`float16`), averaging \~13.3–13.6 s per image.

## Data

Datasets download automatically on first run and split into disjoint `data/<dataset>/dev/` (100-face donor gallery) and `data/<dataset>/test/`.

| Option | Source | 
| ----- | ----- | 
| `--dataset celebahq` | HuggingFace `edgarcancinoe/celebahq_512_id_clusters` | 
| `--dataset ffhq` | `kagglehub` (`arnaud58/flickrfaceshq-dataset-ffhq` or `vincenttu/mini-ffhq-512`), HuggingFace fallback | 
| `--dataset custom --local_dir path/to/faces` | Your own folder of face images | 

## Quick start

```
# Anonymize the first 10 CelebA-HQ test faces
python main.py --dataset celebahq --start_idx 0 --end_idx 10 --device auto

```

Outputs and per-image metrics are written to `results/`. All scripts support `--resume` to skip already-processed images.

## Reproducing the paper

| Experiment | Script | Split | 
| ----- | ----- | ----- | 
| Exp 1: 8-region sensitivity & utility | `experiments/exp03_region_analysis.py` | 1,000 CelebA-HQ | 
| Exp 2: 4-row component ablation | `experiments/exp01_ablation.py` | 500 CelebA-HQ | 
| Exp 3: Cross-dataset main evaluation | `main.py` | 1,000 CelebA-HQ + 1,000 FFHQ | 
| Exp 4: Privacy–utility Pareto sweep | `experiments/exp02_sweeps.py` | 100 CelebA-HQ | 
| Exp 5: Identity reversal attack | `experiments/exp04_reversal_attack.py` | 500 CelebA-HQ | 

```
# Exp 1
python experiments/exp03_region_analysis.py --dataset celebahq --max_images 1000

# Exp 2
python experiments/exp01_ablation.py --dataset celebahq --max_images 500

# Exp 3
python main.py --dataset celebahq --start_idx 0 --end_idx 1000
python main.py --dataset ffhq --start_idx 0 --end_idx 1000

# Exp 4
python experiments/exp02_sweeps.py --dataset celebahq --max_images 100

# Exp 5
python experiments/exp04_reversal_attack.py --dataset celebahq --max_images 500

# Generate paper figures and LaTeX tables (300 DPI)
python experiments/make_paper_figures.py

```

### Splitting a run across multiple machines

Run disjoint index ranges on different machines, then merge into exact dataset-level metrics:

```
# Machine A
python main.py --dataset celebahq --start_idx 0 --end_idx 500 --out_tag shard0
# Machine B
python main.py --dataset celebahq --start_idx 500 --end_idx 1000 --out_tag shard1

# Merge shards (recomputes exact Re-ID, TAR@FAR, and FID)
python experiments/merge_shards.py --dataset celebahq \
    --shard_dirs results/main_celebahq_shard0 results/main_celebahq_shard1

```

## Default settings

All hyperparameters are centralized in `config.py`:

| Setting | Value | 
| ----- | ----- | 
| Base model | Stable Diffusion v1.5 + IP-Adapter FaceID (frozen) | 
| Inversion | Edit-Friendly DDPM (`T = 25`, `skip = 17` → 8 denoising steps, `eta = 1.0`) | 
| Region edit strength | `[0.12, 1.00]`, face budget mean `0.85` | 
| Steering weights | `orth_weight = 0.85`, `repel_weight = 0.35` (`θ ≈ 112.4°`, `cos = -0.3807`) | 
| Donor matching | Same gender, within `±12` years of age, \` | 
| Guidance | `guidance_scale = 7.5`, decay floor `0.45`, decay power `1.2` | 
| Random seed | `42` | 

## Metrics

* **Identity (white-box):** ArcFace `buffalo_l` cosine, Rank-1 / Rank-5 Re-ID, TAR@FAR 1% and 0.1%, ROC-AUC.

* **Identity (black-box):** FaceNet (`vggface2`), plus optional secondary recognizers (AdaFace IR-50 or InsightFace `buffalo_s`).

* **Utility & quality:** Gender preservation, age MAE, head pose MAE, L2CS-Net gaze error, 106-point landmark expression distance, face detection rate, bounding-box IoU, SSIM, PSNR, LPIPS, and FID.

## Repository layout

```
RAD-A/
├── main.py            # full evaluation on CelebA-HQ, FFHQ, or custom folder
├── config.py          # all hyperparameters and defaults
├── rad_a/             # core modules: parsing, sensitivity/utility, spatial field, steering, diffusion
├── experiments/       # ablation, sweeps, region analysis, reversal attack, shard merge, paper figures
├── requirements.txt
└── README.md

```

## Limitations & ethics

* Heavy facial occlusions (hands, microphones) and extreme side profiles can produce sparse face masks; roughly 1.95% of FFHQ test images retained high residual cosine similarity (`> 0.70`).

* RAD-A is intended for privacy protection in clinical, behavioral, and public image datasets. No anonymization method guarantees permanent immunity against future recognition models, and it should not be used to evade lawful accountability.

## Citation & acknowledgements

Course project at DA-IICT, Gandhinagar, supervised by Dr. Shruti Bhilare.

```
@misc{bujad2026rada,
  title  = {RAD-A: Region-Adaptive Diffusion Anonymization},
  author = {Rajvi Bujad},
  year   = {2026},
  note   = {Course project, DA-IICT. Code: https://github.com/Rajvib-0/RAD-A}
}

```

Built on NullFace (Kung et al., IEEE FG 2026), Edit-Friendly DDPM Inversion (Huberman-Spiegelglas et al., CVPR 2024), IP-Adapter FaceID, Stable Diffusion v1.5, InsightFace, and `jonathandinu/face-parsing`.
