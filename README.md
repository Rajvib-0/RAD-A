# RAD-A: Region-Adaptive Diffusion Anonymization

Standalone, training-free face anonymization repository implementing **RAD-A v1.0** (zero NullFace code dependency):
1. **Adaptive Spatial Field $M(x,y) \in [0, 1]$:** 8-region SegFormer parsing, area-normalized ArcFace occlusion sensitivity ($S_i$), Sobel/expression utility ($U_i$), and closed-form region weights ($\alpha_i \in [0.12, 1.0]$).
2. **On-Manifold Orthogonal Identity Steering:** Disjoint Dev-split same-gender donor selection ($|\cos| < 0.25$), Gram-Schmidt orthogonalization, and tilted repulsion ($\mathbf{e}_{\text{target}} = \mathrm{norm}(0.85\,\mathbf{e}_{\perp} - 0.35\,\mathbf{e}_{\text{orig}})$).
3. **Spatially-Modulated CFG with Timestep Decay:** Edit-Friendly DDPM inversion ($T=50$, $\text{skip}=35$, $\eta=1.0$) with continuous spatial modulation $\tilde{\epsilon}_t = \epsilon_{\text{uncond}} + w_t M(x,y)(\epsilon_{\text{cfg}} - \epsilon_{\text{uncond}})$.

---

## 1. Setup (Windows Intel XPU PowerShell, NVIDIA CUDA, or Colab)

```bash
pip install -r requirements.txt
```

*For Windows Intel Arc / Core Ultra iGPU (`xpu`), install the PyTorch XPU wheel first per Intel/PyTorch docs, then run `pip install -r requirements.txt`.*

Hardware is auto-detected in priority order: `cuda` -> `xpu` -> `mps` -> `cpu` (override anytime with `--device xpu` or `--device cuda`).

---

## 2. Automatic Datasets (Zero Leakage)

Datasets are downloaded automatically on first run and split into strictly disjoint `data/<dataset>/dev/` (100-face donor gallery) and `data/<dataset>/test/`:
* **CelebA-HQ (`--dataset celebahq`):** Streamed from HuggingFace `edgarcancinoe/celebahq_512_id_clusters` (full test: `4,852`).
* **FFHQ (`--dataset ffhq`):** Downloaded via `kagglehub` (`arnaud58/flickrfaceshq-dataset-ffhq` / `vincenttu/mini-ffhq-512`) with HuggingFace fallback (full test: `4,722`).
* **Custom local folder:** Pass `--dataset custom --local_dir path/to/faces`.

---

## 3. Multi-Device Execution Plan (30–36 Hours)

Every script supports `--resume` (skips completed rows in CSV on restart) and writes to its own `results/` subfolder so multiple laptops can `git pull && git push` without merge conflicts.

### Device 1 — Full RAD-A Table I Evaluation (`main.py`)
```bash
# CelebA-HQ full split (4,852) — or shard across 2 laptops with --start_idx / --end_idx
python main.py --dataset celebahq --device auto

# Example 2-laptop sharding:
# Laptop A:
python main.py --dataset celebahq --start_idx 0 --end_idx 2426 --out_tag shard0
# Laptop B:
python main.py --dataset celebahq --start_idx 2426 --out_tag shard1
# Merge shards into unified 1:N Re-ID, 1:1 TAR@FAR, and FID:
python experiments/merge_shards.py --dataset celebahq --shard_dirs results/main_celebahq_shard0 results/main_celebahq_shard1
```

### Device 2 — 7-Variant Component Ablation (Shared DDPM Inversion, n=1,000)
```bash
python experiments/exp01_ablation.py --dataset celebahq --max_images 1000 --device auto
python experiments/exp01_ablation.py --dataset ffhq --max_images 1000 --device auto
```

### Device 3 — Hyperparameter Sweeps, 8-Region Analysis & Reversal Attack (n=1,000)
```bash
python experiments/exp02_sweeps.py --dataset celebahq --max_images 1000 --device auto
python experiments/exp03_region_analysis.py --dataset celebahq --max_images 1000 --device auto
python experiments/exp04_reversal_attack.py --dataset celebahq --max_images 1000 --device auto
```

### Final Step — Auto-Generate All 300-DPI Paper Figures & LaTeX Tables
```bash
git pull
python experiments/make_paper_figures.py
```

---

## 4. Metrics Logged Automatically
* **White-Box (Sanity):** ArcFace (`buffalo_l`) — 1:N Rank-1/Rank-5 Re-ID, 1:1 TAR@FAR=1% & 0.1%, ROC-AUC, Cosine Sim.
* **Black-Box (Primary):** FaceNet (`vggface2`) + Secondary Recognizer (AdaFace TorchScript via `--adaface_ckpt` or InsightFace `buffalo_s`) — 1:N Rank-1/Rank-5 Re-ID, 1:1 TAR@FAR=1% & 0.1%, L2 Distance, ROC-AUC.
* **Utility & Quality:** Gender Preservation (%), Age MAE, Head Pose MAE (deg), 106-pt Landmark Expression Dist, Detection Rate, BBox IoU, SSIM, PSNR, LPIPS, and dataset-level FID.
