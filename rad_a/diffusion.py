"""Standalone Diffusers Engine: Edit-Friendly DDPM Inversion + Spatially-Modulated Denoising."""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline

from config import RADAConfig


def _posterior_terms(alphas_cumprod: torch.Tensor, t: int, t_prev: int, eta: float):
    alpha_t = alphas_cumprod[t]
    alpha_prev = alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=alphas_cumprod.device)
    sigma_t = eta * torch.sqrt(((1.0 - alpha_prev) / (1.0 - alpha_t)) * (1.0 - alpha_t / alpha_prev))
    return alpha_t, alpha_prev, sigma_t


class RADADiffusionEngine:
    """Standalone SD 1.5 + IP-Adapter FaceID engine supporting CUDA, Intel XPU, MPS, and CPU."""

    def __init__(self, cfg: RADAConfig, device: str, dtype: torch.dtype):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype

        self.pipe = StableDiffusionPipeline.from_pretrained(
            cfg.sd_model_id,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.load_ip_adapter(
            cfg.ip_adapter_repo,
            subfolder="",
            weight_name=cfg.ip_adapter_weight,
            image_encoder_folder=None,
        )
        self.pipe.set_ip_adapter_scale(cfg.ip_adapter_scale)

        if device == "xpu":
            # Keep ONLY UNet on Intel Arc iGPU; keep VAE & Text Encoder on CPU to stay under ~1.8 GB VRAM
            self.pipe.unet.to(device, dtype=dtype)
            self.pipe.vae.to("cpu", dtype=torch.float32)
            self.pipe.text_encoder.to("cpu", dtype=torch.float32)
        else:
            self.pipe.to(device)

        self.pipe.vae.enable_slicing()
        self.pipe.unet.eval()
        self.pipe.vae.eval()
        self.pipe.text_encoder.eval()

        self.null_text = self.get_text_embed("")

    @torch.no_grad()
    def get_text_embed(self, prompt: str = "") -> torch.Tensor:
        te_dev = self.pipe.text_encoder.device
        tokens = self.pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(te_dev)
        return self.pipe.text_encoder(tokens)[0].to(self.device, dtype=self.dtype)

    @torch.no_grad()
    def encode_vae(self, img: Image.Image) -> torch.Tensor:
        vae_dev, vae_dtype = self.pipe.vae.device, self.pipe.vae.dtype
        arr = np.array(img).astype(np.float32) / 127.5 - 1.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(vae_dev, dtype=vae_dtype)
        lat = self.pipe.vae.encode(x).latent_dist.mean * self.pipe.vae.config.scaling_factor
        return lat.to(self.device, dtype=self.dtype)

    @torch.no_grad()
    def decode_vae(self, latents: torch.Tensor) -> Image.Image:
        vae_dev, vae_dtype = self.pipe.vae.device, self.pipe.vae.dtype
        x = self.pipe.vae.decode((latents / self.pipe.vae.config.scaling_factor).to(vae_dev, dtype=vae_dtype)).sample
        x = (x / 2.0 + 0.5).clamp(0.0, 1.0)
        arr = (x[0].permute(1, 2, 0).float().cpu().numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(arr)

    @torch.no_grad()
    def edit_friendly_ddpm_invert(
        self,
        img: Image.Image,
        num_steps: Optional[int] = None,
        eta: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Tuple[List[int], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        n_steps = num_steps or self.cfg.num_diffusion_steps
        eta_val = self.cfg.eta if eta is None else eta
        run_seed = self.cfg.seed if seed is None else seed

        x0 = self.encode_vae(img)
        self.pipe.scheduler.set_timesteps(n_steps, device=self.device)
        timesteps = self.pipe.scheduler.timesteps.tolist()
        alphas_cumprod = self.pipe.scheduler.alphas_cumprod.to(self.device, dtype=torch.float32)

        gen = torch.Generator(device="cpu").manual_seed(run_seed)
        zero_id = torch.zeros((1, 1, 512), device=self.device, dtype=self.dtype)

        xts: Dict[int, torch.Tensor] = {}
        x0_f32 = x0.float()
        for t in timesteps:
            a_t = alphas_cumprod[t]
            eps = torch.randn(x0.shape, generator=gen, dtype=torch.float32).to(self.device)
            xts[t] = (torch.sqrt(a_t) * x0_f32 + torch.sqrt(1.0 - a_t) * eps).to(self.dtype)

        zs: Dict[int, torch.Tensor] = {}
        for i, t in enumerate(timesteps):
            t_prev = timesteps[i + 1] if (i + 1) < len(timesteps) else -1
            x_t = xts[t]
            x_prev = xts[t_prev] if t_prev >= 0 else x0

            eps_uncond = self.pipe.unet(
                x_t,
                t,
                encoder_hidden_states=self.null_text,
                added_cond_kwargs={"image_embeds": [zero_id]},
            ).sample.float()

            a_t, a_prev, sigma_t = _posterior_terms(alphas_cumprod, t, t_prev, eta_val)
            pred_x0 = (x_t.float() - torch.sqrt(1.0 - a_t) * eps_uncond) / torch.sqrt(a_t)
            mu_t = (
                torch.sqrt(a_prev) * pred_x0
                + torch.sqrt(torch.clamp(1.0 - a_prev - sigma_t ** 2, min=0.0)) * eps_uncond
            )
            zs[t] = (
                ((x_prev.float() - mu_t) / sigma_t).to(self.dtype)
                if sigma_t > 1e-6
                else torch.zeros_like(x_t)
            )

        return timesteps, xts, zs

    @torch.no_grad()
    def denoise_spatially_modulated(
        self,
        timesteps: List[int],
        xts: Dict[int, torch.Tensor],
        zs: Dict[int, torch.Tensor],
        target_id_np: np.ndarray,
        spatial_map_np: np.ndarray,
        skip: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        use_timestep_decay: Optional[bool] = None,
        cond_text: Optional[torch.Tensor] = None,
        delay_steps: int = 0,
        fallback_mask_np: Optional[np.ndarray] = None,
    ) -> Image.Image:
        skip_val = self.cfg.skip if skip is None else skip
        cfg_scale = self.cfg.guidance_scale if guidance_scale is None else guidance_scale
        decay_on = self.cfg.use_timestep_decay if use_timestep_decay is None else use_timestep_decay

        alphas_cumprod = self.pipe.scheduler.alphas_cumprod.to(self.device, dtype=torch.float32)
        start_idx = min(max(0, skip_val), len(timesteps) - 1)
        active_steps = timesteps[start_idx:]

        x_t = xts[active_steps[0]].clone()
        h_lat, w_lat = x_t.shape[-2], x_t.shape[-1]

        zero_id = torch.zeros((1, 1, 512), device=self.device, dtype=self.dtype)
        target_id = (
            (self.cfg.id_emb_scale * torch.from_numpy(target_id_np.astype(np.float32)))
            .view(1, 1, 512)
            .to(self.device, dtype=self.dtype)
        )
        cond_txt = cond_text if cond_text is not None else self.null_text

        M_lat = torch.from_numpy(
            cv2.resize(spatial_map_np.astype(np.float32), (w_lat, h_lat), interpolation=cv2.INTER_LINEAR)
        )[None, None, ...].to(self.device, dtype=torch.float32)

        if fallback_mask_np is not None:
            F_lat = torch.from_numpy(
                cv2.resize(fallback_mask_np.astype(np.float32), (w_lat, h_lat), interpolation=cv2.INTER_LINEAR)
            )[None, None, ...].to(self.device, dtype=torch.float32)
        else:
            F_lat = M_lat

        for idx, t in enumerate(active_steps):
            t_prev = active_steps[idx + 1] if (idx + 1) < len(active_steps) else -1
            a_t, a_prev, sigma_t = _posterior_terms(alphas_cumprod, t, t_prev, self.cfg.eta)

            if self.device == "xpu":
                eps_uncond = self.pipe.unet(
                    x_t, t, encoder_hidden_states=self.null_text, added_cond_kwargs={"image_embeds": [zero_id]}
                ).sample.float()
                eps_cond = self.pipe.unet(
                    x_t, t, encoder_hidden_states=cond_txt, added_cond_kwargs={"image_embeds": [target_id]}
                ).sample.float()
            else:
                img_embeds_both = torch.cat([zero_id, target_id], dim=0)
                text_both = torch.cat([self.null_text, cond_txt], dim=0)
                eps_both = self.pipe.unet(
                    torch.cat([x_t, x_t], dim=0), t,
                    encoder_hidden_states=text_both,
                    added_cond_kwargs={"image_embeds": [img_embeds_both]},
                ).sample.float()
                eps_uncond, eps_cond = eps_both[0:1], eps_both[1:2]

            eps_cfg = cfg_scale * eps_cond + (1.0 - cfg_scale) * eps_uncond
            active_M = F_lat if idx < delay_steps else M_lat
            w_t = 1.0
            if decay_on and len(active_steps) > 1:
                p = idx / (len(active_steps) - 1)
                w_t = self.cfg.decay_floor + (1.0 - self.cfg.decay_floor) * ((1.0 - p) ** self.cfg.decay_power)

            M_t = torch.clamp(active_M * w_t, 0.0, 1.55)
            eps_tilde = eps_uncond + M_t * (eps_cfg - eps_uncond)

            pred_x0 = (x_t.float() - torch.sqrt(1.0 - a_t) * eps_tilde) / torch.sqrt(a_t)
            dir_xt = torch.sqrt(torch.clamp(1.0 - a_prev - sigma_t ** 2, min=0.0)) * eps_tilde
            x_t = (torch.sqrt(a_prev) * pred_x0 + dir_xt + sigma_t * zs[t].float()).to(self.dtype)

        return self.decode_vae(x_t)
