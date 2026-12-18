#!/usr/bin/env python3
"""
EcoRestore Gen — Conditional DDPM Architecture (Trained From Scratch)
=====================================================================
Implements conditional U-Net + Gaussian Diffusion (DDPM / DDIM) for Fiche 08:
- Variant A: Conditional DDPM on RGB tiles (inputs: x_t, cloudy_image)
- Variant B: + Explicit spatial conditioning by cloud mask M (inputs: x_t, mask, cloudy_image)
- Variant C: + SNR-weighted L1 preservation loss outside cloud mask (1 - M)

All image tensors in diffusion space are strictly normalized in [-1, 1];
binary cloud masks are in [0, 1]. Zero pretrained weights in the generator.
"""

import dataclasses
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    image_size: int = 64
    in_channels: int = 3
    out_channels: int = 3
    base_channels: int = 64
    channel_mult: List[int] = None
    num_res_blocks: int = 2
    attention_resolutions: List[int] = None  # Spatial resolutions in pixels, e.g. [16, 8]
    dropout: float = 0.05
    use_scale_shift_norm: bool = True
    resblock_updown: bool = True
    condition_on_mask: bool = True
    mask_channels: int = 1
    condition_on_image: bool = True
    learn_sigma: bool = False

    def __post_init__(self):
        if self.channel_mult is None:
            self.channel_mult = [1, 2, 4, 4]
        if self.attention_resolutions is None:
            self.attention_resolutions = [16, 8]


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Create sinusoidal timestep embeddings."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def normalization(channels: int) -> nn.GroupNorm:
    for g in (32, 16, 8, 4, 1):
        if channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)


def zero_module(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.detach().zero_()
    return module


class Upsample(nn.Module):
    def __init__(self, channels: int, use_conv: bool):
        super().__init__()
        self.use_conv = use_conv
        if use_conv:
            self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, channels: int, use_conv: bool):
        super().__init__()
        self.use_conv = use_conv
        if use_conv:
            self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        else:
            self.pool = nn.AvgPool2d(2, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) if self.use_conv else self.pool(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads if channels % num_heads == 0 else 1
        self.norm = normalization(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = zero_module(nn.Conv2d(channels, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, heads, head_dim, HW)
        q = q.permute(0, 1, 3, 2)  # (B, heads, HW, head_dim)
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)
        out = F.scaled_dot_product_attention(q, k, v)  # Flash/SDPA accelerated
        out = out.permute(0, 1, 3, 2).reshape(b, c, h, w)
        return x + self.proj(out)


class ResBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        emb_channels: int,
        dropout: float,
        out_channels: Optional[int] = None,
        use_scale_shift_norm: bool = True,
        up: bool = False,
        down: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            nn.Conv2d(channels, self.out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * self.out_channels if use_scale_shift_norm else self.out_channels),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1)),
        )
        self.skip_connection = (
            nn.Identity() if self.out_channels == channels else nn.Conv2d(channels, self.out_channels, 1)
        )

        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False)
            self.x_upd = Upsample(channels, False)
        elif down:
            self.h_upd = Downsample(channels, False)
            self.x_upd = Downsample(channels, False)
        else:
            self.h_upd = self.x_upd = nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if self.updown:
            h = self.in_layers[:-1](x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = self.in_layers[-1](h)
        else:
            h = self.in_layers(x)

        emb_out = self.emb_layers(emb).type(h.dtype)[:, :, None, None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = emb_out.chunk(2, dim=1)
            h = out_norm(h) * (1.0 + scale) + shift
            h = out_rest(h)
        else:
            h = self.out_layers(h + emb_out)

        return self.skip_connection(x) + h


class UNetModel(nn.Module):
    """Conditional U-Net backbone for EcoRestore Gen (Variants A, B, C)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        in_ch = config.in_channels
        if config.condition_on_mask:
            in_ch += config.mask_channels
        if config.condition_on_image:
            in_ch += config.in_channels

        self.out_channels = config.out_channels * 2 if config.learn_sigma else config.out_channels
        time_embed_dim = config.base_channels * 4

        self.time_embed = nn.Sequential(
            nn.Linear(config.base_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        self.input_blocks = nn.ModuleList([
            nn.Conv2d(in_ch, config.base_channels, 3, padding=1)
        ])

        ch = config.base_channels
        input_block_chans = [ch]
        curr_res = config.image_size

        for level, mult in enumerate(config.channel_mult):
            for _ in range(config.num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        config.dropout,
                        out_channels=config.base_channels * mult,
                        use_scale_shift_norm=config.use_scale_shift_norm,
                    )
                ]
                ch = config.base_channels * mult
                if curr_res in config.attention_resolutions:
                    layers.append(AttentionBlock(ch))
                self.input_blocks.append(nn.ModuleList(layers))
                input_block_chans.append(ch)

            if level != len(config.channel_mult) - 1:
                self.input_blocks.append(nn.ModuleList([Downsample(ch, config.resblock_updown)]))
                input_block_chans.append(ch)
                curr_res //= 2

        self.middle_block = nn.ModuleList([
            ResBlock(ch, time_embed_dim, config.dropout, use_scale_shift_norm=config.use_scale_shift_norm),
            AttentionBlock(ch),
            ResBlock(ch, time_embed_dim, config.dropout, use_scale_shift_norm=config.use_scale_shift_norm),
        ])

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(config.channel_mult))[::-1]:
            for i in range(config.num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        time_embed_dim,
                        config.dropout,
                        out_channels=config.base_channels * mult,
                        use_scale_shift_norm=config.use_scale_shift_norm,
                    )
                ]
                ch = config.base_channels * mult
                if curr_res in config.attention_resolutions:
                    layers.append(AttentionBlock(ch))
                if level > 0 and i == config.num_res_blocks:
                    layers.append(Upsample(ch, config.resblock_updown))
                    curr_res *= 2
                self.output_blocks.append(nn.ModuleList(layers))

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(nn.Conv2d(ch, self.out_channels, 3, padding=1)),
        )

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        cloud_mask: Optional[torch.Tensor] = None,
        cloudy_image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cond_inputs = [x]
        if self.config.condition_on_mask:
            if cloud_mask is None:
                raise ValueError("cloud_mask required when condition_on_mask=True")
            cond_inputs.append(cloud_mask)
        if self.config.condition_on_image:
            if cloudy_image is None:
                raise ValueError("cloudy_image required when condition_on_image=True")
            cond_inputs.append(cloudy_image)

        h = torch.cat(cond_inputs, dim=1)
        emb = self.time_embed(timestep_embedding(timesteps, self.config.base_channels))

        hs = []
        for module in self.input_blocks:
            if isinstance(module, nn.Conv2d):
                h = module(h)
            else:
                for layer in module:
                    h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)
            hs.append(h)

        for layer in self.middle_block:
            h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)

        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            for layer in module:
                h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)

        return self.out(h)


def get_named_beta_schedule(schedule_name: str, num_diffusion_timesteps: int) -> np.ndarray:
    if schedule_name == "linear":
        scale = 1000 / num_diffusion_timesteps
        return np.linspace(scale * 0.0001, scale * 0.02, num_diffusion_timesteps, dtype=np.float64)
    elif schedule_name == "cosine":
        alpha_bar = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = []
        for i in range(num_diffusion_timesteps):
            t1 = i / num_diffusion_timesteps
            t2 = (i + 1) / num_diffusion_timesteps
            betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), 0.999))
        return np.array(betas, dtype=np.float64)
    raise ValueError(f"Unknown beta schedule: {schedule_name}")


class GaussianDiffusion:
    """Gaussian Diffusion (DDPM training + accelerated DDIM sampling)."""

    def __init__(
        self,
        model: UNetModel,
        num_timesteps: int = 1000,
        beta_schedule: str = "cosine",
        loss_type: str = "mse",
        device: str = "cpu",
    ):
        self.model = model
        self.num_timesteps = num_timesteps
        self.loss_type = loss_type
        self.device = device

        betas = torch.from_numpy(get_named_beta_schedule(beta_schedule, num_timesteps)).float().to(device)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1.0)

        posterior_variance = betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_variance = posterior_variance
        self.posterior_log_variance_clipped = torch.log(posterior_variance.clamp(min=1e-20))
        self.posterior_mean_coef1 = betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1) * x_start
            + self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1) * noise
        )

    def predict_x0_and_eps(self, x_t: torch.Tensor, t: torch.Tensor, model_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Recover (pred_x0, pred_eps) using numerically stable v-parameterization (Salimans & Ho, ICLR 2022)."""
        sqrt_ab = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_omab = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        pred_x0 = sqrt_ab * x_t - sqrt_omab * model_out
        pred_eps = sqrt_ab * model_out + sqrt_omab * x_t
        return pred_x0, pred_eps

    def ddim_sample_loop(
        self,
        shape: tuple,
        cloud_mask: Optional[torch.Tensor] = None,
        cloudy_image: Optional[torch.Tensor] = None,
        ddim_steps: int = 50,
        eta: float = 0.0,
        progress: bool = False,
    ) -> torch.Tensor:
        """Accelerated DDIM reverse sampling in [-1, 1] under v-parameterization."""
        device = self.device
        img = torch.randn(shape, device=device)

        ddim_timesteps = np.linspace(0, self.num_timesteps - 1, ddim_steps, dtype=int)[::-1].tolist()
        ddim_timesteps_prev = ddim_timesteps[1:] + [-1]

        iterator = zip(ddim_timesteps, ddim_timesteps_prev)
        if progress:
            from tqdm import tqdm
            iterator = tqdm(list(iterator), desc="DDIM Sampling")

        for t, t_prev in iterator:
            t_tensor = torch.full((shape[0],), t, device=device, dtype=torch.long)
            v_pred = self.model(img, t_tensor, cloud_mask, cloudy_image)
            if self.model.config.learn_sigma:
                v_pred = v_pred[:, :self.model.config.out_channels]

            alpha_t = self.alphas_cumprod[t]
            alpha_prev = self.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)

            pred_x0, pred_eps = self.predict_x0_and_eps(img, t_tensor, v_pred)
            pred_x0 = pred_x0.clamp(-1.0, 1.0)
            # Re-derive consistent eps after clamping pred_x0 to [-1, 1]
            pred_eps = (img - torch.sqrt(alpha_t) * pred_x0) / torch.sqrt(torch.clamp(1.0 - alpha_t, min=1e-8))

            if t_prev >= 0:
                sigma = eta * torch.sqrt(
                    torch.clamp((1.0 - alpha_prev) / (1.0 - alpha_t) * (1.0 - alpha_t / alpha_prev), min=0.0)
                )
                dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma ** 2, min=0.0)) * pred_eps
                noise = torch.randn_like(img) if (eta > 0 and t > 0) else torch.zeros_like(img)
                img = torch.sqrt(alpha_prev) * pred_x0 + dir_xt + sigma * noise
            else:
                img = pred_x0

        return img.clamp(-1.0, 1.0)

    def repaint_sample_loop(
        self,
        shape: tuple,
        cloud_mask: torch.Tensor,
        cloudy_image: torch.Tensor,
        ddim_steps: int = 40,
        eta: float = 0.5,
        jump_n_sample: int = 2,
    ) -> torch.Tensor:
        """
        Halo-Aware RePaint Conditional DDIM Sampling (adapted from Lugmayr et al., CVPR 2022
        for optical satellite cloud halos).
        Standard RePaint fails on real satellite clouds because translucent cirrus fringes
        outside the binary mask M contaminate x_t with white haze. Halo-Aware RePaint:
          1. Dilates the cloud zone by a 4-px cirrus buffer and filters bright residual haze,
             defining a soft feathered haze-free clear core `core_known`.
          2. Injects consistent forward-noised `core_known` observations with U-turn resampling
             harmonization jumps in the final 40% of the reverse trajectory.
          3. Preserves verified clear-core pixels while letting DDPM Variant C dehaze cirrus fringes
             and reconstruct opaque cloud interiors seamlessly.
        """
        device = self.device
        img = torch.randn(shape, device=device)
        noise_fixed = torch.randn(shape, device=device)

        # 4-px halo dilation + bright-haze filter (cloudy_image in [-1, 1]; 0.04 == 0.52 in [0, 1])
        m_dil = F.max_pool2d((cloud_mask > 0.5).float(), kernel_size=9, stride=1, padding=4)
        haze_free = (cloudy_image.amax(dim=1, keepdim=True) < 0.04).float()
        core_known = F.avg_pool2d((1.0 - m_dil) * haze_free, kernel_size=3, stride=1, padding=1)

        ddim_timesteps = np.linspace(0, self.num_timesteps - 1, ddim_steps, dtype=int)[::-1].tolist()
        ddim_timesteps_prev = ddim_timesteps[1:] + [-1]

        for step_idx, (t, t_prev) in enumerate(zip(ddim_timesteps, ddim_timesteps_prev)):
            n_jumps = jump_n_sample if (step_idx >= int(ddim_steps * 0.6) and t_prev >= 0) else 1

            for j in range(n_jumps):
                t_tensor = torch.full((shape[0],), t, device=device, dtype=torch.long)
                v_pred = self.model(img, t_tensor, cloud_mask, cloudy_image)
                if self.model.config.learn_sigma:
                    v_pred = v_pred[:, :self.model.config.out_channels]

                alpha_t = self.alphas_cumprod[t]
                alpha_prev = self.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)

                pred_x0, _ = self.predict_x0_and_eps(img, t_tensor, v_pred)
                pred_x0 = pred_x0.clamp(-1.0, 1.0)
                pred_eps = (img - torch.sqrt(alpha_t) * pred_x0) / torch.sqrt(torch.clamp(1.0 - alpha_t, min=1e-8))

                if t_prev >= 0:
                    sigma = eta * torch.sqrt(
                        torch.clamp((1.0 - alpha_prev) / (1.0 - alpha_t) * (1.0 - alpha_t / alpha_prev), min=0.0)
                    )
                    dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma ** 2, min=0.0)) * pred_eps
                    noise = torch.randn_like(img) if (eta > 0 and t > 0) else torch.zeros_like(img)
                    x_prev_unknown = torch.sqrt(alpha_prev) * pred_x0 + dir_xt + sigma * noise

                    t_prev_tensor = torch.full((shape[0],), t_prev, device=device, dtype=torch.long)
                    x_prev_known = self.q_sample(cloudy_image, t_prev_tensor, noise=noise_fixed)

                    img = core_known * x_prev_known + (1.0 - core_known) * x_prev_unknown

                    if j < n_jumps - 1:
                        alpha_step = torch.clamp(alpha_t / alpha_prev, min=1e-6, max=1.0)
                        img = torch.sqrt(alpha_step) * img + torch.sqrt(1.0 - alpha_step) * torch.randn_like(img)
                else:
                    img = core_known * cloudy_image + (1.0 - core_known) * pred_x0

        return img.clamp(-1.0, 1.0)

    def training_losses(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        cloud_mask: Optional[torch.Tensor] = None,
        cloudy_image: Optional[torch.Tensor] = None,
        preservation_weight: float = 0.0,
        use_preservation_loss: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute DDPM v-prediction loss + (for Variant C) L1 preservation loss
        outside cloud regions (1 - M).
        """
        noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise)
        sqrt_ab = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_omab = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        v_target = sqrt_ab * noise - sqrt_omab * x_start

        model_output = self.model(x_t, t, cloud_mask, cloudy_image)
        if self.model.config.learn_sigma:
            model_output = model_output[:, :self.model.config.out_channels]

        if self.loss_type == "mse":
            diff_loss = F.mse_loss(model_output, v_target, reduction="none").mean(dim=[1, 2, 3])
        elif self.loss_type == "l1":
            diff_loss = F.l1_loss(model_output, v_target, reduction="none").mean(dim=[1, 2, 3])
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        losses = {"diffusion": diff_loss}

        if use_preservation_loss and preservation_weight > 0.0 and cloud_mask is not None:
            pred_x0, _ = self.predict_x0_and_eps(x_t, t, model_output)
            pred_x0 = pred_x0.clamp(-1.0, 1.0)
            non_cloud = 1.0 - cloud_mask  # (B, 1, H, W)
            l1_out = (torch.abs(pred_x0 - x_start) * non_cloud).mean(dim=[1, 2, 3])
            norm_factor = non_cloud.mean(dim=[1, 2, 3]).clamp(min=0.05)
            pres_loss = l1_out / norm_factor
            losses["preservation"] = preservation_weight * pres_loss
            losses["total"] = diff_loss + losses["preservation"]
        else:
            losses["total"] = diff_loss

        return losses


def create_model(config_dict: dict) -> UNetModel:
    valid_fields = {f.name for f in dataclasses.fields(ModelConfig)}
    model_kwargs = {k: v for k, v in config_dict.get("model", {}).items() if k in valid_fields}
    return UNetModel(ModelConfig(**model_kwargs))


def create_diffusion(config_dict: dict, model: UNetModel) -> GaussianDiffusion:
    m_cfg = config_dict.get("model", {})
    req_dev = config_dict.get("hardware", {}).get("device", "cuda")
    device = req_dev if (req_dev == "cuda" and torch.cuda.is_available()) else "cpu"
    return GaussianDiffusion(
        model=model,
        num_timesteps=m_cfg.get("diffusion_steps", 1000),
        beta_schedule=m_cfg.get("noise_schedule", "cosine"),
        loss_type=m_cfg.get("loss_type", "mse"),
        device=device,
    )
