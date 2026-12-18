#!/usr/bin/env python3
"""
EcoRestore Gen — Cross-Family Generative Baselines (Trained From Scratch)
=========================================================================
Implements two competing deep-learning families taught in IA Générative Visuelle,
matched in backbone capacity (~4.6M params) and input conditioning [cloudy, mask]:

1. DeterministicUNet (UNet-L1):
   - Direct feed-forward U-Net with Self-Attention at 16x16 & 8x8.
   - Trained with masked L1 reconstruction + outside-mask preservation loss.
   - Illustrates deterministic regression-to-the-mean (blurring under heavy clouds, no uncertainty).

2. Pix2Pix cGAN (Isola et al., CVPR 2017):
   - Conditional U-Net Generator + Spectral-Normalized 70x70 PatchGAN Discriminator.
   - Trained with adversarial hinge/LSGAN loss + lambda_L1 * L1 reconstruction loss.
   - Illustrates adversarial image-to-image translation (fast 1-step inference, crisper textures
     than L1 regression, but adversarial artifacts under >60% occlusion & zero epistemic uncertainty).
"""

from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from models.ddpm import AttentionBlock, Downsample, Upsample, normalization


class SimpleResBlock(nn.Module):
    """Residual block without diffusion timestep embedding for deterministic / GAN U-Net."""

    def __init__(self, in_ch: int, out_ch: Optional[int] = None, dropout: float = 0.05):
        super().__init__()
        out_ch = out_ch or in_ch
        self.block = nn.Sequential(
            normalization(in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            normalization(out_ch),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.block(x)


class ConditionalGeneratorUNet(nn.Module):
    """
    Capacity-matched (~4.5M params) Conditional U-Net Generator for UNet-L1 and Pix2Pix cGAN.
    Input: cloudy_image (3ch in [-1, 1]) + cloud_mask (1ch in [0, 1]) = 4 channels.
    Output: restored image (3ch in [-1, 1]) via tanh.
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        base_channels: int = 32,
        channel_mult: Optional[List[int]] = None,
        num_res_blocks: int = 1,
        attention_resolutions: Optional[List[int]] = None,
        dropout: float = 0.05,
        image_size: int = 64,
    ):
        super().__init__()
        channel_mult = channel_mult or [1, 2, 4, 4]
        attention_resolutions = attention_resolutions or [16, 8]

        self.in_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        ch = base_channels
        skip_chans = [ch]
        curr_res = image_size

        self.downs = nn.ModuleList()
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [SimpleResBlock(ch, base_channels * mult, dropout)]
                ch = base_channels * mult
                if curr_res in attention_resolutions:
                    layers.append(AttentionBlock(ch))
                self.downs.append(nn.Sequential(*layers))
                skip_chans.append(ch)
            if level != len(channel_mult) - 1:
                self.downs.append(Downsample(ch, True))
                skip_chans.append(ch)
                curr_res //= 2

        self.mid = nn.Sequential(
            SimpleResBlock(ch, ch, dropout),
            AttentionBlock(ch),
            SimpleResBlock(ch, ch, dropout),
        )

        self.ups = nn.ModuleList()
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = skip_chans.pop()
                layers = [SimpleResBlock(ch + ich, base_channels * mult, dropout)]
                ch = base_channels * mult
                if curr_res in attention_resolutions:
                    layers.append(AttentionBlock(ch))
                if level > 0 and i == num_res_blocks:
                    layers.append(Upsample(ch, True))
                    curr_res *= 2
                self.ups.append(nn.Sequential(*layers))

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            nn.Conv2d(ch, out_channels, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, cloudy_image: torch.Tensor, cloud_mask: torch.Tensor) -> torch.Tensor:
        h = self.in_conv(torch.cat([cloudy_image, cloud_mask], dim=1))
        hs = [h]
        for layer in self.downs:
            h = layer(h)
            hs.append(h)
        h = self.mid(h)
        for layer in self.ups:
            h = torch.cat([h, hs.pop()], dim=1)
            h = layer(h)
        return self.out(h)


class PatchGANDiscriminator(nn.Module):
    """
    Spectral-Normalized PatchGAN Discriminator for Pix2Pix cGAN on 64x64 tiles.
    Input: [cloudy_image (3), cloud_mask (1), target_or_pred (3)] = 7 channels.
    Output: patch-level realism logits map.
    """

    def __init__(self, in_channels: int = 7, base_channels: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv2d(base_channels * 4, 1, kernel_size=3, stride=1, padding=1)),
        )

    def forward(self, cloudy_image: torch.Tensor, cloud_mask: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        x = torch.cat([cloudy_image, cloud_mask, image], dim=1)
        return self.net(x)
