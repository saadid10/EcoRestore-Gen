#!/usr/bin/env python3
"""
EcoRestore Gen — Training Script for UNet-L1 & Pix2Pix cGAN Baselines
=====================================================================
Trains both competing deep-learning families under the EXACT SAME data split,
batch size (32), step budget (4,500 steps = 144,000 samples), and validation
selection protocol as Conditional DDPM Variants A, B, and C.
"""

import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.optim as optim
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import get_dataloaders
from models.baselines import ConditionalGeneratorUNet, PatchGANDiscriminator


def evaluate_val_l1(gen: torch.nn.Module, val_loader, device: torch.device) -> float:
    gen.eval()
    total_l1 = 0.0
    n = 0
    with torch.no_grad():
        for batch in val_loader:
            clear = batch["clear"].to(device)
            cloudy = batch["cloudy"].to(device)
            mask = batch["mask"].to(device)
            pred = gen(cloudy, mask)
            # Weighted in-cloud + out-of-cloud L1 on validation set
            in_l1 = (torch.abs(pred - clear) * mask).sum() / (mask.sum() * 3.0 + 1e-6)
            out_l1 = (torch.abs(pred - clear) * (1.0 - mask)).sum() / ((1.0 - mask).sum() * 3.0 + 1e-6)
            total_l1 += float(in_l1 + 0.5 * out_l1) * clear.shape[0]
            n += clear.shape[0]
    gen.train()
    return total_l1 / max(1, n)


def train_unet_l1(cfg: dict, device: torch.device):
    print("\n=== [1/2] Training Deterministic UNet-L1 Baseline (4,500 steps) ===")
    torch.manual_seed(42)
    train_loader, val_loader, _ = get_dataloaders(cfg)
    gen = ConditionalGeneratorUNet(base_channels=32, channel_mult=[1, 2, 4, 4], num_res_blocks=1).to(device)
    n_params = sum(p.numel() for p in gen.parameters())
    print(f"[UNet-L1] Params = {n_params/1e6:.2f}M | Device = {device}")

    total_steps = int(cfg["training"]["total_steps"])  # 4500
    opt = optim.AdamW(gen.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg["logging"]["log_dir"])

    best_val = float("inf")
    history = {"model": "UNet-L1", "params_millions": round(n_params / 1e6, 3), "train": [], "val": []}

    step = 0
    t0 = time.time()
    while step < total_steps:
        for batch in train_loader:
            if step >= total_steps:
                break
            step += 1
            lr = 2e-6 + 0.5 * (3e-4 - 2e-6) * (1.0 + math.cos(math.pi * step / total_steps))
            for pg in opt.param_groups:
                pg["lr"] = lr

            clear = batch["clear"].to(device, non_blocking=True)
            cloudy = batch["cloudy"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = gen(cloudy, mask)
                l1_in = (torch.abs(pred - clear) * mask).mean() / (mask.mean() + 0.05)
                l1_out = (torch.abs(pred - clear) * (1.0 - mask)).mean() / ((1.0 - mask).mean() + 0.05)
                loss = l1_in + 0.5 * l1_out

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            if step % 500 == 0 or step == total_steps:
                val_l1 = evaluate_val_l1(gen, val_loader, device)
                elapsed = time.time() - t0
                print(f"[UNet-L1] Step {step:4d}/{total_steps} | train_loss={loss.item():.4f} | val_l1={val_l1:.4f} | {elapsed:.1f}s")
                history["train"].append({"step": step, "loss": round(float(loss.item()), 5)})
                history["val"].append({"step": step, "val_l1": round(val_l1, 5)})
                if val_l1 < best_val:
                    best_val = val_l1
                    torch.save({"step": step, "model_state": gen.state_dict(), "best_val": best_val}, ckpt_dir / "unet_l1_best.pth")

    history["total_minutes"] = round((time.time() - t0) / 60.0, 2)
    with open(log_dir / "train_history_unet_l1.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[UNet-L1] Finished in {history['total_minutes']} min | best_val={best_val:.4f}")


def train_pix2pix_gan(cfg: dict, device: torch.device):
    print("\n=== [2/2] Training Pix2Pix Conditional GAN (U-Net + Spectral PatchGAN, 4,500 steps) ===")
    torch.manual_seed(42)
    train_loader, val_loader, _ = get_dataloaders(cfg)
    gen = ConditionalGeneratorUNet(base_channels=32, channel_mult=[1, 2, 4, 4], num_res_blocks=1).to(device)
    disc = PatchGANDiscriminator(in_channels=7, base_channels=64).to(device)
    g_params = sum(p.numel() for p in gen.parameters())
    d_params = sum(p.numel() for p in disc.parameters())
    print(f"[Pix2Pix] Gen={g_params/1e6:.2f}M | PatchGAN Disc={d_params/1e6:.2f}M | Device={device}")

    total_steps = int(cfg["training"]["total_steps"])  # 4500
    opt_g = optim.Adam(gen.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))
    scaler_g = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    scaler_d = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    log_dir = Path(cfg["logging"]["log_dir"])

    best_val = float("inf")
    history = {
        "model": "Pix2Pix-cGAN",
        "gen_params_millions": round(g_params / 1e6, 3),
        "disc_params_millions": round(d_params / 1e6, 3),
        "train": [],
        "val": [],
    }

    step = 0
    t0 = time.time()
    lambda_l1 = 40.0
    while step < total_steps:
        for batch in train_loader:
            if step >= total_steps:
                break
            step += 1
            clear = batch["clear"].to(device, non_blocking=True)
            cloudy = batch["cloudy"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            # 1. Update PatchGAN Discriminator (LSGAN objective for stable PatchGAN gradients)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                with torch.no_grad():
                    fake = gen(cloudy, mask)
                pred_real = disc(cloudy, mask, clear)
                pred_fake = disc(cloudy, mask, fake.detach())
                loss_d = 0.5 * (F.mse_loss(pred_real, torch.ones_like(pred_real)) + F.mse_loss(pred_fake, torch.zeros_like(pred_fake)))

            scaler_d.scale(loss_d).backward()
            scaler_d.step(opt_d)
            scaler_d.update()

            # 2. Update Conditional U-Net Generator
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                fake = gen(cloudy, mask)
                pred_fake_for_g = disc(cloudy, mask, fake)
                loss_adv = F.mse_loss(pred_fake_for_g, torch.ones_like(pred_fake_for_g))
                l1_in = (torch.abs(fake - clear) * mask).mean() / (mask.mean() + 0.05)
                l1_out = (torch.abs(fake - clear) * (1.0 - mask)).mean() / ((1.0 - mask).mean() + 0.05)
                loss_g = loss_adv + lambda_l1 * (l1_in + 0.5 * l1_out)

            scaler_g.scale(loss_g).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

            if step % 500 == 0 or step == total_steps:
                val_l1 = evaluate_val_l1(gen, val_loader, device)
                elapsed = time.time() - t0
                print(
                    f"[Pix2Pix] Step {step:4d}/{total_steps} | loss_D={loss_d.item():.4f} | "
                    f"loss_G={loss_g.item():.4f} | val_l1={val_l1:.4f} | {elapsed:.1f}s"
                )
                history["train"].append({
                    "step": step,
                    "loss_d": round(float(loss_d.item()), 5),
                    "loss_g": round(float(loss_g.item()), 5),
                })
                history["val"].append({"step": step, "val_l1": round(val_l1, 5)})
                # Only save best after adversarial warm-up (step >= 1500)
                if step >= 1500 and val_l1 < best_val:
                    best_val = val_l1
                    torch.save(
                        {"step": step, "model_state": gen.state_dict(), "disc_state": disc.state_dict(), "best_val": best_val},
                        ckpt_dir / "pix2pix_cgan_best.pth",
                    )

    history["total_minutes"] = round((time.time() - t0) / 60.0, 2)
    with open(log_dir / "train_history_pix2pix_cgan.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[Pix2Pix] Finished in {history['total_minutes']} min | best_val={best_val:.4f}")


def main():
    repo = Path(__file__).parent.parent
    with open(repo / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["processed_dir"] = str(repo / "data" / "processed_64")
    cfg["training"]["checkpoint_dir"] = str(repo / "checkpoints")
    cfg["logging"]["log_dir"] = str(repo / "logs")
    if sys.platform.startswith("win"):
        cfg["training"]["num_workers"] = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_unet_l1(cfg, device)
    train_pix2pix_gan(cfg, device)


if __name__ == "__main__":
    main()
