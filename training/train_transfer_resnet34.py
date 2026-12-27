#!/usr/bin/env python3
"""
EcoRestore Gen — Phase 3: Transfer Learning Fine-Tuning (Pretrained ResNet-34 U-Net)
====================================================================================
Two-stage Transfer Learning schedule on RTX 4050:
  - Stage A (Steps 1..500):   Encoder frozen (warm up decoder & attention cleanly)
  - Stage B (Steps 501..3500): Full differential fine-tuning (encoder lr=6e-5, decoder lr=2.5e-4)

Loss: L1_in + 1.5 * L_pres + 0.35 * LPIPS (AlexNet) + 0.50 * Sobel Edge Loss.
Zero data leakage: best checkpoint selected strictly on val set; EuroSAT untouched.
"""

import json
import math
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data.dataset import get_dataloaders
from models.pretrained_unet import PretrainedResNet34UNet
from training.finetune_perceptual import sobel_edges


def compute_loss(pred, clear, mask, lpips_fn):
    l1_in = (torch.abs(pred - clear) * mask).mean() / (mask.mean() + 0.05)
    l1_out = (torch.abs(pred - clear) * (1.0 - mask)).mean() / ((1.0 - mask).mean() + 0.05)
    edge = F.l1_loss(sobel_edges(pred), sobel_edges(clear))
    lp = lpips_fn(pred.float(), clear.float()).mean()
    total = l1_in + 1.5 * l1_out + 0.35 * lp + 0.50 * edge
    return total, float(lp.item()), float(l1_in.item())


@torch.no_grad()
def evaluate_val(model, val_loader, lpips_fn, device, amp_enabled):
    model.eval()
    tots, lps = [], []
    for batch in val_loader:
        clear = batch["clear"].to(device)
        cloudy = batch["cloudy"].to(device)
        mask = batch["mask"].to(device)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            pred = model(cloudy, mask)
            tot, lp, _ = compute_loss(pred, clear, mask, lpips_fn)
        tots.append(float(tot.item()))
        lps.append(lp)
    model.train()
    return float(np.mean(tots)), float(np.mean(lps))


def main():
    cfg = yaml.safe_load((REPO / "configs" / "config.yaml").read_text(encoding="utf-8"))
    cfg["data"]["processed_dir"] = str(REPO / "data" / "processed_64")
    if sys.platform.startswith("win"):
        cfg["training"]["num_workers"] = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = (device.type == "cuda")

    torch.manual_seed(42)
    train_loader, val_loader, _ = get_dataloaders(cfg)
    model = PretrainedResNet34UNet(pretrained=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Transfer Learning ResNet34-UNet] Params = {n_params/1e6:.2f}M | Device = {device}")

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    enc_params = list(model.enc1.parameters()) + list(model.enc2.parameters()) + list(model.enc3.parameters()) + list(model.enc4.parameters())
    enc_ids = {id(p) for p in enc_params}
    dec_params = [p for p in model.parameters() if id(p) not in enc_ids]

    # Freeze pretrained encoder for initial 400 warmup steps
    for p in enc_params:
        p.requires_grad_(False)

    opt = optim.AdamW([
        {"params": dec_params, "lr": 3.0e-4},
        {"params": enc_params, "lr": 6.0e-5},
    ], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    total_steps = 3000
    unfreeze_step = 400
    best_val = float("inf")
    ckpt_out = REPO / "checkpoints" / "resnet34_tl_best.pth"
    history = {"model": "PretrainedResNet34UNet", "params_millions": round(n_params / 1e6, 2), "val": []}

    step = 0
    t0 = time.time()
    while step < total_steps:
        for batch in train_loader:
            if step >= total_steps:
                break
            step += 1
            if step == unfreeze_step:
                for p in enc_params:
                    p.requires_grad_(True)
                print(f"[Transfer Learning] Step {step}: Unfroze pretrained ResNet-34 encoder (differential LR 6e-5)!")

            prog = step / total_steps
            cos_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = 3.0e-4 * cos_mult
            opt.param_groups[1]["lr"] = 6.0e-5 * cos_mult

            clear = batch["clear"].to(device, non_blocking=True)
            cloudy = batch["cloudy"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                pred = model(cloudy, mask)
                loss, lp_v, l1_v = compute_loss(pred, clear, mask, lpips_fn)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            if step % 500 == 0 or step == total_steps:
                val_tot, val_lp = evaluate_val(model, val_loader, lpips_fn, device, amp_enabled)
                elapsed = time.time() - t0
                print(f"[ResNet34-TL] Step {step:4d}/{total_steps} | train={loss.item():.4f} | val_total={val_tot:.4f} | val_lpips={val_lp:.4f} | {elapsed:.1f}s")
                history["val"].append({"step": step, "val_total": round(val_tot, 5), "val_lpips": round(val_lp, 5)})
                if val_tot < best_val:
                    best_val = val_tot
                    torch.save({"step": step, "model_state": model.state_dict(), "best_val": best_val}, ckpt_out)

    history["total_minutes"] = round((time.time() - t0) / 60.0, 2)
    with open(REPO / "logs" / "train_history_resnet34_tl.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[ResNet34-TL] Done in {history['total_minutes']} min | best_val={best_val:.4f}")


if __name__ == "__main__":
    main()
