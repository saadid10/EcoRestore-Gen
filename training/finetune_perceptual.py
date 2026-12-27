#!/usr/bin/env python3
"""
EcoRestore Gen — Phase 2: Perceptual & Edge-Aware Fine-Tuning (Variant D)
=========================================================================
Starts from the converged Variant C EMA weights (`checkpoints/variant_C_best.pth`)
and performs low-LR fine-tuning with SNR-weighted:
  1. Velocity MSE loss (L_v)
  2. Outside-cloud L1 preservation loss (L_pres on 1 - M)
  3. Perceptual AlexNet LPIPS loss on reconstructed x0 (independent of EuroSAT!)
  4. Sobel Spatial Gradient (Edge) L1 loss to sharpen roads, parcels, and canopy
  5. Direct in-cloud L1 fidelity loss on x0

Zero data leakage: trained strictly on train split, checkpoint selected strictly
on deterministic validation loss; frozen EuroSAT classifier is NEVER used in training.
"""

import copy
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

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import get_dataloaders
from models.ddpm import create_diffusion, create_model
from training.train import EMA


def sobel_edges(x: torch.Tensor) -> torch.Tensor:
    """Compute Sobel horizontal & vertical edge magnitude per channel on (B, 3, H, W)."""
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device, dtype=x.dtype)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=x.device, dtype=x.dtype)
    kx = kx.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    ky = ky.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    gx = F.conv2d(x, kx, padding=1, groups=3)
    gy = F.conv2d(x, ky, padding=1, groups=3)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def compute_finetune_losses(
    diffusion,
    lpips_fn,
    clear: torch.Tensor,
    cloudy: torch.Tensor,
    mask: torch.Tensor,
    t: torch.Tensor,
    w_pres: float = 2.0,
    w_lpips: float = 0.25,
    w_edge: float = 0.45,
    w_in_l1: float = 0.45,
):
    noise = torch.randn_like(clear)
    x_t = diffusion.q_sample(clear, t, noise)
    sqrt_ab = diffusion.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_omab = diffusion.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    v_target = sqrt_ab * noise - sqrt_omab * clear

    v_pred = diffusion.model(x_t, t, cloud_mask=mask, cloudy_image=cloudy)
    diff_loss = F.mse_loss(v_pred, v_target, reduction="none").mean(dim=[1, 2, 3])

    pred_x0, _ = diffusion.predict_x0_and_eps(x_t, t, v_pred)
    pred_x0 = pred_x0.clamp(-1.0, 1.0)

    # 1. Outside-cloud preservation loss
    non_cloud = 1.0 - mask
    l1_out = (torch.abs(pred_x0 - clear) * non_cloud).mean(dim=[1, 2, 3]) / non_cloud.mean(dim=[1, 2, 3]).clamp(min=0.05)

    # SNR weight alpha_bar_t focuses perceptual & edge supervision on structurally formed steps
    snr_w = diffusion.alphas_cumprod[t]  # (B,) in (0, 1)

    # 2. In-cloud L1 fidelity
    l1_in = (torch.abs(pred_x0 - clear) * mask).mean(dim=[1, 2, 3]) / mask.mean(dim=[1, 2, 3]).clamp(min=0.05)

    # 3. Sobel edge sharpness loss
    edge_loss = F.l1_loss(sobel_edges(pred_x0), sobel_edges(clear), reduction="none").mean(dim=[1, 2, 3])

    # 4. Perceptual AlexNet LPIPS loss (computed in float32 for stability)
    lp_val = lpips_fn(pred_x0.float(), clear.float()).view(-1)

    total = (
        diff_loss
        + w_pres * l1_out
        + snr_w * (w_lpips * lp_val + w_edge * edge_loss + w_in_l1 * l1_in)
    )
    return {
        "total": total.mean(),
        "diffusion": diff_loss.mean(),
        "pres": l1_out.mean(),
        "lpips": lp_val.mean(),
        "edge": edge_loss.mean(),
    }


@torch.no_grad()
def validate_finetune(diffusion, ema, lpips_fn, val_loader, device, amp_enabled):
    diffusion.model.eval()
    ema.apply_shadow(diffusion.model)
    fixed_ts = [100, 300, 500, 700]
    totals, lps = [], []

    rng_state = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    torch.manual_seed(999)

    for batch in val_loader:
        clear = batch["clear"].to(device)
        cloudy = batch["cloudy"].to(device)
        mask = batch["mask"].to(device)
        bs = clear.shape[0]
        for tv in fixed_ts:
            t = torch.full((bs,), tv, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                out = compute_finetune_losses(diffusion, lpips_fn, clear, cloudy, mask, t)
            totals.append(float(out["total"].item()))
            lps.append(float(out["lpips"].item()))

    torch.set_rng_state(rng_state)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng)
    ema.restore(diffusion.model)
    return float(np.mean(totals)), float(np.mean(lps))


def main():
    repo = Path(__file__).resolve().parent.parent
    with open(repo / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg = copy.deepcopy(cfg)
    cfg["data"]["processed_dir"] = str(repo / "data" / "processed_64")
    cfg["model"]["condition_on_mask"] = True
    cfg["model"]["condition_on_image"] = True
    if sys.platform.startswith("win"):
        cfg["training"]["num_workers"] = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = (device.type == "cuda")

    torch.manual_seed(123)
    model = create_model(cfg).to(device)
    diffusion = create_diffusion(cfg, model)

    # Load converged Variant C EMA weights as Phase 2 Fine-Tuning initialization
    base_ckpt_path = repo / "checkpoints" / "variant_C_best.pth"
    base_ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=False)
    if "ema_state" in base_ckpt and "shadow" in base_ckpt["ema_state"]:
        shadow = base_ckpt["ema_state"]["shadow"]
        for name, p in model.named_parameters():
            if name in shadow:
                p.data.copy_(shadow[name])
    else:
        model.load_state_dict(base_ckpt["model_state"])
    print(f"[Fine-Tuning Variant D] Initialized from {base_ckpt_path.name} (step {base_ckpt.get('step', '?')}) on {device}")

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    train_loader, val_loader, _ = get_dataloaders(cfg)
    ema = EMA(model, decay=0.996, start_step=50)

    total_ft_steps = 3000
    base_lr = 8.0e-5
    min_lr = 5.0e-6
    warmup = 150

    opt = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return max(0.05, s / max(1, warmup))
        prog = min(1.0, (s - warmup) / max(1, total_ft_steps - warmup))
        return (min_lr / base_lr) + (1.0 - min_lr / base_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    # Baseline validation before fine-tuning
    val_tot0, val_lp0 = validate_finetune(diffusion, ema, lpips_fn, val_loader, device, amp_enabled)
    print(f"[Fine-Tuning Variant D] Step    0/{total_ft_steps} (Base C) | val_total={val_tot0:.4f} | val_lpips={val_lp0:.4f}")

    best_val = val_tot0
    history = {
        "variant": "D_finetuned",
        "init_from": "variant_C_best.pth",
        "losses": "v_mse + 2.0*L_pres + alpha_bar*(0.25*LPIPS + 0.45*Sobel + 0.45*L1_in)",
        "lr": base_lr,
        "total_steps": total_ft_steps,
        "val": [{"step": 0, "val_total": round(val_tot0, 5), "val_lpips": round(val_lp0, 5)}],
    }

    ckpt_out = repo / "checkpoints" / "variant_D_finetuned_best.pth"
    # Save initial as fallback
    torch.save({
        "step": 0, "variant": "D_finetuned", "config": cfg, "best_val_loss": best_val,
        "model_state": model.state_dict(), "ema_state": ema.state_dict(),
    }, ckpt_out)

    step = 0
    t0 = time.time()
    while step < total_ft_steps:
        for batch in train_loader:
            if step >= total_ft_steps:
                break
            step += 1
            model.train()
            clear = batch["clear"].to(device, non_blocking=True)
            cloudy = batch["cloudy"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            # Bias 60% of fine-tuning steps toward t in [0, 600] where perceptual textures & semantics form
            bs = clear.shape[0]
            t_low = torch.randint(0, 600, (bs,), device=device)
            t_all = torch.randint(0, diffusion.num_timesteps, (bs,), device=device)
            use_low = (torch.rand(bs, device=device) < 0.60)
            t = torch.where(use_low, t_low, t_all)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                out = compute_finetune_losses(diffusion, lpips_fn, clear, cloudy, mask, t)
                loss = out["total"]

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)

            if step % 500 == 0 or step == total_ft_steps:
                val_tot, val_lp = validate_finetune(diffusion, ema, lpips_fn, val_loader, device, amp_enabled)
                elapsed = time.time() - t0
                print(
                    f"[Fine-Tuning Variant D] Step {step:4d}/{total_ft_steps} | "
                    f"train={loss.item():.4f} (lp={out['lpips'].item():.4f}, edge={out['edge'].item():.4f}) | "
                    f"val_total={val_tot:.4f} | val_lpips={val_lp:.4f} | {elapsed:.1f}s"
                )
                history["val"].append({
                    "step": step,
                    "val_total": round(val_tot, 5),
                    "val_lpips": round(val_lp, 5),
                })
                if val_tot < best_val:
                    best_val = val_tot
                    torch.save({
                        "step": step,
                        "variant": "D_finetuned",
                        "config": cfg,
                        "best_val_loss": best_val,
                        "model_state": model.state_dict(),
                        "ema_state": ema.state_dict(),
                    }, ckpt_out)

    history["total_minutes"] = round((time.time() - t0) / 60.0, 2)
    with open(repo / "logs" / "train_history_variant_D_finetuned.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[Fine-Tuning Variant D] Done in {history['total_minutes']} min | best_val={best_val:.4f}")


if __name__ == "__main__":
    main()
