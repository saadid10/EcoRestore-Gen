#!/usr/bin/env python3
"""
Live 2-Second Demo Script for the Professor (EcoRestore Gen — Fiche 08)
=======================================================================
Loads the trained Variant C DDPM checkpoint + frozen EuroSAT classifier,
restores a real held-out test cloudy satellite tile in < 2 seconds using K=5 DDIM-40 draws,
prints live PSNR / MAE_outside / EuroSAT predictions, and saves DEMO_LIVE_RESULT.png.
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.evaluate import compute_tile_metrics, load_ddpm_variant, load_eurosat_classifiers, predict_eurosat_classes
from training.train_eurosat import EUROSAT_CLASSES


def main():
    repo = Path(__file__).parent.parent
    with open(repo / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, diffusion, step = load_ddpm_variant(cfg, "C", repo / "checkpoints" / "variant_C_best.pth", device)
    clfs = load_eurosat_classifiers([str(repo / "checkpoints" / "eurosat_seed42.pth")], device)

    # Pick a representative 30-60% cloudy test bundle
    bundles = sorted((repo / "results" / "generated_restorations" / "controlled" / "30_60").glob("*_bundle.npz"))
    sample_path = bundles[0]
    d = np.load(sample_path)
    cloudy_01 = d["cloudy"]      # (3, 64, 64)
    clear_01 = d["clear_ref"]    # (3, 64, 64)
    mask_01 = d["mask"]          # (1, 64, 64)

    y_t = (torch.from_numpy(cloudy_01).unsqueeze(0).float() * 2.0 - 1.0).to(device)
    m_t = torch.from_numpy(mask_01).unsqueeze(0).float().to(device)

    t0 = time.time()
    draws = []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for _ in range(5):
            s = diffusion.ddim_sample_loop(y_t.shape, cloud_mask=m_t, cloudy_image=y_t, ddim_steps=40, eta=0.5)
            draws.append(((s.float() + 1.0) / 2.0).clamp(0, 1))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t0

    stacked = torch.stack(draws, dim=0)
    rest_01 = stacked.mean(dim=0)[0].cpu().numpy()
    var_01 = stacked.var(dim=0)[0].cpu().numpy().mean(axis=0)

    psnr_c, ssim_c, psnr_f, _, mae_out = compute_tile_metrics(rest_01, clear_01, mask_01)
    cls_in = EUROSAT_CLASSES[predict_eurosat_classes(clfs, torch.from_numpy(cloudy_01[None]), device)[0][0]]
    cls_out = EUROSAT_CLASSES[predict_eurosat_classes(clfs, torch.from_numpy(rest_01[None]), device)[0][0]]
    cls_ref = EUROSAT_CLASSES[predict_eurosat_classes(clfs, torch.from_numpy(clear_01[None]), device)[0][0]]

    print(f"=== LIVE DEMO COMPLETED IN {dt:.2f}s ({device}) ===")
    print(f"Sample: {sample_path.name} | Cloud cover: {mask_01.mean()*100:.1f}%")
    print(f"In-Cloud PSNR: {psnr_c:.2f} dB | Full PSNR: {psnr_f:.2f} dB | Out-of-Mask MAE: {mae_out:.4f}")
    print(f"EuroSAT Class -> Cloudy: {cls_in} | Restored (Var. C): {cls_out} | True Reference: {cls_ref}")

    out_img = repo / "DEMO_LIVE_RESULT.png"
    fig, axes = plt.subplots(1, 5, figsize=(13, 3))
    panels = [
        (cloudy_01.transpose(1, 2, 0), f"Cloudy Input\nEuroSAT: {cls_in}"),
        (mask_01[0], f"Cloud Mask ({mask_01.mean()*100:.0f}%)"),
        (rest_01.transpose(1, 2, 0), f"Variant C ({dt:.2f}s)\nPSNR={psnr_c:.1f}dB | {cls_out}"),
        (var_01, "Uncertainty (5-Sample Var)"),
        (clear_01.transpose(1, 2, 0), f"Clear Ground Truth\nEuroSAT: {cls_ref}"),
    ]
    for i, (im, tit) in enumerate(panels):
        axes[i].imshow(im, cmap="gray" if i == 1 else ("magma" if i == 3 else None))
        axes[i].set_title(tit, fontsize=9, fontweight="bold")
        axes[i].axis("off")
    plt.tight_layout()
    plt.savefig(out_img, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved live visualization to: {out_img}")


if __name__ == "__main__":
    main()
