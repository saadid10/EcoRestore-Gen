#!/usr/bin/env python3
"""
EcoRestore Gen — Phase 2 Evaluation: Fine-Tuned Variant D (LPIPS + Sobel) + Halo-Aware RePaint
==============================================================================================
Evaluates Variant D (Perceptual Fine-Tuned from Variant C) and Variant D + Halo-Aware RePaint
on the exact same N=300 stratified test set, updates cross_family_benchmark.json, and generates
fig11_finetuning_comparison.png.
"""

import json
import sys
import time
from pathlib import Path

import lpips
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data.dataset import EcoRestorePairedDataset
from evaluation.evaluate import (
    load_ddpm_variant,
    load_eurosat_classifiers,
    predict_eurosat_classes,
)
from evaluation.evaluate_cross_family import evaluate_predictions


def main():
    cfg = yaml.safe_load((REPO / "configs" / "config.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = EcoRestorePairedDataset(str(REPO / "data" / "processed_64"), split="test", protocol="controlled", augment=False)
    bins = {"lt30": [], "30_60": [], "gt60": []}
    for i, m in enumerate(ds.metadata):
        c = m["cloud_coverage"]
        b = "lt30" if c < 0.30 else ("30_60" if c <= 0.60 else "gt60")
        if len(bins[b]) < 100:
            bins[b].append(i)
    sel_idx = bins["lt30"] + bins["30_60"] + bins["gt60"]

    clear_01 = ds.clear[sel_idx].transpose(0, 3, 1, 2).astype(np.float32)
    cloudy_01 = ds.cloudy[sel_idx].transpose(0, 3, 1, 2).astype(np.float32)
    mask_01 = ds.mask[sel_idx][:, None, :, :].astype(np.float32)

    clfs = load_eurosat_classifiers(
        [str(REPO / "checkpoints" / f"eurosat_seed{s}.pth") for s in [42, 123, 456]], device
    )
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    gt_e = [
        predict_eurosat_classes(clfs, torch.from_numpy(clear_01[i:i + 100]).float(), device)
        for i in range(0, len(clear_01), 100)
    ]
    gt_preds = [np.concatenate([g[s] for g in gt_e]) for s in range(len(clfs))]

    _, diff_D, _ = load_ddpm_variant(cfg, "C", REPO / "checkpoints" / "variant_D_finetuned_best.pth", device)

    bench_path = REPO / "results" / "evaluation" / "cross_family_benchmark.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))

    saved_preds = {}
    for key, use_rep in [("ddpm_D_finetuned", False), ("ddpm_D_finetuned_repaint", True)]:
        print(f"Sampling {key} (K=5, DDIM-40)...")
        means, uncs = [], []
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            for i in range(0, len(sel_idx), 100):
                y = torch.from_numpy(cloudy_01[i:i + 100]).to(device) * 2.0 - 1.0
                m = torch.from_numpy(mask_01[i:i + 100]).to(device)
                draws = []
                for k in range(5):
                    torch.manual_seed(42 + k)
                    if use_rep:
                        s = diff_D.repaint_sample_loop(
                            y.shape, cloud_mask=m, cloudy_image=y, ddim_steps=40, eta=0.5, jump_n_sample=2
                        )
                    else:
                        s = diff_D.ddim_sample_loop(
                            y.shape, cloud_mask=m, cloudy_image=y, ddim_steps=40, eta=0.5
                        )
                    draws.append(((s.float() + 1.0) / 2.0).clamp(0, 1).cpu().numpy())
                d_np = np.stack(draws, axis=0)
                means.append(d_np.mean(axis=0))
                vm = d_np.var(axis=0).mean(axis=1)
                m_np = mask_01[i:i + 100, 0] > 0.5
                uncs.extend([float(vm[b][m_np[b]].mean()) if m_np[b].sum() >= 5 else 0.0 for b in range(len(vm))])
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = round((time.time() - t0) * 1000.0 / (len(sel_idx) * 5), 2)
        preds = np.concatenate(means, axis=0)
        saved_preds[key] = preds
        res = evaluate_predictions(preds, clear_01, mask_01, gt_preds, clfs, lpips_fn, device, np.array(uncs))
        res["inference_ms_per_sample"] = ms
        bench[key] = res
        print(
            f"{key:<26} | PSNR_c={res['psnr_cloud_mean']:5.2f} dB | SSIM_c={res['ssim_cloud_mean']:.4f} | "
            f"MAE_out={res['mae_outside_mean']:.4f} | LPIPS={res['lpips_mean']:.4f} | "
            f"FID512={res['fid_resnet512']:.4f} | EuroSAT={res['eurosat_agreement_mean']:.2f}% ± {res['eurosat_agreement_seed_std']:.2f}%"
        )

    bench_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")

    # Generate Progression Chart (fig11_finetuning_progression.png)
    methods = [
        ("cloudy", "Cloudy\nInput", "#64748b"),
        ("telea", "Telea\n(PDE)", "#eab308"),
        ("unet_l1", "UNet-L1\n(CNN)", "#94a3b8"),
        ("pix2pix_cgan", "Pix2Pix\n(cGAN)", "#f97316"),
        ("ddpm_C", "DDPM C\n(Base)", "#38bdf8"),
        ("ddpm_repaint", "DDPM C +\nHalo-RePaint", "#0ea5e9"),
        ("ddpm_D_finetuned", "Var. D FT\n(LPIPS+Sobel)", "#10b981"),
        ("ddpm_D_finetuned_repaint", "Var. D FT +\nHalo-RePaint ★", "#14b8a6"),
    ]
    labels = [m[1] for m in methods]
    colors_bar = [m[2] for m in methods]
    euro_vals = [bench[m[0]]["eurosat_agreement_mean"] for m in methods]
    fid_vals = [bench[m[0]]["fid_resnet512"] for m in methods]
    psnr_vals = [bench[m[0]]["psnr_cloud_mean"] for m in methods]
    lpips_vals = [bench[m[0]]["lpips_mean"] for m in methods]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    for ax, vals, title, ylabel, fmt in [
        (axes[0], euro_vals, "EuroSAT Semantic Agreement (% ↑)", "Top-1 Agreement (%)", "{:.1f}%"),
        (axes[1], fid_vals, "Distribution Quality FID-512 (↓ Better)", "Fréchet Distance (512-D)", "{:.3f}"),
        (axes[2], psnr_vals, "In-Cloud PSNR (dB ↑)", "PSNR (dB)", "{:.2f}"),
    ]:
        bars = ax.bar(range(len(labels)), vals, color=colors_bar, edgecolor="#0f172a", linewidth=0.8)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8.2, rotation=15, ha="right")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + max(vals) * 0.02, fmt.format(v),
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.15)

    plt.suptitle("Impact of Phase-2 Perceptual Fine-Tuning (LPIPS + Sobel) & Halo-Aware RePaint (N = 300)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_fig = REPO / "results" / "figures" / "fig11_finetuning_progression.png"
    plt.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED {out_fig}")


if __name__ == "__main__":
    main()
