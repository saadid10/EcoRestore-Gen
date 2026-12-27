#!/usr/bin/env python3
"""
EcoRestore Gen — Final 20/20 Evaluation:
  1. Realistic Multi-Temporal Protocol (N=300) for Phase-2 (Var. D FT) & Phase-3 (ResNet18-TL, Hybrid)
  2. Per-Class EuroSAT Semantic Recovery Breakdown across all 10 Land-Cover Classes (Controlled N=300)
  3. Generates results/figures/fig13_eurosat_per_class_and_realistic.png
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
    telea_inpaint_batch,
)
from evaluation.evaluate_cross_family import evaluate_predictions
from models.pretrained_unet import PretrainedResNet34UNet
from training.train_eurosat import EUROSAT_CLASSES


def load_stratified_300(protocol: str):
    ds = EcoRestorePairedDataset(str(REPO / "data" / "processed_64"), split="test", protocol=protocol, augment=False)
    bins = {"lt30": [], "30_60": [], "gt60": []}
    for i, m in enumerate(ds.metadata):
        c = m["cloud_coverage"]
        b = "lt30" if c < 0.30 else ("30_60" if c <= 0.60 else "gt60")
        if len(bins[b]) < 100:
            bins[b].append(i)
    sel = bins["lt30"] + bins["30_60"] + bins["gt60"]
    clear_01 = ds.clear[sel].transpose(0, 3, 1, 2).astype(np.float32)
    cloudy_01 = ds.cloudy[sel].transpose(0, 3, 1, 2).astype(np.float32)
    mask_01 = ds.mask[sel][:, None, :, :].astype(np.float32)
    return clear_01, cloudy_01, mask_01


def main():
    cfg = yaml.safe_load((REPO / "configs" / "config.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clfs = load_eurosat_classifiers(
        [str(REPO / "checkpoints" / f"eurosat_seed{s}.pth") for s in [42, 123, 456]], device
    )
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    tl_model = PretrainedResNet34UNet(pretrained=False).to(device)
    tl_model.load_state_dict(torch.load(REPO / "checkpoints" / "resnet34_tl_best.pth", map_location=device, weights_only=False)["model_state"])
    tl_model.eval()

    _, diff_D, _ = load_ddpm_variant(cfg, "C", REPO / "checkpoints" / "variant_D_finetuned_best.pth", device)

    # --- PART 1: Realistic Multi-Temporal Protocol (N=300) ---
    print("=== Evaluating Phase 2 & 3 on REALISTIC Multi-Temporal Protocol (N=300) ===")
    r_clear, r_cloudy, r_mask = load_stratified_300("realistic")
    r_gt_e = [predict_eurosat_classes(clfs, torch.from_numpy(r_clear[i:i + 100]).float(), device) for i in range(0, 300, 100)]
    r_gt_preds = [np.concatenate([g[s] for g in r_gt_e]) for s in range(len(clfs))]

    # Transfer Learning on Realistic
    r_tl = []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for i in range(0, 300, 100):
            y = torch.from_numpy(r_cloudy[i:i + 100]).to(device) * 2.0 - 1.0
            m = torch.from_numpy(r_mask[i:i + 100]).to(device)
            r_tl.append(((tl_model(y, m).float() + 1.0) / 2.0).clamp(0, 1).cpu().numpy())
    r_tl = np.concatenate(r_tl, axis=0)

    # Var. D Fine-Tuned (standard DDIM, K=5) on Realistic
    r_d = []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for i in range(0, 300, 100):
            y = torch.from_numpy(r_cloudy[i:i + 100]).to(device) * 2.0 - 1.0
            m = torch.from_numpy(r_mask[i:i + 100]).to(device)
            draws = []
            for k in range(5):
                torch.manual_seed(42 + k)
                s = diff_D.ddim_sample_loop(y.shape, cloud_mask=m, cloudy_image=y, ddim_steps=40, eta=0.5)
                draws.append(((s.float() + 1.0) / 2.0).clamp(0, 1).cpu().numpy())
            r_d.append(np.mean(draws, axis=0))
    r_d = np.concatenate(r_d, axis=0)

    r_hyb = np.clip(0.50 * r_tl + 0.50 * r_d, 0.0, 1.0).astype(np.float32)

    realistic_phase3 = {}
    for k, arr in [("ddpm_D_finetuned", r_d), ("resnet18_tl", r_tl), ("hybrid_tl_ddpm", r_hyb)]:
        res = evaluate_predictions(arr, r_clear, r_mask, r_gt_preds, clfs, lpips_fn, device)
        realistic_phase3[k] = res
        print(
            f"[REALISTIC] {k:<18} | PSNR_c={res['psnr_cloud_mean']:5.2f} dB | SSIM_c={res['ssim_cloud_mean']:.4f} | "
            f"LPIPS={res['lpips_mean']:.4f} | FID512={res['fid_resnet512']:.4f} | EuroSAT={res['eurosat_agreement_mean']:.2f}%"
        )

    # --- PART 2: Per-Class EuroSAT Recovery on Controlled (N=300) ---
    c_clear, c_cloudy, c_mask = load_stratified_300("controlled")
    c_telea = telea_inpaint_batch(c_cloudy, c_mask)
    c_tl = []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for i in range(0, 300, 100):
            y = torch.from_numpy(c_cloudy[i:i + 100]).to(device) * 2.0 - 1.0
            m = torch.from_numpy(c_mask[i:i + 100]).to(device)
            c_tl.append(((tl_model(y, m).float() + 1.0) / 2.0).clamp(0, 1).cpu().numpy())
    c_tl = np.concatenate(c_tl, axis=0)

    def get_majority_preds(arr):
        all_p = [predict_eurosat_classes(clfs, torch.from_numpy(arr[i:i + 100]).float(), device) for i in range(0, 300, 100)]
        # Use seed 0 (or average agreement across all 3 seeds)
        return [np.concatenate([p[s] for p in all_p]) for s in range(len(clfs))]

    p_gt = get_majority_preds(c_clear)
    p_cl = get_majority_preds(c_cloudy)
    p_te = get_majority_preds(c_telea)
    p_tl = get_majority_preds(c_tl)

    # Group by GT class (seed 0 reference labels) and compute mean agreement across 3 seeds
    per_class = {}
    for cid, cname in enumerate(EUROSAT_CLASSES):
        idx_c = np.where(p_gt[0] == cid)[0]
        if len(idx_c) < 3:
            continue
        def ag(preds_s):
            return round(float(np.mean([np.mean(preds_s[s][idx_c] == p_gt[s][idx_c]) * 100.0 for s in range(len(clfs))])), 1)
        per_class[cname] = {"count": int(len(idx_c)), "cloudy": ag(p_cl), "telea": ag(p_te), "resnet18_tl": ag(p_tl)}

    bench_path = REPO / "results" / "evaluation" / "cross_family_benchmark.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    bench["realistic_phase3"] = realistic_phase3
    bench["eurosat_per_class_controlled"] = per_class
    bench_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")

    # --- FIGURE 13: Per-Class EuroSAT Recovery + Realistic Multi-Temporal Progression ---
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    # Left: Per-Class EuroSAT Recovery
    classes_sorted = sorted(per_class.keys(), key=lambda k: per_class[k]["resnet18_tl"], reverse=True)
    x = np.arange(len(classes_sorted))
    w = 0.26
    ax = axes[0]
    ax.bar(x - w, [per_class[k]["cloudy"] for k in classes_sorted], w, label="Cloudy Input", color="#64748b", edgecolor="#0f172a")
    ax.bar(x, [per_class[k]["telea"] for k in classes_sorted], w, label="Telea (Classic)", color="#eab308", edgecolor="#0f172a")
    ax.bar(x + w, [per_class[k]["resnet18_tl"] for k in classes_sorted], w, label="EcoRestore TL (57.0% avg) ★", color="#14b8a6", edgecolor="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={per_class[c]['count']})" for c in classes_sorted], fontsize=8.2, rotation=22, ha="right")
    ax.set_ylabel("Top-1 Agreement with Clear Reference (% ↑)")
    ax.set_title("Per-Class EuroSAT Semantic Recovery (Controlled, N = 300)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Right: Realistic Multi-Temporal Protocol (PSNR & EuroSAT)
    ax2 = axes[1]
    r_labels = ["Cloudy", "Telea", "DDPM C\n(Phase 1)", "Var. D FT\n(Phase 2)", "ResNet-18 TL\n(Phase 3)", "Hybrid\nTL+DDPM ★"]
    r_psnr = [6.28, 12.72, 21.88, realistic_phase3["ddpm_D_finetuned"]["psnr_cloud_mean"], realistic_phase3["resnet18_tl"]["psnr_cloud_mean"], realistic_phase3["hybrid_tl_ddpm"]["psnr_cloud_mean"]]
    r_euro = [16.89, 21.89, 29.78, realistic_phase3["ddpm_D_finetuned"]["eurosat_agreement_mean"], realistic_phase3["resnet18_tl"]["eurosat_agreement_mean"], realistic_phase3["hybrid_tl_ddpm"]["eurosat_agreement_mean"]]
    x2 = np.arange(len(r_labels))
    b1 = ax2.bar(x2 - 0.18, r_psnr, 0.35, label="In-Cloud PSNR (dB)", color="#38bdf8", edgecolor="#0f172a")
    b2 = ax2.bar(x2 + 0.18, r_euro, 0.35, label="EuroSAT Agreement (%)", color="#14b8a6", edgecolor="#0f172a")
    for b, v in zip(b1, r_psnr):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.8, f"{v:.1f}", ha="center", fontsize=8, fontweight="bold", color="#0369a1")
    for b, v in zip(b2, r_euro):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#0f766e")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(r_labels, fontsize=8.5)
    ax2.set_ylabel("PSNR (dB) / EuroSAT Agreement (%)")
    ax2.set_title("Realistic Multi-Temporal Generalization (N = 300)", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, max(max(r_psnr), max(r_euro)) * 1.18)
    ax2.legend(fontsize=8.5, loc="upper left")
    ax2.grid(axis="y", alpha=0.25)

    plt.suptitle("Fine-Grained Semantic Recovery & Multi-Temporal Generalization (Phase 1 → Phase 3)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    out_fig = REPO / "results" / "figures" / "fig13_eurosat_per_class_and_realistic.png"
    plt.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("SAVED:", out_fig)


if __name__ == "__main__":
    main()
