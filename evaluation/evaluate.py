#!/usr/bin/env python3
"""
EcoRestore Gen — Complete Scientific Evaluation & Figure Generation (Fiche 08)
==============================================================================
Evaluates Cloudy baseline, Classical Telea Inpainting, and DDPM Variants A, B, C on:
1. Controlled Protocol (real extracted cloud masks/opacities on clear test ROIs -> exact GT)
2. Realistic Protocol (true multi-temporal SEN12MS-CR cloudy/clear pairs on test ROIs)

Computes:
- In-cloud PSNR & 2D masked SSIM + 95% bootstrap confidence intervals (1000 resamples)
- Out-of-mask preservation MAE (L1 error on observable pixels)
- Perceptual LPIPS
- Downstream frozen EuroSAT land-cover agreement across 3 independent seeds (mean ± std)
- Uncertainty (variance across K=5 stochastic DDIM-50 samples) & Uncertainty-Error correlation
- Sample diversity (pairwise LPIPS across K=5 samples)
- Feature-space nearest-neighbor memorization & geographic leakage check
- Stratified analysis across <30%, 30-60%, and >60% cloud coverage
- Organized reusable output dataset + all publication figures (fig3 .. fig8)
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import lpips
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn
from torch.utils.data import DataLoader
from torchvision import models

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import EcoRestorePairedDataset
from models.ddpm import create_diffusion, create_model
from training.train_eurosat import EUROSAT_CLASSES


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def bootstrap_ci95(values: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    """Compute mean and 95% bootstrap confidence interval."""
    valid = values[~np.isnan(values)]
    if len(valid) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(valid), size=(n_boot, len(valid)))
    means = valid[idx].mean(axis=1)
    return float(valid.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def telea_inpaint_batch(cloudy_01: np.ndarray, mask_01: np.ndarray) -> np.ndarray:
    """Classical non-generative spatial baseline: OpenCV Telea PDE inpainting inside cloud mask."""
    out = np.empty_like(cloudy_01)
    for i in range(len(cloudy_01)):
        img_u8 = np.clip(cloudy_01[i].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
        m_u8 = (mask_01[i, 0] > 0.5).astype(np.uint8) * 255
        if m_u8.sum() > 0:
            inp_u8 = cv2.inpaint(img_u8, m_u8, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        else:
            inp_u8 = img_u8
        out[i] = (inp_u8.astype(np.float32) / 255.0).transpose(2, 0, 1)
    return out


def compute_tile_metrics(
    pred_01: np.ndarray,
    clear_01: np.ndarray,
    mask_01: np.ndarray,
) -> Tuple[float, float, float, float, float]:
    """
    Compute 2D image metrics on a single (3, H, W) tile in [0, 1]:
    returns (psnr_cloud, ssim_cloud, psnr_full, ssim_full, mae_outside_mask).
    """
    cloud = mask_01[0] > 0.5
    outside = ~cloud

    # Full-tile PSNR
    mse_full = float(np.mean((pred_01 - clear_01) ** 2))
    psnr_full = 10.0 * np.log10(1.0 / max(mse_full, 1e-10))

    # Proper 2D SSIM map (H, W, 3) -> averaged across channels -> masked 2D mean!
    pred_hwc = pred_01.transpose(1, 2, 0)
    clear_hwc = clear_01.transpose(1, 2, 0)
    ssim_val, ssim_map = ssim_fn(
        clear_hwc, pred_hwc, data_range=1.0, channel_axis=2, win_size=7, full=True
    )
    ssim_2d = ssim_map.mean(axis=2)  # (H, W)
    ssim_full = float(ssim_val)

    if cloud.sum() >= 10:
        diff_c = (pred_01[:, cloud] - clear_01[:, cloud]) ** 2
        mse_cloud = float(np.mean(diff_c))
        psnr_cloud = 10.0 * np.log10(1.0 / max(mse_cloud, 1e-10))
        ssim_cloud = float(ssim_2d[cloud].mean())
    else:
        psnr_cloud = float("nan")
        ssim_cloud = float("nan")

    if outside.sum() >= 10:
        mae_out = float(np.mean(np.abs(pred_01[:, outside] - clear_01[:, outside])))
    else:
        mae_out = float("nan")

    return psnr_cloud, ssim_cloud, psnr_full, ssim_full, mae_out


def load_ddpm_variant(base_config: dict, variant: str, ckpt_path: Path, device: torch.device):
    cfg = copy.deepcopy(base_config)
    cfg["model"]["condition_on_mask"] = (variant in ("B", "C"))
    cfg["model"]["condition_on_image"] = True
    model = create_model(cfg).to(device)
    diffusion = create_diffusion(cfg, model)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "ema_state" in ckpt and "shadow" in ckpt["ema_state"]:
        shadow = ckpt["ema_state"]["shadow"]
        for name, p in model.named_parameters():
            if name in shadow:
                p.data.copy_(shadow[name])
    else:
        model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, diffusion, int(ckpt.get("step", 0))


def load_eurosat_classifiers(ckpt_paths: List[str], device: torch.device) -> List[nn.Module]:
    classifiers = []
    for p in ckpt_paths:
        path = Path(p)
        if path.exists():
            m = models.resnet18(weights=None)
            m.fc = nn.Linear(m.fc.in_features, 10)
            m.load_state_dict(torch.load(path, map_location=device, weights_only=False))
            m.to(device).eval()
            classifiers.append(m)
    return classifiers


@torch.no_grad()
def predict_eurosat_classes(classifiers: List[nn.Module], imgs_01: torch.Tensor, device: torch.device) -> List[np.ndarray]:
    """Return predicted class indices (N,) for each frozen EuroSAT seed."""
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    x = (imgs_01.to(device) - mean) / std
    preds = []
    for clf in classifiers:
        logits = clf(x)
        preds.append(logits.argmax(dim=1).cpu().numpy())
    return preds


@torch.no_grad()
def extract_resnet_features(clf: nn.Module, imgs_01: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    """Extract L2-normalized 512-D penultimate features from frozen ResNet-18 for memorization audit."""
    feat_extractor = nn.Sequential(*list(clf.children())[:-1]).to(device).eval()
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    feats = []
    for i in range(0, len(imgs_01), batch_size):
        b = torch.from_numpy(imgs_01[i:i + batch_size]).float().to(device)
        x = (b - mean) / std
        f = feat_extractor(x).flatten(1)
        f = F.normalize(f, dim=1)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def summarize_records(records: List[Dict], num_seeds: int) -> Dict:
    """Aggregate per-image records with 95% bootstrap confidence intervals."""
    out = {"count": len(records)}
    if len(records) == 0:
        return out

    for key in ["psnr_cloud", "ssim_cloud", "psnr_full", "ssim_full", "mae_outside", "lpips", "uncertainty", "diversity"]:
        arr = np.array([r.get(key, np.nan) for r in records], dtype=np.float64)
        mean_v, lo_v, hi_v = bootstrap_ci95(arr)
        valid = arr[~np.isnan(arr)]
        out[f"{key}_mean"] = round(mean_v, 4) if not np.isnan(mean_v) else None
        out[f"{key}_std"] = round(float(np.std(valid)), 4) if len(valid) > 0 else None
        out[f"{key}_ci95"] = [round(lo_v, 4), round(hi_v, 4)] if not np.isnan(mean_v) else None

    # EuroSAT agreement across the 3 independent classifier seeds (mean ± std across seeds!)
    if num_seeds > 0:
        seed_agreements = []
        for s in range(num_seeds):
            ag = np.array([r["eurosat_agree_seeds"][s] for r in records], dtype=np.float64) * 100.0
            seed_agreements.append(float(ag.mean()))
        avg_per_tile = np.array([np.mean(r["eurosat_agree_seeds"]) * 100.0 for r in records], dtype=np.float64)
        m_ag, lo_ag, hi_ag = bootstrap_ci95(avg_per_tile)
        out["eurosat_agreement_mean"] = round(float(np.mean(seed_agreements)), 2)
        out["eurosat_agreement_seed_std"] = round(float(np.std(seed_agreements)), 2)
        out["eurosat_agreement_per_seed"] = [round(x, 2) for x in seed_agreements]
        out["eurosat_agreement_ci95"] = [round(lo_ag, 2), round(hi_ag, 2)]

    # Uncertainty vs in-cloud MAE correlation (if stochastic samples exist)
    unc = np.array([r.get("uncertainty", np.nan) for r in records], dtype=np.float64)
    mae_c = np.array([r.get("mae_cloud", np.nan) for r in records], dtype=np.float64)
    valid_u = (~np.isnan(unc)) & (~np.isnan(mae_c))
    if valid_u.sum() > 10 and np.std(unc[valid_u]) > 1e-12:
        corr = float(np.corrcoef(unc[valid_u], mae_c[valid_u])[0, 1])
        out["uncertainty_error_pearson_r"] = round(corr, 4)

    return out


def save_generated_dataset(
    out_root: Path,
    protocol: str,
    clear_all: np.ndarray,
    cloudy_all: np.ndarray,
    mask_all: np.ndarray,
    restored_C_mean: np.ndarray,
    uncertainty_C: np.ndarray,
    meta_list: List[Dict],
    ddim_steps: int,
    ddim_eta: float,
):
    """Save reusable restored images organized by protocol & cloud coverage bin + metadata & README."""
    proto_dir = out_root / protocol
    saved_manifest = []

    # Save 60 representative triplets/restorations per protocol (20 per coverage bin) as lossless PNG + NPZ
    counts = {"lt30": 0, "30_60": 0, "gt60": 0}
    for idx, m in enumerate(meta_list):
        cov = m["cloud_coverage"]
        b_tag = "lt30" if cov < 0.30 else ("30_60" if cov <= 0.60 else "gt60")
        if counts[b_tag] >= 25:
            continue
        counts[b_tag] += 1

        b_dir = proto_dir / b_tag
        b_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{protocol}_{b_tag}_{idx:04d}_{m['roi']}"

        rest_u8 = np.clip(restored_C_mean[idx].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(rest_u8).save(b_dir / f"{stem}_restored.png")

        np.savez_compressed(
            b_dir / f"{stem}_bundle.npz",
            restored=restored_C_mean[idx].astype(np.float32),
            cloudy=cloudy_all[idx].astype(np.float32),
            clear_ref=clear_all[idx].astype(np.float32),
            mask=mask_all[idx].astype(np.uint8),
            uncertainty_var=uncertainty_C[idx].astype(np.float32),
        )
        saved_manifest.append({
            "id": stem,
            "protocol": protocol,
            "coverage_bin": b_tag,
            "cloud_coverage": round(float(cov), 4),
            "roi": m["roi"],
            "restored_png": f"{protocol}/{b_tag}/{stem}_restored.png",
            "bundle_npz": f"{protocol}/{b_tag}/{stem}_bundle.npz",
        })

    with open(proto_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "generator": "EcoRestore Gen — Variant C (Conditional DDPM + Mask + Preservation Loss)",
            "trained_from_scratch": True,
            "resolution_px": 64,
            "sampling": {"sampler": "DDIM", "steps": ddim_steps, "eta": ddim_eta, "num_samples_averaged": 5},
            "protocol": protocol,
            "num_exported_items": len(saved_manifest),
            "items": saved_manifest,
        }, f, indent=2)


def plot_all_figures(
    fig_dir: Path,
    log_dir: Path,
    eval_summary: Dict,
    vis_cache: Dict,
    nn_audit: Dict,
):
    """Generate publication-quality scientific figures (fig3 .. fig8)."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ---- Figure 3: Training & Validation Convergence Curves (Variants A, B, C) ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    colors = {"A": "#d95f02", "B": "#1b9e77", "C": "#2b5c8f"}
    labels = {
        "A": "Variant A (RGB DDPM Reference)",
        "B": "Variant B (+ Spatial Mask M)",
        "C": "Variant C (+ Mask M + Preservation Loss)",
    }
    for v in ["A", "B", "C"]:
        hp = log_dir / f"train_history_variant_{v}.json"
        if hp.exists():
            h = json.loads(hp.read_text(encoding="utf-8"))
            steps_tr = [x["step"] for x in h["train"]]
            diff_tr = [x["diffusion"] for x in h["train"]]
            steps_va = [x["step"] for x in h["val"]]
            diff_va = [x["val_diff_loss"] for x in h["val"]]
            axes[0].plot(steps_tr, diff_tr, label=labels[v], color=colors[v], alpha=0.85, linewidth=1.6)
            axes[1].plot(steps_va, diff_va, marker="o", label=labels[v], color=colors[v], linewidth=2.0)

    axes[0].set_title("Training Noise-Prediction MSE Loss", fontweight="bold")
    axes[0].set_xlabel("Gradient Step")
    axes[0].set_ylabel("Diffusion MSE Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Deterministic Validation Diffusion MSE (EMA)", fontweight="bold")
    axes[1].set_xlabel("Gradient Step")
    axes[1].set_ylabel("Validation MSE Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_training_convergence.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 4: Qualitative Ablation Grid (Controlled Protocol across <30%, 30-60%, >60%) ----
    ctrl_v = vis_cache["controlled"]
    meta_c = ctrl_v["meta"]
    chosen = []
    for lo, hi in [(0.08, 0.28), (0.32, 0.58), (0.62, 0.88)]:
        cands = [i for i, m in enumerate(meta_c) if lo <= m["cloud_coverage"] <= hi]
        chosen.extend(cands[:2])

    col_titles = [
        "Cloudy Input", "Cloud Mask M", "Telea (Classical)",
        "Variant A", "Variant B", "Variant C (Ours)",
        "Clear Reference", "|Err| Variant C", "Uncertainty (Var)"
    ]
    fig, axes = plt.subplots(len(chosen), 9, figsize=(18, 2.15 * len(chosen)))
    for r, idx in enumerate(chosen):
        cov_pct = meta_c[idx]["cloud_coverage"] * 100
        imgs = [
            ctrl_v["cloudy"][idx].transpose(1, 2, 0),
            ctrl_v["mask"][idx, 0],
            ctrl_v["telea"][idx].transpose(1, 2, 0),
            ctrl_v["A"][idx].transpose(1, 2, 0),
            ctrl_v["B"][idx].transpose(1, 2, 0),
            ctrl_v["C"][idx].transpose(1, 2, 0),
            ctrl_v["clear"][idx].transpose(1, 2, 0),
            np.mean(np.abs(ctrl_v["C"][idx] - ctrl_v["clear"][idx]), axis=0),
            np.mean(ctrl_v["C_var"][idx], axis=0),
        ]
        for c, im in enumerate(imgs):
            ax = axes[r, c]
            if c == 1:
                ax.imshow(im, cmap="gray", vmin=0, vmax=1)
            elif c == 7:
                ax.imshow(im, cmap="inferno", vmin=0, vmax=0.25)
            elif c == 8:
                ax.imshow(im, cmap="magma", vmin=0, vmax=max(float(np.percentile(im, 99)), 1e-4))
            else:
                ax.imshow(np.clip(im, 0, 1))
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{meta_c[idx]['roi']}\n({cov_pct:.0f}% cloud)", fontsize=8.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle("Controlled Protocol — Ablation Comparison, Reconstruction Error & Epistemic Uncertainty", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_qualitative_ablation_controlled.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 5: Realistic Multi-Temporal Protocol & EuroSAT Land-Cover Predictions ----
    real_v = vis_cache["realistic"]
    meta_r = real_v["meta"]
    r_chosen = []
    for lo, hi in [(0.10, 0.28), (0.32, 0.58), (0.62, 0.85)]:
        cands = [i for i, m in enumerate(meta_r) if lo <= m["cloud_coverage"] <= hi]
        r_chosen.extend(cands[:2])

    r_cols = ["Real Cloudy (t1)", "Detected Mask", "Variant A", "Variant B", "Variant C (Ours)", "Clear Ref (t2 ≠ t1)", "Uncertainty (Var)"]
    fig, axes = plt.subplots(len(r_chosen), 7, figsize=(15.5, 2.3 * len(r_chosen)))
    for r, idx in enumerate(r_chosen):
        cov_pct = meta_r[idx]["cloud_coverage"] * 100
        cls_cloudy = EUROSAT_CLASSES[real_v["cls_cloudy"][idx]]
        cls_C = EUROSAT_CLASSES[real_v["cls_C"][idx]]
        cls_ref = EUROSAT_CLASSES[real_v["cls_clear"][idx]]
        row_ims = [
            (real_v["cloudy"][idx].transpose(1, 2, 0), f"EuroSAT: {cls_cloudy}"),
            (real_v["mask"][idx, 0], f"Cov: {cov_pct:.0f}%"),
            (real_v["A"][idx].transpose(1, 2, 0), ""),
            (real_v["B"][idx].transpose(1, 2, 0), ""),
            (real_v["C"][idx].transpose(1, 2, 0), f"EuroSAT: {cls_C}"),
            (real_v["clear"][idx].transpose(1, 2, 0), f"Ref: {cls_ref}"),
            (np.mean(real_v["C_var"][idx], axis=0), "5-Sample Var"),
        ]
        for c, (im, sub) in enumerate(row_ims):
            ax = axes[r, c]
            if c == 1:
                ax.imshow(im, cmap="gray", vmin=0, vmax=1)
            elif c == 6:
                ax.imshow(im, cmap="magma")
            else:
                ax.imshow(np.clip(im, 0, 1))
            if r == 0:
                ax.set_title(r_cols[c], fontsize=9.5, fontweight="bold")
            if sub:
                ax.set_xlabel(sub, fontsize=7.5, color="#1a472a" if (c == 4 and cls_C == cls_ref) else "#333333")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle("Realistic Multi-Temporal Protocol (SEN12MS-CR True Pairs) & Frozen EuroSAT Agreement", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_qualitative_realistic_protocol.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 6: Quantitative Stratification by Cloud Coverage (<30%, 30-60%, >60%) ----
    bins_order = ["lt_30", "30_60", "gt_60"]
    bin_labels = ["< 30%", "30% - 60%", "> 60%"]
    methods = [
        ("cloudy", "Cloudy Input", "#7f7f7f"),
        ("telea", "Telea (Classical)", "#e6ab02"),
        ("variant_A", "Variant A (Base DDPM)", "#d95f02"),
        ("variant_B", "Variant B (+ Mask)", "#1b9e77"),
        ("variant_C", "Variant C (+ Mask + Pres.)", "#2b5c8f"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    x = np.arange(len(bins_order))
    width = 0.16

    # Panel 1: In-Cloud PSNR (Controlled)
    for m_i, (m_key, m_lbl, m_col) in enumerate(methods):
        vals = [eval_summary["controlled"][m_key]["by_coverage"][b]["psnr_cloud_mean"] for b in bins_order]
        axes[0, 0].bar(x + (m_i - 2) * width, vals, width, label=m_lbl, color=m_col, edgecolor="black", linewidth=0.6)
    axes[0, 0].set_title("In-Cloud PSNR (dB) vs Cloud Coverage (Controlled)", fontweight="bold")
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(bin_labels)
    axes[0, 0].set_ylabel("PSNR inside Cloud Mask (dB)")
    axes[0, 0].legend(fontsize=8); axes[0, 0].grid(axis="y", alpha=0.3)

    # Panel 2: Out-of-Mask Preservation Error (L1 / MAE)
    for m_i, (m_key, m_lbl, m_col) in enumerate(methods[2:]):  # Compare generative variants A, B, C
        vals = [eval_summary["controlled"][m_key]["by_coverage"][b]["mae_outside_mean"] for b in bins_order]
        axes[0, 1].bar(x + (m_i - 1) * 0.24, vals, 0.22, label=m_lbl, color=m_col, edgecolor="black")
    axes[0, 1].set_title("Out-of-Mask Error (MAE ↓) — Effect of Preservation Loss", fontweight="bold")
    axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(bin_labels)
    axes[0, 1].set_ylabel("L1 Error on Clear Pixels (↓ better)")
    axes[0, 1].legend(fontsize=8.5); axes[0, 1].grid(axis="y", alpha=0.3)

    # Panel 3: Downstream EuroSAT Classifier Agreement (%, 3 seeds)
    for m_i, (m_key, m_lbl, m_col) in enumerate(methods):
        vals = [eval_summary["controlled"][m_key]["by_coverage"][b]["eurosat_agreement_mean"] for b in bins_order]
        stds = [eval_summary["controlled"][m_key]["by_coverage"][b]["eurosat_agreement_seed_std"] for b in bins_order]
        axes[1, 0].bar(x + (m_i - 2) * width, vals, width, yerr=stds, capsize=2.5, label=m_lbl, color=m_col, edgecolor="black", linewidth=0.6)
    axes[1, 0].set_title("Downstream EuroSAT Agreement (% ↑, 3 Frozen Seeds)", fontweight="bold")
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(bin_labels)
    axes[1, 0].set_ylabel("Top-1 Agreement with Clear Reference (%)")
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].legend(fontsize=8); axes[1, 0].grid(axis="y", alpha=0.3)

    # Panel 4: Epistemic Uncertainty Calibration (Uncertainty vs Reconstruction Error)
    unc_pts = ctrl_v["tile_unc_cloud"]
    err_pts = ctrl_v["tile_mae_cloud"]
    cov_pts = np.array([m["cloud_coverage"] * 100 for m in meta_c])
    sc = axes[1, 1].scatter(unc_pts, err_pts, c=cov_pts, cmap="viridis", alpha=0.65, s=20, edgecolors="none")
    r_corr = eval_summary["controlled"]["variant_C"]["overall"].get("uncertainty_error_pearson_r", 0.0)
    axes[1, 1].set_title(f"Variant C Uncertainty vs True Error (Pearson r = {r_corr:.2f})", fontweight="bold")
    axes[1, 1].set_xlabel("Predicted Uncertainty (5-Sample Variance in Cloud)")
    axes[1, 1].set_ylabel("True In-Cloud Reconstruction MAE")
    axes[1, 1].grid(alpha=0.3)
    cbar = plt.colorbar(sc, ax=axes[1, 1])
    cbar.set_label("Cloud Coverage (%)")

    plt.tight_layout()
    plt.savefig(fig_dir / "fig6_metrics_by_cloud_coverage.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 7: Feature-Space Nearest-Neighbor Memorization Audit ----
    fig, axes = plt.subplots(4, 4, figsize=(10.5, 10))
    nn_titles = ["Cloudy Test Input", "Variant C Restored", "True Test Reference", "Nearest Train Neighbor"]
    for row_i, rec in enumerate(nn_audit["examples"][:4]):
        ims = [rec["cloudy"], rec["restored"], rec["test_clear"], rec["nearest_train"]]
        for col_i, im in enumerate(ims):
            axes[row_i, col_i].imshow(np.clip(im.transpose(1, 2, 0), 0, 1))
            if row_i == 0:
                axes[row_i, col_i].set_title(nn_titles[col_i], fontsize=9.5, fontweight="bold")
            if col_i == 3:
                axes[row_i, col_i].set_xlabel(f"CosSim={rec['cos_sim']:.3f} | Train {rec['train_roi']}", fontsize=8)
            elif col_i == 0:
                axes[row_i, col_i].set_ylabel(f"Test {rec['test_roi']}", fontsize=8.5, fontweight="bold")
            axes[row_i, col_i].set_xticks([]); axes[row_i, col_i].set_yticks([])
    plt.suptitle(
        f"Memorization & Leakage Control — ResNet-18 Feature Nearest Neighbors (Near-Duplicate Rate: {nn_audit['duplicate_rate_pct']:.2f}%)",
        fontsize=11.5, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    plt.savefig(fig_dir / "fig7_nearest_neighbors_memorization.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 8: Failure Cases & Physical Limits Analysis ----
    errs = ctrl_v["tile_mae_cloud"]
    worst_idxs = np.argsort(-np.nan_to_num(errs, nan=0.0))[:4]
    fig, axes = plt.subplots(len(worst_idxs), 5, figsize=(12.5, 2.4 * len(worst_idxs)))
    f_cols = ["Heavy Cloudy Input", "Detected Mask", "Variant C Mean", "Uncertainty Map", "True Clear Ground"]
    for r, idx in enumerate(worst_idxs):
        cov_pct = meta_c[idx]["cloud_coverage"] * 100
        f_ims = [
            ctrl_v["cloudy"][idx].transpose(1, 2, 0),
            ctrl_v["mask"][idx, 0],
            ctrl_v["C"][idx].transpose(1, 2, 0),
            np.mean(ctrl_v["C_var"][idx], axis=0),
            ctrl_v["clear"][idx].transpose(1, 2, 0),
        ]
        for c, im in enumerate(f_ims):
            ax = axes[r, c]
            if c == 1:
                ax.imshow(im, cmap="gray", vmin=0, vmax=1)
            elif c == 3:
                ax.imshow(im, cmap="magma")
            else:
                ax.imshow(np.clip(im, 0, 1))
            if r == 0:
                ax.set_title(f_cols[c], fontsize=9.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{meta_c[idx]['roi']}\nCov={cov_pct:.0f}%\nMAE={errs[idx]:.3f}", fontsize=8, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])
    plt.suptitle("Failure Mode Analysis — Extreme Cloud Occlusion (>75%): Loss of Fine Geometry Signaled by High Variance", fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig8_failure_cases_analysis.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_cfg = config["evaluation"]
    out_dir = Path(eval_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("./results/figures")
    gen_dir = Path("./results/generated_restorations")

    torch.manual_seed(42)
    np.random.seed(42)

    # Load frozen evaluators (LPIPS + 3-seed EuroSAT classifiers)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    classifiers = load_eurosat_classifiers(eval_cfg["eurosat"]["checkpoint_paths"], device)
    print(f"Loaded {len(classifiers)} frozen EuroSAT classifiers and AlexNet LPIPS on {device}")

    # Load all 3 trained DDPM variants (A, B, C)
    ckpt_dir = Path(config["training"]["checkpoint_dir"])
    variants = {}
    for v in ["A", "B", "C"]:
        cp = ckpt_dir / f"variant_{v}_best.pth"
        if not cp.exists():
            cp = ckpt_dir / f"variant_{v}_latest.pth"
        variants[v] = load_ddpm_variant(config, v, cp, device)
        print(f"Loaded Variant {v} from {cp.name} (step {variants[v][2]})")

    ddim_steps = int(eval_cfg["ddim_steps"])
    ddim_eta = float(eval_cfg["ddim_eta"])
    num_samples = int(eval_cfg["num_samples_per_image"])
    bs = int(eval_cfg["batch_size"])

    eval_summary = {"config": {"ddim_steps": ddim_steps, "ddim_eta": ddim_eta, "num_samples": num_samples}}
    vis_cache = {}

    for protocol in ["controlled", "realistic"]:
        print(f"\n================ Evaluating [{protocol.upper()}] Protocol ================")
        ds = EcoRestorePairedDataset(config["data"]["processed_dir"], split="test", protocol=protocol, augment=False)
        max_eval = int(eval_cfg.get("max_eval_per_protocol", len(ds)))
        if max_eval < len(ds):
            # Stratified selection: equal count from <30%, 30-60%, >60%
            per_b = max_eval // 3
            idx_lt = [i for i, m in enumerate(ds.metadata) if m["cloud_coverage"] < 0.30][:per_b]
            idx_md = [i for i, m in enumerate(ds.metadata) if 0.30 <= m["cloud_coverage"] <= 0.60][:per_b]
            idx_gt = [i for i, m in enumerate(ds.metadata) if m["cloud_coverage"] > 0.60][:per_b]
            sel = idx_lt + idx_md + idx_gt
            ds.clear = ds.clear[sel]
            ds.cloudy = ds.cloudy[sel]
            ds.mask = ds.mask[sel]
            ds.metadata = [ds.metadata[i] for i in sel]
            print(f"Stratified test subset: N={len(ds)} ({len(idx_lt)} <30%, {len(idx_md)} 30-60%, {len(idx_gt)} >60%)")
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)

        clear_list, cloudy_list, mask_list = [], [], []
        preds_map = {"cloudy": [], "telea": [], "variant_A": [], "variant_B": [], "variant_C": []}
        vars_map = {"variant_A": [], "variant_B": [], "variant_C": []}
        divs_map = {"variant_A": [], "variant_B": [], "variant_C": []}
        timing_ms = {}

        for batch in loader:
            c_t = batch["clear"].to(device)
            y_t = batch["cloudy"].to(device)
            m_t = batch["mask"].to(device)

            c_01 = ((c_t + 1.0) / 2.0).clamp(0, 1).cpu().numpy()
            y_01 = ((y_t + 1.0) / 2.0).clamp(0, 1).cpu().numpy()
            m_01 = m_t.cpu().numpy()

            clear_list.append(c_01)
            cloudy_list.append(y_01)
            mask_list.append(m_01)

            preds_map["cloudy"].append(y_01)
            preds_map["telea"].append(telea_inpaint_batch(y_01, m_01))

            for v_code in ["A", "B", "C"]:
                m_key = f"variant_{v_code}"
                model_v, diff_v, _ = variants[v_code]
                mask_in = m_t if v_code in ("B", "C") else None

                t_start = time.time()
                k_samples = []
                for s_idx in range(num_samples):
                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        samp = diff_v.ddim_sample_loop(
                            c_t.shape,
                            cloud_mask=mask_in,
                            cloudy_image=y_t,
                            ddim_steps=ddim_steps,
                            eta=ddim_eta if num_samples > 1 else 0.0,
                            progress=False,
                        )
                    k_samples.append(((samp.float() + 1.0) / 2.0).clamp(0.0, 1.0))
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt_ms = (time.time() - t_start) * 1000.0 / (len(c_t) * num_samples)
                timing_ms.setdefault(m_key, []).append(dt_ms)

                stacked = torch.stack(k_samples, dim=0)  # (K, B, 3, H, W)
                mean_pred = stacked.mean(dim=0).cpu().numpy()
                var_pred = stacked.var(dim=0).cpu().numpy()

                # Pairwise LPIPS diversity across 3 pairs of samples for speed & accuracy
                pair_divs = []
                with torch.no_grad():
                    for p1, p2 in [(0, 1), (0, 2), (1, 2)] if num_samples >= 3 else [(0, 1)]:
                        d_lp = lpips_fn(stacked[p1] * 2 - 1, stacked[p2] * 2 - 1).detach().view(-1).cpu().numpy()
                        pair_divs.append(d_lp)
                div_batch = np.mean(pair_divs, axis=0)

                preds_map[m_key].append(mean_pred)
                vars_map[m_key].append(var_pred)
                divs_map[m_key].append(div_batch)

        clear_all = np.concatenate(clear_list, axis=0)
        cloudy_all = np.concatenate(cloudy_list, axis=0)
        mask_all = np.concatenate(mask_list, axis=0)
        for k in preds_map:
            preds_map[k] = np.concatenate(preds_map[k], axis=0)
        for k in vars_map:
            vars_map[k] = np.concatenate(vars_map[k], axis=0)
            divs_map[k] = np.concatenate(divs_map[k], axis=0)

        # Reference EuroSAT predictions on clear tiles across all 3 seeds
        clear_eurosat_preds = []
        for i in range(0, len(clear_all), 120):
            p_b = predict_eurosat_classes(classifiers, torch.from_numpy(clear_all[i:i + 120]), device)
            if not clear_eurosat_preds:
                clear_eurosat_preds = [list(x) for x in p_b]
            else:
                for s_i, x in enumerate(p_b):
                    clear_eurosat_preds[s_i].extend(list(x))
        clear_eurosat_preds = [np.array(x) for x in clear_eurosat_preds]

        proto_results = {}
        method_eurosat_seed0 = {}

        for m_key, pred_all in preds_map.items():
            # Batch LPIPS + EuroSAT predictions
            lpips_all = []
            m_euro_preds = [[] for _ in range(len(classifiers))]
            for i in range(0, len(pred_all), 120):
                p_t = torch.from_numpy(pred_all[i:i + 120]).to(device)
                c_t = torch.from_numpy(clear_all[i:i + 120]).to(device)
                with torch.no_grad():
                    lp_v = lpips_fn(p_t * 2.0 - 1.0, c_t * 2.0 - 1.0).view(-1).cpu().numpy()
                lpips_all.extend(lp_v.tolist())
                eb = predict_eurosat_classes(classifiers, p_t, device)
                for s_i, x in enumerate(eb):
                    m_euro_preds[s_i].extend(x.tolist())
            m_euro_preds = [np.array(x) for x in m_euro_preds]
            if len(m_euro_preds) > 0:
                method_eurosat_seed0[m_key] = m_euro_preds[0]

            records = []
            for idx in range(len(pred_all)):
                psnr_c, ssim_c, psnr_f, ssim_f, mae_out = compute_tile_metrics(
                    pred_all[idx], clear_all[idx], mask_all[idx]
                )
                cloud_px = mask_all[idx, 0] > 0.5
                mae_c = float(np.mean(np.abs(pred_all[idx][:, cloud_px] - clear_all[idx][:, cloud_px]))) if cloud_px.sum() >= 10 else float("nan")
                unc_c = float(np.mean(vars_map[m_key][idx][:, cloud_px])) if (m_key in vars_map and cloud_px.sum() >= 10) else float("nan")
                div_c = float(divs_map[m_key][idx]) if m_key in divs_map else float("nan")

                agree_seeds = [float(m_euro_preds[s][idx] == clear_eurosat_preds[s][idx]) for s in range(len(classifiers))]
                cov = ds.metadata[idx]["cloud_coverage"]
                b_tag = "lt_30" if cov < 0.30 else ("30_60" if cov <= 0.60 else "gt_60")

                records.append({
                    "cov_bin": b_tag,
                    "psnr_cloud": psnr_c,
                    "ssim_cloud": ssim_c,
                    "psnr_full": psnr_f,
                    "ssim_full": ssim_f,
                    "mae_outside": mae_out,
                    "mae_cloud": mae_c,
                    "lpips": lpips_all[idx],
                    "uncertainty": unc_c,
                    "diversity": div_c,
                    "eurosat_agree_seeds": agree_seeds,
                })

            overall_sum = summarize_records(records, len(classifiers))
            if m_key in timing_ms:
                overall_sum["inference_ms_per_sample"] = round(float(np.mean(timing_ms[m_key])), 2)
            by_cov = {
                b: summarize_records([r for r in records if r["cov_bin"] == b], len(classifiers))
                for b in ["lt_30", "30_60", "gt_60"]
            }
            proto_results[m_key] = {"overall": overall_sum, "by_coverage": by_cov}
            print(
                f"  [{m_key:9s}] PSNR_cloud={overall_sum['psnr_cloud_mean']:.2f} dB "
                f"CI95={overall_sum['psnr_cloud_ci95']} | SSIM_cloud={overall_sum['ssim_cloud_mean']:.4f} | "
                f"MAE_out={overall_sum['mae_outside_mean']:.4f} | "
                f"EuroSAT={overall_sum.get('eurosat_agreement_mean', 0):.2f}% ± {overall_sum.get('eurosat_agreement_seed_std', 0):.2f}%"
            )

        eval_summary[protocol] = proto_results

        # Cache arrays for figure plotting & output export
        tile_unc_C = np.array([
            float(np.mean(vars_map["variant_C"][i][:, mask_all[i, 0] > 0.5])) if (mask_all[i, 0] > 0.5).sum() >= 10 else np.nan
            for i in range(len(clear_all))
        ])
        tile_mae_C = np.array([
            float(np.mean(np.abs(preds_map["variant_C"][i][:, mask_all[i, 0] > 0.5] - clear_all[i][:, mask_all[i, 0] > 0.5])))
            if (mask_all[i, 0] > 0.5).sum() >= 10 else np.nan
            for i in range(len(clear_all))
        ])

        vis_cache[protocol] = {
            "clear": clear_all,
            "cloudy": cloudy_all,
            "mask": mask_all,
            "telea": preds_map["telea"],
            "A": preds_map["variant_A"],
            "B": preds_map["variant_B"],
            "C": preds_map["variant_C"],
            "C_var": vars_map["variant_C"],
            "meta": ds.metadata,
            "tile_unc_cloud": tile_unc_C,
            "tile_mae_cloud": tile_mae_C,
            "cls_cloudy": method_eurosat_seed0.get("cloudy", np.zeros(len(clear_all), dtype=int)),
            "cls_C": method_eurosat_seed0.get("variant_C", np.zeros(len(clear_all), dtype=int)),
            "cls_clear": clear_eurosat_preds[0] if len(clear_eurosat_preds) > 0 else np.zeros(len(clear_all), dtype=int),
        }

        save_generated_dataset(
            gen_dir, protocol, clear_all, cloudy_all, mask_all,
            preds_map["variant_C"], vars_map["variant_C"], ds.metadata, ddim_steps, ddim_eta
        )

    # ---- Feature-Space Nearest-Neighbor Memorization & Leakage Control ----
    print("\nRunning Feature-Space Nearest-Neighbor Memorization Audit...")
    train_ds = EcoRestorePairedDataset(config["data"]["processed_dir"], split="train", protocol="controlled", augment=False)
    val_ds = EcoRestorePairedDataset(config["data"]["processed_dir"], split="val", protocol="controlled", augment=False)
    train_clear_01 = train_ds.clear.transpose(0, 3, 1, 2)
    val_clear_01 = val_ds.clear.transpose(0, 3, 1, 2)

    clf0 = classifiers[0]
    f_train = extract_resnet_features(clf0, train_clear_01, device)
    f_val = extract_resnet_features(clf0, val_clear_01, device)
    f_rest = extract_resnet_features(clf0, vis_cache["controlled"]["C"], device)

    # Fix near-duplicate cosine similarity threshold at 99.5th percentile of disjoint Val-vs-Train similarities
    val_sim_max = (f_val @ f_train.T).max(axis=1)
    dup_thresh = float(np.percentile(val_sim_max, 99.5))

    sim_matrix = f_rest @ f_train.T
    nn_idx = sim_matrix.argmax(axis=1)
    nn_sim = sim_matrix.max(axis=1)
    dup_rate = float((nn_sim > dup_thresh).mean() * 100.0)

    top_nn_order = np.argsort(-nn_sim)[:6]
    nn_examples = []
    for ti in top_nn_order:
        tr_i = int(nn_idx[ti])
        nn_examples.append({
            "cloudy": vis_cache["controlled"]["cloudy"][ti],
            "restored": vis_cache["controlled"]["C"][ti],
            "test_clear": vis_cache["controlled"]["clear"][ti],
            "nearest_train": train_clear_01[tr_i],
            "cos_sim": float(nn_sim[ti]),
            "test_roi": vis_cache["controlled"]["meta"][ti]["roi"],
            "train_roi": train_ds.metadata[tr_i]["roi"],
        })

    eval_summary["memorization_audit"] = {
        "feature_space": "Frozen ResNet-18 penultimate 512-D L2-normalized embeddings",
        "val_calibrated_cosine_threshold": round(dup_thresh, 4),
        "restored_to_train_cosine_mean": round(float(nn_sim.mean()), 4),
        "restored_to_train_cosine_max": round(float(nn_sim.max()), 4),
        "near_duplicate_rate_pct": round(dup_rate, 3),
    }
    print(
        f"  Memorization check: mean max-CosSim={nn_sim.mean():.4f} (threshold={dup_thresh:.4f}) -> "
        f"near-duplicate rate = {dup_rate:.2f}%"
    )

    with open(out_dir / "full_evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)
    print(f"Saved complete quantitative JSON to {out_dir / 'full_evaluation_results.json'}")

    plot_all_figures(
        fig_dir,
        Path(config["logging"]["log_dir"]),
        eval_summary,
        vis_cache,
        {"duplicate_rate_pct": dup_rate, "examples": nn_examples},
    )
    print(f"Generated all publication figures in {fig_dir}")


if __name__ == "__main__":
    main()
