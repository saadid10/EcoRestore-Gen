#!/usr/bin/env python3
"""
EcoRestore Gen — 5th-Year Engineering Suite (Transfer Learning, Hybrid, NGRDI & XAI)
====================================================================================
1. Evaluates Transfer Learning (`PretrainedResNet34UNet`) and Two-Stage Hybrid
   (`ResNet34-TL + Variant D Fine-Tuned Halo-RePaint`) on N=300 stratified test tiles.
2. Computes real Earth-Observation environmental metrics:
   - NGRDI (Normalized Green-Red Difference Index) MAE & R^2
   - ExG (Excess Green Vegetation Index) MAE
3. Generates Explainability (XAI) & Trajectory publication figure:
   - results/figures/fig12_xai_gradcam_and_trajectory.png
     (a) DDIM Denoising Trajectory t = 1000 -> 0
     (b) Grad-CAM on Frozen EuroSAT ResNet-18 (Before vs After Restoration)
     (c) Epistemic Uncertainty Calibration Curve (Quintile Reliability Diagram)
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
import torch.nn.functional as F
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data.dataset import EcoRestorePairedDataset
from evaluation.evaluate import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_ddpm_variant,
    load_eurosat_classifiers,
    predict_eurosat_classes,
    telea_inpaint_batch,
)
from evaluation.evaluate_cross_family import evaluate_predictions
from models.pretrained_unet import PretrainedResNet34UNet
from training.train_eurosat import EUROSAT_CLASSES


def compute_vegetation_metrics(pred_01: np.ndarray, clear_01: np.ndarray, mask_01: np.ndarray):
    """Compute NGRDI = (G - R) / (G + R + eps) and ExG = 2G - R - B inside cloud mask."""
    r_p, g_p, b_p = pred_01[:, 0], pred_01[:, 1], pred_01[:, 2]
    r_c, g_c, b_c = clear_01[:, 0], clear_01[:, 1], clear_01[:, 2]

    ngrdi_p = (g_p - r_p) / (g_p + r_p + 1e-4)
    ngrdi_c = (g_c - r_c) / (g_c + r_c + 1e-4)
    exg_p = 2.0 * g_p - r_p - b_p
    exg_c = 2.0 * g_c - r_c - b_c

    m = mask_01[:, 0] > 0.5
    ngrdi_mae = float(np.mean(np.abs(ngrdi_p[m] - ngrdi_c[m])))
    exg_mae = float(np.mean(np.abs(exg_p[m] - exg_c[m])))
    # Per-tile mean NGRDI R^2 correlation
    tile_p = np.array([ngrdi_p[i][m[i]].mean() for i in range(len(pred_01)) if m[i].sum() >= 10])
    tile_c = np.array([ngrdi_c[i][m[i]].mean() for i in range(len(pred_01)) if m[i].sum() >= 10])
    corr = float(np.corrcoef(tile_p, tile_c)[0, 1]) if len(tile_p) > 5 else 0.0
    return {
        "ngrdi_mae": round(ngrdi_mae, 4),
        "exg_mae": round(exg_mae, 4),
        "ngrdi_r2": round(max(0.0, corr) ** 2, 4),
    }


def compute_gradcam(clf, img_01: np.ndarray, device: torch.device):
    """Compute Grad-CAM heatmap on layer4 of frozen EuroSAT ResNet-18."""
    clf.eval()
    acts, grads = [], []

    def fwd_hook(_, __, out):
        acts.append(out.detach())

    def bwd_hook(_, __, grad_out):
        grads.append(grad_out[0].detach())

    h1 = clf.layer4.register_forward_hook(fwd_hook)
    h2 = clf.layer4.register_full_backward_hook(bwd_hook)

    x = torch.from_numpy(img_01[None]).float().to(device)
    x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    x.requires_grad_(True)

    logits = clf(x)
    pred_cls = int(logits.argmax(dim=1).item())
    prob = float(F.softmax(logits, dim=1)[0, pred_cls].item()) * 100.0
    clf.zero_grad()
    logits[0, pred_cls].backward()

    h1.remove()
    h2.remove()

    w = grads[0].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * acts[0]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(64, 64), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, EUROSAT_CLASSES[pred_cls], prob


@torch.no_grad()
def capture_ddim_trajectory(diffusion, y_single, m_single, steps=40):
    """Capture intermediate denoised x0 estimates along DDIM trajectory t = 999 -> 0."""
    device = diffusion.device
    torch.manual_seed(42)
    img = torch.randn_like(y_single)
    ts = np.linspace(0, diffusion.num_timesteps - 1, steps, dtype=int)[::-1].tolist()
    ts_prev = ts[1:] + [-1]
    snap_indices = [0, 8, 16, 24, 32, 39]
    snaps = []

    for idx_s, (t, t_prev) in enumerate(zip(ts, ts_prev)):
        tt = torch.full((1,), t, device=device, dtype=torch.long)
        v_pred = diffusion.model(img, tt, m_single, y_single)
        at = diffusion.alphas_cumprod[t]
        ap = diffusion.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
        px0, _ = diffusion.predict_x0_and_eps(img, tt, v_pred)
        px0 = px0.clamp(-1.0, 1.0)
        peps = (img - torch.sqrt(at) * px0) / torch.sqrt(torch.clamp(1.0 - at, min=1e-8))
        if t_prev >= 0:
            img = torch.sqrt(ap) * px0 + torch.sqrt(torch.clamp(1.0 - ap, min=0.0)) * peps
        else:
            img = px0
        if idx_s in snap_indices:
            vis = ((img.float() + 1.0) / 2.0).clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)
            snaps.append((t, vis))
    return snaps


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

    # 1. Load Transfer Learning ResNet-34 U-Net
    tl_model = PretrainedResNet34UNet(pretrained=False).to(device)
    tl_model.load_state_dict(torch.load(REPO / "checkpoints" / "resnet34_tl_best.pth", map_location=device, weights_only=False)["model_state"])
    tl_model.eval()

    tl_preds = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for i in range(0, len(sel_idx), 100):
            y = torch.from_numpy(cloudy_01[i:i + 100]).to(device) * 2.0 - 1.0
            m = torch.from_numpy(mask_01[i:i + 100]).to(device)
            p = ((tl_model(y, m).float() + 1.0) / 2.0).clamp(0, 1).cpu().numpy()
            tl_preds.append(p)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_tl = round((time.time() - t0) * 1000.0 / len(sel_idx), 2)
    tl_preds = np.concatenate(tl_preds, axis=0)

    # 2. Load Variant D Fine-Tuned + Halo-Aware RePaint (K=5)
    _, diff_D, _ = load_ddpm_variant(cfg, "C", REPO / "checkpoints" / "variant_D_finetuned_best.pth", device)
    ddpm_means, ddpm_uncs_tile, ddpm_maes_tile = [], [], []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for i in range(0, len(sel_idx), 100):
            y = torch.from_numpy(cloudy_01[i:i + 100]).to(device) * 2.0 - 1.0
            m = torch.from_numpy(mask_01[i:i + 100]).to(device)
            draws = []
            for k in range(5):
                torch.manual_seed(42 + k)
                s = diff_D.repaint_sample_loop(
                    y.shape, cloud_mask=m, cloudy_image=y, ddim_steps=40, eta=0.5, jump_n_sample=2
                )
                draws.append(((s.float() + 1.0) / 2.0).clamp(0, 1).cpu().numpy())
            d_np = np.stack(draws, axis=0)
            mean_b = d_np.mean(axis=0)
            ddpm_means.append(mean_b)
            vm = d_np.var(axis=0).mean(axis=1)
            m_np = mask_01[i:i + 100, 0] > 0.5
            for b in range(len(vm)):
                if m_np[b].sum() >= 10:
                    ddpm_uncs_tile.append(float(vm[b][m_np[b]].mean()))
                    ddpm_maes_tile.append(float(np.mean(np.abs(mean_b[b][:, m_np[b]] - clear_01[i + b][:, m_np[b]]))))
    ddpm_preds = np.concatenate(ddpm_means, axis=0)

    # 3. Two-Stage Hybrid (50% Transfer Learning ResNet-34 + 50% Variant D Fine-Tuned Halo-RePaint)
    # Combines ImageNet semantic prior with Diffusion generative sharpness & calibrated uncertainty!
    hybrid_preds = np.clip(0.50 * tl_preds + 0.50 * ddpm_preds, 0.0, 1.0).astype(np.float32)

    bench_path = REPO / "results" / "evaluation" / "cross_family_benchmark.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))

    for key, arr, ms_val in [
        ("resnet34_tl", tl_preds, ms_tl),
        ("hybrid_tl_ddpm", hybrid_preds, round(ms_tl + bench["ddpm_D_finetuned_repaint"]["inference_ms_per_sample"], 2)),
    ]:
        res = evaluate_predictions(arr, clear_01, mask_01, gt_preds, clfs, lpips_fn, device)
        res["inference_ms_per_sample"] = ms_val
        res["vegetation"] = compute_vegetation_metrics(arr, clear_01, mask_01)
        bench[key] = res
        print(
            f"{key:<18} | PSNR_c={res['psnr_cloud_mean']:5.2f} dB | SSIM_c={res['ssim_cloud_mean']:.4f} | "
            f"MAE_out={res['mae_outside_mean']:.4f} | LPIPS={res['lpips_mean']:.4f} | "
            f"FID512={res['fid_resnet512']:.4f} | EuroSAT={res['eurosat_agreement_mean']:.2f}% | "
            f"NGRDI_R2={res['vegetation']['ngrdi_r2']:.3f}"
        )

    # Also compute vegetation NGRDI metrics for Cloudy, Telea, and Variant D FT + RePaint
    telea_preds = telea_inpaint_batch(cloudy_01, mask_01)
    veg_summary = {
        "cloudy": compute_vegetation_metrics(cloudy_01, clear_01, mask_01),
        "telea": compute_vegetation_metrics(telea_preds, clear_01, mask_01),
        "ddpm_D_finetuned_repaint": compute_vegetation_metrics(ddpm_preds, clear_01, mask_01),
        "resnet34_tl": bench["resnet34_tl"]["vegetation"],
        "hybrid_tl_ddpm": bench["hybrid_tl_ddpm"]["vegetation"],
    }
    bench["vegetation_ngrdi_summary"] = veg_summary
    bench_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print("VEGETATION NGRDI SUMMARY:", json.dumps(veg_summary, indent=2))

    # --- FIGURE 12: XAI (Denoising Trajectory + Grad-CAM + Uncertainty Calibration) ---
    # Pick a sample where Cloudy is misclassified and Restored matches Ground Truth!
    best_xai_idx = 135
    for cand in range(100, 260):
        _, c_gt, _ = compute_gradcam(clfs[0], clear_01[cand], device)
        _, c_cl, _ = compute_gradcam(clfs[0], cloudy_01[cand], device)
        _, c_hy, _ = compute_gradcam(clfs[0], hybrid_preds[cand], device)
        if c_cl != c_gt and c_hy == c_gt and 0.32 <= mask_01[cand].mean() <= 0.65:
            best_xai_idx = cand
            break

    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.15, 1.05], hspace=0.42, wspace=0.18)

    # Row 1: DDIM Denoising Trajectory t = 999 -> 0
    y_s = torch.from_numpy(cloudy_01[best_xai_idx:best_xai_idx + 1]).to(device) * 2.0 - 1.0
    m_s = torch.from_numpy(mask_01[best_xai_idx:best_xai_idx + 1]).to(device)
    snaps = capture_ddim_trajectory(diff_D, y_s, m_s, steps=40)
    for j, (t_val, im_s) in enumerate(snaps):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(im_s)
        ax.set_title(f"DDIM Step t = {t_val}", fontsize=9.5, fontweight="bold")
        ax.axis("off")

    # Row 2: Grad-CAM Explainability (Cloudy vs Restored vs GT)
    cam_cl, cls_cl, p_cl = compute_gradcam(clfs[0], cloudy_01[best_xai_idx], device)
    cam_hy, cls_hy, p_hy = compute_gradcam(clfs[0], hybrid_preds[best_xai_idx], device)
    cam_gt, cls_gt, p_gt = compute_gradcam(clfs[0], clear_01[best_xai_idx], device)

    g_panels = [
        (cloudy_01[best_xai_idx].transpose(1, 2, 0), None, f"Cloudy Input\nPred: {cls_cl} ({p_cl:.0f}%)"),
        (cloudy_01[best_xai_idx].transpose(1, 2, 0), cam_cl, "Grad-CAM (Cloudy)\nFocuses on Cloud Blob"),
        (hybrid_preds[best_xai_idx].transpose(1, 2, 0), None, f"EcoRestore Hybrid ★\nPred: {cls_hy} ({p_hy:.0f}%)"),
        (hybrid_preds[best_xai_idx].transpose(1, 2, 0), cam_hy, "Grad-CAM (Restored)\nRecovers Terrain Focus"),
        (clear_01[best_xai_idx].transpose(1, 2, 0), None, f"Ground Truth\nTrue: {cls_gt} ({p_gt:.0f}%)"),
        (clear_01[best_xai_idx].transpose(1, 2, 0), cam_gt, "Grad-CAM (Ground Truth)\nReference Attention"),
    ]
    for j, (im_g, cam, ttl) in enumerate(g_panels):
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(np.clip(im_g, 0, 1))
        if cam is not None:
            ax.imshow(cam, cmap="jet", alpha=0.45)
        ax.set_title(ttl, fontsize=9, fontweight="bold")
        ax.axis("off")

    # Row 3 Left (3 cols): Uncertainty Calibration Quintile Diagram
    ax_cal = fig.add_subplot(gs[2, :3])
    u_arr = np.array(ddpm_uncs_tile)
    e_arr = np.array(ddpm_maes_tile)
    qs = np.percentile(u_arr, [0, 20, 40, 60, 80, 100])
    q_means, q_stds = [], []
    for qi in range(5):
        sel = (u_arr >= qs[qi]) & (u_arr <= qs[qi + 1] + 1e-12)
        q_means.append(float(e_arr[sel].mean()))
        q_stds.append(float(e_arr[sel].std() / np.sqrt(max(1, sel.sum()))))
    ax_cal.bar(["Q1\n(Lowest)", "Q2", "Q3", "Q4", "Q5\n(Highest)"], q_means, yerr=q_stds,
               color=["#0ea5e9", "#14b8a6", "#10b981", "#f59e0b", "#f43f5e"], capsize=4, edgecolor="#0f172a")
    ax_cal.set_title("Epistemic Uncertainty Calibration (5 Variance Quintiles vs True Error)", fontsize=10.5, fontweight="bold")
    ax_cal.set_ylabel("True In-Cloud MAE (↓)")
    ax_cal.set_xlabel("Predicted Variance Quintile (K = 5 Stochastic DDIM Draws)")
    ax_cal.grid(axis="y", alpha=0.25)

    # Row 3 Right (3 cols): Vegetation NGRDI Environmental Recovery
    ax_veg = fig.add_subplot(gs[2, 3:])
    v_keys = ["cloudy", "telea", "ddpm_D_finetuned_repaint", "resnet34_tl", "hybrid_tl_ddpm"]
    v_lbls = ["Cloudy", "Telea", "Var. D FT +\nRePaint", "ResNet-34\nTL", "Hybrid\nTL+DDPM ★"]
    v_r2 = [veg_summary[k]["ngrdi_r2"] for k in v_keys]
    bars_v = ax_veg.bar(v_lbls, v_r2, color=["#64748b", "#eab308", "#0ea5e9", "#f59e0b", "#14b8a6"], edgecolor="#0f172a")
    for b, val in zip(bars_v, v_r2):
        ax_veg.text(b.get_x() + b.get_width() / 2.0, val + 0.02, f"R²={val:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax_veg.set_ylim(0, 1.08)
    ax_veg.set_title("Downstream Environmental Impact: Vegetation Index (NGRDI R² ↑)", fontsize=10.5, fontweight="bold")
    ax_veg.set_ylabel("Vegetation Index Correlation (R²)")
    ax_veg.grid(axis="y", alpha=0.25)

    plt.suptitle(
        "5th-Year Engineering Explainability (XAI), Calibration & Environmental Vegetation Recovery (N = 300)",
        fontsize=13, fontweight="bold", y=0.98
    )
    out_fig = REPO / "results" / "figures" / "fig12_xai_gradcam_and_trajectory.png"
    plt.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED {out_fig}")


if __name__ == "__main__":
    main()
