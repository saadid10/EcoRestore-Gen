#!/usr/bin/env python3
"""
EcoRestore Gen — Cross-Family Generative Benchmark & Figure Generator
=====================================================================
Compares 6 distinct restoration paradigms on the exact same N=300 stratified
test tiles (100 per cloud coverage bin across the 5 held-out test ROIs):

  1. Cloudy Input (Degraded Baseline)
  2. Telea (Classical PDE Fast-Marching Inpainting, 2004)
  3. UNet-L1 (Deterministic Feed-Forward Regression CNN, 4.34M)
  4. Pix2Pix cGAN (Conditional U-Net + Spectral PatchGAN, Isola et al. CVPR 2017)
  5. DDPM Variant C (Conditional v-Prediction Diffusion + Mask + L_pres, 4.70M)
  6. DDPM + RePaint (Lugmayr et al. CVPR 2022 Harmonized Diffusion, 0.0000 MAE_out)

Computes:
  - In-Cloud PSNR (dB) & Full-Tile PSNR (dB) with 95% Bootstrap CIs
  - In-Cloud 2D Masked SSIM
  - Outside-Cloud Preservation Error (MAE_out)
  - Perceptual LPIPS (AlexNet)
  - Feature-Space Fréchet Distance (FID-512 on frozen EuroSAT ResNet-18 embeddings)
  - Frozen 3-Seed EuroSAT Land-Cover Top-1 Agreement (%)
  - GPU Inference Latency (ms / tile)

Also generates:
  - results/figures/fig9_cross_family_benchmark.png
  - results/figures/fig10_repaint_and_256x256_scene.png
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import lpips
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import EcoRestorePairedDataset
from evaluation.evaluate import (
    compute_tile_metrics,
    extract_resnet_features,
    load_ddpm_variant,
    load_eurosat_classifiers,
    predict_eurosat_classes,
    summarize_records,
    telea_inpaint_batch,
)
from models.baselines import ConditionalGeneratorUNet
from scripts.large_scene_stitching import (
    load_authentic_256_test_scene,
    restore_large_scene_sliding_window,
)


def compute_frechet_distance_512(feats_real: np.ndarray, feats_gen: np.ndarray) -> float:
    """Compute Fréchet Distance (FID-512) between real and restored feature distributions."""
    mu1, sigma1 = feats_real.mean(axis=0), np.cov(feats_real, rowvar=False)
    mu2, sigma2 = feats_gen.mean(axis=0), np.cov(feats_gen, rowvar=False)
    eps = 1e-6 * np.eye(sigma1.shape[0])
    covmean, _ = scipy.linalg.sqrtm((sigma1 + eps) @ (sigma2 + eps), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    fd = float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(0.0, fd)


def evaluate_predictions(
    preds_01: np.ndarray,
    clear_01: np.ndarray,
    mask_01: np.ndarray,
    gt_eurosat_preds: List[np.ndarray],
    classifiers,
    lpips_fn,
    device: torch.device,
    unc_arr: np.ndarray = None,
) -> Dict:
    n = len(preds_01)
    # LPIPS in batches
    lpips_vals = []
    with torch.no_grad():
        for i in range(0, n, 64):
            p_t = torch.from_numpy(preds_01[i:i + 64]).float().to(device) * 2.0 - 1.0
            c_t = torch.from_numpy(clear_01[i:i + 64]).float().to(device) * 2.0 - 1.0
            lp = lpips_fn(p_t, c_t).view(-1).cpu().numpy()
            lpips_vals.append(lp)
    lpips_all = np.concatenate(lpips_vals)

    # EuroSAT predictions
    pred_classes = []
    for i in range(0, n, 100):
        b = torch.from_numpy(preds_01[i:i + 100]).float()
        pred_classes.append(predict_eurosat_classes(classifiers, b, device))
    # Transpose list of batches -> list per seed of (N,)
    num_seeds = len(classifiers)
    seed_preds = [np.concatenate([ pc[s] for pc in pred_classes ]) for s in range(num_seeds)]

    records = []
    for i in range(n):
        pc, sc, pf, sf, mo = compute_tile_metrics(preds_01[i], clear_01[i], mask_01[i])
        cloud = mask_01[i, 0] > 0.5
        mae_c = float(np.mean(np.abs(preds_01[i][:, cloud] - clear_01[i][:, cloud]))) if cloud.sum() >= 10 else float("nan")
        rec = {
            "psnr_cloud": pc,
            "ssim_cloud": sc,
            "psnr_full": pf,
            "ssim_full": sf,
            "mae_outside": mo,
            "mae_cloud": mae_c,
            "lpips": float(lpips_all[i]),
            "eurosat_agree_seeds": [int(seed_preds[s][i] == gt_eurosat_preds[s][i]) for s in range(num_seeds)],
        }
        if unc_arr is not None:
            rec["uncertainty"] = float(unc_arr[i])
        records.append(rec)

    summary = summarize_records(records, num_seeds)
    # Add FID-512 in frozen ResNet-18 feature space
    feats_real = extract_resnet_features(classifiers[0], clear_01, device)
    feats_gen = extract_resnet_features(classifiers[0], preds_01, device)
    summary["fid_resnet512"] = round(compute_frechet_distance_512(feats_real, feats_gen), 4)
    return summary


def main():
    repo = Path(__file__).parent.parent
    with open(repo / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running Cross-Family Generative Benchmark on {device} ===")

    # Load stratified N=300 Controlled Test Set (100 per bin: <30%, 30-60%, >60%)
    ds = EcoRestorePairedDataset(str(repo / "data" / "processed_64"), split="test", protocol="controlled", augment=False)
    bins = {"lt30": [], "30_60": [], "gt60": []}
    for i, m in enumerate(ds.metadata):
        c = m["cloud_coverage"]
        b = "lt30" if c < 0.30 else ("30_60" if c <= 0.60 else "gt60")
        if len(bins[b]) < 100:
            bins[b].append(i)
    sel_idx = bins["lt30"] + bins["30_60"] + bins["gt60"]
    print(f"Selected {len(sel_idx)} stratified test tiles (100/bin).")

    clear_01 = ds.clear[sel_idx].transpose(0, 3, 1, 2).astype(np.float32)   # (300, 3, 64, 64)
    cloudy_01 = ds.cloudy[sel_idx].transpose(0, 3, 1, 2).astype(np.float32)
    mask_01 = ds.mask[sel_idx][:, None, :, :].astype(np.float32)

    # Load frozen 3-seed EuroSAT classifiers & LPIPS
    ckpt_paths = [str(repo / "checkpoints" / f"eurosat_seed{s}.pth") for s in [42, 123, 456]]
    classifiers = load_eurosat_classifiers(ckpt_paths, device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    gt_eurosat = []
    for i in range(0, len(clear_01), 100):
        gt_eurosat.append(predict_eurosat_classes(classifiers, torch.from_numpy(clear_01[i:i + 100]).float(), device))
    gt_eurosat_preds = [np.concatenate([g[s] for g in gt_eurosat]) for s in range(len(classifiers))]

    all_preds = {}
    timings_ms = {}

    # 1. Cloudy
    all_preds["cloudy"] = cloudy_01
    timings_ms["cloudy"] = 0.0

    # 2. Telea
    t0 = time.time()
    all_preds["telea"] = telea_inpaint_batch(cloudy_01, mask_01)
    timings_ms["telea"] = round((time.time() - t0) * 1000.0 / len(sel_idx), 2)

    # 3. UNet-L1
    unet = ConditionalGeneratorUNet(base_channels=32, channel_mult=[1, 2, 4, 4], num_res_blocks=1).to(device)
    unet.load_state_dict(torch.load(repo / "checkpoints" / "unet_l1_best.pth", map_location=device, weights_only=False)["model_state"])
    unet.eval()
    unet_out = []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(sel_idx), 100):
            y = torch.from_numpy(cloudy_01[i:i + 100]).to(device) * 2.0 - 1.0
            m = torch.from_numpy(mask_01[i:i + 100]).to(device)
            p = ((unet(y, m) + 1.0) / 2.0).clamp(0, 1).cpu().numpy()
            unet_out.append(p)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    timings_ms["unet_l1"] = round((time.time() - t0) * 1000.0 / len(sel_idx), 2)
    all_preds["unet_l1"] = np.concatenate(unet_out, axis=0)

    # 4. Pix2Pix cGAN
    gan = ConditionalGeneratorUNet(base_channels=32, channel_mult=[1, 2, 4, 4], num_res_blocks=1).to(device)
    gan.load_state_dict(torch.load(repo / "checkpoints" / "pix2pix_cgan_best.pth", map_location=device, weights_only=False)["model_state"])
    gan.eval()
    gan_out = []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(sel_idx), 100):
            y = torch.from_numpy(cloudy_01[i:i + 100]).to(device) * 2.0 - 1.0
            m = torch.from_numpy(mask_01[i:i + 100]).to(device)
            p = ((gan(y, m) + 1.0) / 2.0).clamp(0, 1).cpu().numpy()
            gan_out.append(p)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    timings_ms["pix2pix_cgan"] = round((time.time() - t0) * 1000.0 / len(sel_idx), 2)
    all_preds["pix2pix_cgan"] = np.concatenate(gan_out, axis=0)

    # 5. DDPM Variant C & 6. DDPM + RePaint (K=5 stochastic draws each)
    _, diffusion, _ = load_ddpm_variant(cfg, "C", repo / "checkpoints" / "variant_C_best.pth", device)

    for mode_key, use_repaint in [("ddpm_C", False), ("ddpm_repaint", True)]:
        print(f"Sampling {mode_key} (K=5 draws, DDIM-40)...")
        batch_means = []
        batch_uncs = []
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            for i in range(0, len(sel_idx), 100):
                y = torch.from_numpy(cloudy_01[i:i + 100]).to(device) * 2.0 - 1.0
                m = torch.from_numpy(mask_01[i:i + 100]).to(device)
                draws = []
                for k in range(5):
                    torch.manual_seed(42 + k)
                    if use_repaint:
                        s = diffusion.repaint_sample_loop(
                            y.shape, cloud_mask=m, cloudy_image=y, ddim_steps=40, eta=0.5, jump_n_sample=2
                        )
                    else:
                        s = diffusion.ddim_sample_loop(
                            y.shape, cloud_mask=m, cloudy_image=y, ddim_steps=40, eta=0.5
                        )
                    draws.append(((s.float() + 1.0) / 2.0).clamp(0.0, 1.0).cpu().numpy())
                draws_np = np.stack(draws, axis=0)  # (5, B, 3, 64, 64)
                batch_means.append(draws_np.mean(axis=0))
                # Mean in-cloud variance per tile: var(axis=0) is (B, 3, 64, 64) -> mean(axis=1) is (B, 64, 64)
                var_map = draws_np.var(axis=0).mean(axis=1)  # (B, 64, 64)
                m_np = mask_01[i:i + 100, 0] > 0.5
                u_tile = [float(var_map[b][m_np[b]].mean()) if m_np[b].sum() >= 5 else 0.0 for b in range(len(var_map))]
                batch_uncs.extend(u_tile)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        # Latency per single sample draw
        timings_ms[mode_key] = round((time.time() - t0) * 1000.0 / (len(sel_idx) * 5), 2)
        all_preds[mode_key] = np.concatenate(batch_means, axis=0)
        all_preds[f"{mode_key}_unc"] = np.array(batch_uncs)

    # Compute metrics for all 6 methods
    results = {}
    for key in ["cloudy", "telea", "unet_l1", "pix2pix_cgan", "ddpm_C", "ddpm_repaint"]:
        unc = all_preds.get(f"{key}_unc", None)
        res = evaluate_predictions(all_preds[key], clear_01, mask_01, gt_eurosat_preds, classifiers, lpips_fn, device, unc)
        res["inference_ms_per_sample"] = timings_ms[key]
        results[key] = res
        print(
            f"{key:<14} | PSNR_c={res['psnr_cloud_mean']:5.2f} dB | PSNR_full={res['psnr_full_mean']:5.2f} dB | "
            f"SSIM_c={res['ssim_cloud_mean']:.4f} | MAE_out={res['mae_outside_mean']:.4f} | "
            f"LPIPS={res['lpips_mean']:.4f} | FID512={res['fid_resnet512']:.3f} | EuroSAT={res['eurosat_agreement_mean']:.2f}%"
        )

    out_json = repo / "results" / "evaluation" / "cross_family_benchmark.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved benchmark JSON: {out_json}")

    # --- FIGURE 9: Cross-Family Qualitative + Quantitative Benchmark ---
    fig_dir = repo / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Pick 4 diverse test scenes across moderate & heavy clouds
    vis_indices = [105, 142, 212, 258]
    cols = [
        ("cloudy", "Cloudy Input"),
        ("telea", "Telea (2004)\nPDE Classic"),
        ("unet_l1", "UNet-L1\n(CNN Reg.)"),
        ("pix2pix_cgan", "Pix2Pix cGAN\n(PatchGAN)"),
        ("ddpm_C", "DDPM Var. C\n(v-Prediction)"),
        ("ddpm_repaint", "Halo-RePaint ★\n(Lowest MAE_out)"),
        ("clear", "Ground Truth\n(Sentinel-2)"),
    ]
    fig, axes = plt.subplots(len(vis_indices), len(cols), figsize=(15.5, 9.0))
    for r_i, idx in enumerate(vis_indices):
        cov_pct = mask_01[idx].mean() * 100.0
        for c_i, (k, title) in enumerate(cols):
            ax = axes[r_i, c_i]
            img = clear_01[idx] if k == "clear" else all_preds[k][idx]
            ax.imshow(np.clip(img.transpose(1, 2, 0), 0, 1))
            if r_i == 0:
                ax.set_title(title, fontsize=10, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"Test #{idx}\n({cov_pct:.0f}% cloud)", fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    plt.suptitle(
        "Cross-Family Generative Benchmark: Classical PDE vs. Deterministic CNN vs. Conditional GAN vs. Diffusion + RePaint",
        fontsize=12.5, fontweight="bold", y=0.99
    )
    plt.tight_layout()
    plt.savefig(fig_dir / "fig9_cross_family_benchmark.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig9_cross_family_benchmark.png")

    # --- FIGURE 10: Authentic 256x256 Large-Scene Sentinel-2 Restoration (2.56 km x 2.56 km) ---
    archive_zip = repo.parent / "archive (2).zip"
    scene = load_authentic_256_test_scene(archive_zip)
    if scene is not None:
        print(f"Restoring authentic 256x256 test scene ({scene['roi']}, cov={scene['cloud_coverage']*100:.1f}%)...")
        t_s0 = time.time()
        rest_256, unc_256 = restore_large_scene_sliding_window(
            diffusion,
            scene["cloudy_01"],
            scene["mask_01"],
            patch_size=64,
            stride=32,
            ddim_steps=40,
            eta=0.5,
            num_draws=3,
            use_repaint=True,
            device=device,
        )
        dt_256 = time.time() - t_s0
        m_bool = scene["mask_01"][0] > 0.5
        mse_256 = float(np.mean((rest_256[:, m_bool] - scene["clear_01"][:, m_bool]) ** 2))
        psnr_256 = 10.0 * np.log10(1.0 / max(mse_256, 1e-10))
        mae_out_256 = float(np.mean(np.abs(rest_256[:, ~m_bool] - scene["cloudy_01"][:, ~m_bool])))

        fig2, ax2 = plt.subplots(1, 5, figsize=(17, 3.8))
        panels = [
            (scene["cloudy_01"].transpose(1, 2, 0), f"256×256 Cloudy Scene\n({scene['roi']} · {scene['cloud_coverage']*100:.1f}% Clouds)", None),
            (scene["mask_01"][0], "Detected Cloud Mask M\n(2.56 km × 2.56 km Swath)", "gray"),
            (rest_256.transpose(1, 2, 0), f"DDPM + RePaint Stitched\n(PSNR: {psnr_256:.2f} dB · MAE_out: {mae_out_256:.4f})", None),
            (unc_256, f"256×256 Uncertainty Map\n(Hann Sliding-Window, {dt_256:.1f}s)", "inferno"),
            (scene["clear_01"].transpose(1, 2, 0), "256×256 Ground Truth\n(Sentinel-2 10 m/px)", None),
        ]
        for ax, (im, ttl, cm) in zip(ax2, panels):
            ax.imshow(np.clip(im, 0, 1) if cm is None else im, cmap=cm)
            ax.set_title(ttl, fontsize=10, fontweight="bold")
            ax.axis("off")
        plt.suptitle(
            "Multi-Scale Extension: Seamless 256×256 (2.56 km × 2.56 km) Sentinel-2 Cloud Removal via Hann-Blended RePaint Diffusion",
            fontsize=12, fontweight="bold", y=1.02
        )
        plt.tight_layout()
        plt.savefig(fig_dir / "fig10_repaint_and_256x256_scene.png", dpi=200, bbox_inches="tight")
        plt.close(fig2)
        np.savez_compressed(
            repo / "results" / "evaluation" / "scene_256x256_demo.npz",
            cloudy=scene["cloudy_01"],
            clear=scene["clear_01"],
            mask=scene["mask_01"],
            restored=rest_256,
            uncertainty=unc_256,
            roi=scene["roi"],
        )
        print(f"Saved fig10_repaint_and_256x256_scene.png (256x256 PSNR={psnr_256:.2f} dB in {dt_256:.2f}s)")


if __name__ == "__main__":
    main()
