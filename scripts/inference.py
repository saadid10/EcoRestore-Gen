#!/usr/bin/env python3
"""
EcoRestore Gen — Standalone Inference & Uncertainty Map Script
==============================================================
Restores a cloudy 64x64 Sentinel-2 RGB patch using a trained EcoRestore Gen checkpoint
(Variant A, B, or C) with accelerated DDIM sampling and multi-sample uncertainty estimation.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.evaluate import load_ddpm_variant
from scripts.prepare_paired_dataset import REFLECTANCE_CLIP_MAX, detect_cloud_mask_rgb


def main():
    parser = argparse.ArgumentParser(description="Run EcoRestore Gen cloud removal inference")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/variant_C_best.pth")
    parser.add_argument("--variant", type=str, choices=["A", "B", "C"], default="C")
    parser.add_argument("--input", type=str, required=True, help="Path to input 64x64 RGB PNG or NPZ")
    parser.add_argument("--output-dir", type=str, default="./results/inference_demo")
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--num-samples", type=int, default=5)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, diffusion, step = load_ddpm_variant(config, args.variant, Path(args.checkpoint), device)
    print(f"Loaded Variant {args.variant} (step {step}) on {device}")

    in_path = Path(args.input)
    if in_path.suffix.lower() == ".npz":
        d = np.load(in_path)
        cloudy_01 = d["cloudy"]
        if cloudy_01.shape[0] == 3:
            cloudy_01 = cloudy_01.transpose(1, 2, 0)
        mask_2d = d["mask"][0] if d["mask"].ndim == 3 else d["mask"]
    else:
        im = Image.open(in_path).convert("RGB").resize((64, 64))
        cloudy_01 = np.asarray(im, dtype=np.float32) / 255.0
        mask_2d, _ = detect_cloud_mask_rgb(cloudy_01 * REFLECTANCE_CLIP_MAX)

    cloudy_t = (torch.from_numpy(cloudy_01).permute(2, 0, 1).unsqueeze(0).float() * 2.0 - 1.0).to(device)
    mask_t = torch.from_numpy(mask_2d).unsqueeze(0).unsqueeze(0).float().to(device)

    samples = []
    with torch.no_grad():
        for _ in range(args.num_samples):
            s = diffusion.ddim_sample_loop(
                cloudy_t.shape,
                cloud_mask=mask_t if args.variant in ("B", "C") else None,
                cloudy_image=cloudy_t,
                ddim_steps=args.ddim_steps,
                eta=0.5 if args.num_samples > 1 else 0.0,
                progress=False,
            )
            samples.append(((s + 1.0) / 2.0).clamp(0.0, 1.0))

    stacked = torch.stack(samples, dim=0)
    mean_rest = stacked.mean(dim=0)[0].cpu().numpy().transpose(1, 2, 0)
    var_rest = stacked.var(dim=0)[0].cpu().numpy().mean(axis=0)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(mean_rest * 255.0, 0, 255).astype(np.uint8)).save(out_dir / f"{in_path.stem}_restored.png")
    np.save(out_dir / f"{in_path.stem}_uncertainty_var.npy", var_rest)
    print(f"Saved restored image and uncertainty map to {out_dir}")


if __name__ == "__main__":
    main()
