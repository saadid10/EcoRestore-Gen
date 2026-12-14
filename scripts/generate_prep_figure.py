#!/usr/bin/env python3
"""
Generate visual capture of the Data Preparation Pipeline (Before vs After)
as requested in the professor's experimentation rubric:
Raw 128x128 DN/10000 (dark) -> Clipped [0, 3200] DN -> Spectral Cloud Mask -> Native 64x64 Crop (No Resize!).
"""

import io
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from prepare_paired_dataset import detect_cloud_mask_rgb, scale_reflectance_rgb


def main():
    zip_path = Path(r"c:\Users\saaad\Desktop\PROJET IA VISUEL\archive (2).zip")
    fig_dir = Path(r"c:\Users\saaad\Desktop\PROJET IA VISUEL\projet-eco-recon\results\figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        meta = json.loads(zf.read("processed/processed/test/test_metadata.json").decode("utf-8"))
        clear_map, cloudy_map = {}, {}
        for idx, m in enumerate(meta):
            st = m["source_tile"].replace("\\", "/")
            fn = st.split("/")[-1]
            key = (m["roi"], fn.split("_p")[-1], m["x"], m["y"])
            if "_cloudy_" in st:
                cloudy_map[key] = idx
            else:
                clear_map[key] = idx

        # Find a visually clear example with ~25-45% clouds in quadrant (0,0)
        chosen_pair = None
        for k in sorted(set(clear_map.keys()) & set(cloudy_map.keys())):
            rc = np.load(io.BytesIO(zf.read(f"processed/processed/test/test_{clear_map[k]:06d}.npz")))["image"]
            rd = np.load(io.BytesIO(zf.read(f"processed/processed/test/test_{cloudy_map[k]:06d}.npz")))["image"]
            m_c, _ = detect_cloud_mask_rgb(rc)
            m_d, _ = detect_cloud_mask_rgb(rd)
            q_cov = m_d[:64, :64].mean()
            if m_c.mean() < 0.01 and 0.28 <= q_cov <= 0.48 and rc[:64, :64].std() > 0.025:
                chosen_pair = (k, rc, rd, m_d)
                break

    key, raw_clear_128, raw_cloudy_128, mask_128 = chosen_pair
    scaled_cloudy_128 = scale_reflectance_rgb(raw_cloudy_128)
    scaled_clear_128 = scale_reflectance_rgb(raw_clear_128)

    crop_cloudy_64 = scaled_cloudy_128[:64, :64]
    crop_mask_64 = mask_128[:64, :64]
    crop_clear_64 = scaled_clear_128[:64, :64]

    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.8))

    # 1. Raw unclipped DN/10000
    axes[0].imshow(np.clip(raw_cloudy_128, 0, 1))
    axes[0].set_title(
        "① Brut Sentinel-2 TOA\nShape: (128×128×3) | [0, 10000] DN\n(Sombre : 99% sol < 3000 DN)",
        fontsize=9, fontweight="bold"
    )

    # 2. Clipped & Scaled [0, 3200] DN + Quadrant box
    axes[1].imshow(np.clip(scaled_cloudy_128, 0, 1))
    rect = Rectangle((0, 0), 63, 63, linewidth=2.2, edgecolor="#00ff66", facecolor="none", linestyle="--")
    axes[1].add_patch(rect)
    axes[1].set_title(
        "② Écrêtage [0, 3200] DN → [0, 1]\nAligné EuroSAT + Recadrage 64×64\n(ZÉRO Resize : 10 m/px préservé !)",
        fontsize=9, fontweight="bold", color="#1b5e20"
    )

    # 3. Cloud mask detection
    overlay = crop_cloudy_64.copy()
    tint = np.zeros_like(overlay); tint[:, :, 0] = 1.0; tint[:, :, 1] = 0.15
    overlay = np.where(crop_mask_64[:, :, None] > 0, 0.6 * overlay + 0.4 * tint, overlay)
    axes[2].imshow(np.clip(overlay, 0, 1))
    axes[2].set_title(
        f"③ Détecteur Spectral RGB (τ=0.20)\nCrop Nuageux (64×64×3)\nCouverture détectée : {crop_mask_64.mean()*100:.1f}%",
        fontsize=9, fontweight="bold"
    )

    # 4. Binary mask tensor
    axes[3].imshow(crop_mask_64, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title(
        "④ Masque Binaire M\nShape: (1×64×64) ∈ {0, 1}\n(Condition spatiale Var. B & C)",
        fontsize=9, fontweight="bold"
    )

    # 5. Paired Clear Reference
    axes[4].imshow(np.clip(crop_clear_64, 0, 1))
    axes[4].set_title(
        f"⑤ Référence Claire Appariée\nShape: (3×64×64) → [-1, 1] DDPM\n({key[0]} — Partition par ROI)",
        fontsize=9, fontweight="bold"
    )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(
        "Pipeline de Préparation des Données SEN12MS-CR (Avant / Après — Sans Redimensionnement Destructif)",
        fontsize=12, fontweight="bold", y=1.03
    )
    plt.tight_layout()
    out_p = fig_dir / "fig_data_prep_pipeline.png"
    plt.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved data prep before/after capture to:", out_p)


if __name__ == "__main__":
    main()
