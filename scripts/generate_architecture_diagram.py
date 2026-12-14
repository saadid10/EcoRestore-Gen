#!/usr/bin/env python3
"""Generate an annotated schematic diagram of EcoRestore Gen (Variants A, B, C & Downstream EuroSAT)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, text, facecolor="#e8f1fa", edgecolor="#1f4e79", fontsize=9, fontweight="bold"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.6
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight=fontweight, color="#111111")


def draw_arrow(ax, x1, y1, x2, y2, text="", color="#333333"):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, linewidth=1.5, color=color)
    ax.add_patch(arr)
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.025, text, ha="center", va="bottom", fontsize=8, color=color, fontweight="bold")


def main():
    out_path = Path(r"c:\Users\saaad\Desktop\PROJET IA VISUEL\projet-eco-recon\results\figures\fig0_architecture_diagram.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Inputs column
    draw_box(ax, 0.02, 0.72, 0.17, 0.16, "Observation Nuageuse y\nSentinel-2 RGB (B4,B3,B2)\n64×64×3 ∈ [-1, 1]", "#fff2cc", "#b38600", 8.5)
    draw_box(ax, 0.02, 0.46, 0.17, 0.16, "Détecteur Spectral RGB\n(τ = 0.20 calibré sur Val)\nMasque M : 64×64×1 ∈ {0,1}", "#fce4d6", "#c55a11", 8.5)
    draw_box(ax, 0.02, 0.20, 0.17, 0.16, "État Bruité x_t & Pas t\nx_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε\nCosine Schedule (T=1000)", "#ededed", "#595959", 8.5)

    # Concatenation / Variant Gate
    draw_box(
        ax, 0.24, 0.36, 0.16, 0.42,
        "Concaténation Canaux\n━━━━━━━━━━━━━━\n• Var. A : [x_t, y] (6 ch)\n• Var. B : [x_t, M, y] (7 ch)\n• Var. C : [x_t, M, y] (7 ch)",
        "#e2efda", "#375623", 8.5
    )

    draw_arrow(ax, 0.19, 0.80, 0.24, 0.68)
    draw_arrow(ax, 0.19, 0.54, 0.24, 0.56, "B & C", "#c55a11")
    draw_arrow(ax, 0.19, 0.28, 0.24, 0.44)

    # Conditional U-Net
    draw_box(
        ax, 0.45, 0.32, 0.23, 0.50,
        "U-Net Conditionnel\n(Entraîné depuis zéro — 4.7M)\n━━━━━━━━━━━━━━━━━━\nEncodeur : 64 → 32 → 16 → 8\nResBlocks + FiLM (sinusoidal t)\nSelf-Attention @ 16×16 & 8×8\nSkip-Connections + Décodeur\nEMA (decay = 0.998) + FP16",
        "#dae8fc", "#1f4e79", 8.5
    )
    draw_arrow(ax, 0.40, 0.57, 0.45, 0.57)

    # Losses box (top right)
    draw_box(
        ax, 0.73, 0.60, 0.25, 0.28,
        "Objectifs d'Apprentissage\n━━━━━━━━━━━━━━━━━━\n• L_diff = ||ε - ε_θ(x_t, t, ·)||²₂  (A, B, C)\n\n• L_pres = λ ᾱ_t ||(1-M)⊙(x̂_0 - x_0)||₁\n   (Variante C : préservation hors nuages)",
        "#f8cecc", "#990000", 8.3
    )
    draw_arrow(ax, 0.68, 0.72, 0.73, 0.72, "ε_θ, x̂_0", "#990000")

    # Inference & Uncertainty + Downstream EuroSAT (bottom right)
    draw_box(
        ax, 0.73, 0.30, 0.25, 0.23,
        "Inférence DDIM (40 pas, K=5)\n━━━━━━━━━━━━━━━━━━\n• Restauration : μ = Moyenne(x̂_0^(1..5))\n• Incertitude : σ² = Variance(x̂_0^(1..5))",
        "#e1d5e7", "#5c3566", 8.3
    )
    draw_arrow(ax, 0.68, 0.44, 0.73, 0.42, "K=5 tirages", "#5c3566")

    draw_box(
        ax, 0.73, 0.04, 0.25, 0.19,
        "Évaluation Applicative Aval (Gelée)\n━━━━━━━━━━━━━━━━━━\nResNet-18 EuroSAT (10 classes, 3 graines)\nAccord Top-1(μ, Référence) — Jamais ds Loss!",
        "#d5e8d4", "#2d7600", 8.2
    )
    draw_arrow(ax, 0.855, 0.30, 0.855, 0.23, "64×64 RGB", "#2d7600")

    ax.text(
        0.50, 0.95,
        "EcoRestore Gen (Fiche 08) — Architecture de Restauration par Diffusion Conditionnelle & Protocole Aval",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#111111"
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved architecture diagram to:", out_path)


if __name__ == "__main__":
    main()
