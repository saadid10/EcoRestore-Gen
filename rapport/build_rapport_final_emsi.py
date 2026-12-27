#!/usr/bin/env python3
"""
EcoRestore Gen — Générateur du Rapport Final Officiel EMSI (5ème Année IA/DATA)
===============================================================================
Produit un rapport d'ingénierie complet, illustré et 100% synchronisé avec toutes
les phases du projet (Phase 1 DDPM + Phase 2 Benchmark/Fine-Tuning/Halo-RePaint
+ Phase 3 Transfer Learning/Hybride/XAI Grad-CAM/NGRDI/256x256/Docker Studio).
"""

import os
from pathlib import Path
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate,
    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle
)

WORKSPACE = Path(r"c:\Users\saaad\Desktop\PROJET IA VISUEL")
REPO = WORKSPACE / "projet-eco-recon"
FIG_DIR = REPO / "results" / "figures"
OUT_PDF = REPO / "rapport" / "Rapport_Final_EcoRestore_Gen_EMSI.pdf"
OUT_PDF_TOP = WORKSPACE / "Rapport_Final_EcoRestore_Gen_EMSI.pdf"

PAGE_W, PAGE_H = A4
NAVY = colors.HexColor("#0B1E2D")
TEAL = colors.HexColor("#0D9488")
BLUE = colors.HexColor("#0284C7")
AMBER = colors.HexColor("#D97706")
SLATE = colors.HexColor("#334155")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")


def draw_cover_bg(canvas, doc):
    canvas.saveState()
    # Full top navy banner
    canvas.setFillColor(NAVY)
    canvas.rect(0, PAGE_H - 9.2 * cm, PAGE_W, 9.2 * cm, stroke=0, fill=1)
    # Accent teal stripe
    canvas.setFillColor(TEAL)
    canvas.rect(0, PAGE_H - 9.42 * cm, PAGE_W, 0.22 * cm, stroke=0, fill=1)
    # Bottom navy footer bar
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, PAGE_W, 1.55 * cm, stroke=0, fill=1)
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#94A3B8"))
    canvas.drawCentredString(PAGE_W / 2.0, 0.65 * cm, "EMSI — 5ème Année Ingénierie IA / DATA  ·  Année Universitaire 2026–2027  ·  github.com/saadid10/EcoRestore-Gen")
    canvas.restoreState()


def draw_body_hf(canvas, doc):
    canvas.saveState()
    # Top header
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(2.0 * cm, PAGE_H - 1.65 * cm, PAGE_W - 2.0 * cm, PAGE_H - 1.65 * cm)
    canvas.setFont("Helvetica-Bold", 8.0)
    canvas.setFillColor(NAVY)
    canvas.drawString(2.0 * cm, PAGE_H - 1.45 * cm, "EcoRestore Gen — Rapport Final d'Ingénierie (EMSI 5IA/DATA)")
    canvas.setFont("Helvetica", 8.0)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawRightString(PAGE_W - 2.0 * cm, PAGE_H - 1.45 * cm, "IA Générative Visuelle · Fiche 08")
    # Footer
    canvas.line(2.0 * cm, 1.45 * cm, PAGE_W - 2.0 * cm, 1.45 * cm)
    canvas.setFont("Helvetica", 8.0)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(2.0 * cm, 1.05 * cm, "Saad-Eddine ID HAISSOUN & EL MESKINI Mahdi  |  Encadrante : Dr Oumayma Ouedrhiri")
    canvas.setFont("Helvetica-Bold", 8.5)
    canvas.setFillColor(NAVY)
    canvas.drawRightString(PAGE_W - 2.0 * cm, 1.05 * cm, f"Page {doc.page}")
    canvas.restoreState()


def fig_img(name: str, max_w_cm: float = 16.5, max_h_cm: float = 9.0):
    p = FIG_DIR / name
    with PILImage.open(p) as im:
        w, h = im.size
    ratio = h / float(w)
    tw = max_w_cm * cm
    th = tw * ratio
    if th > max_h_cm * cm:
        th = max_h_cm * cm
        tw = th / ratio
    return Image(str(p), width=tw, height=th)


def styled_table(data, col_widths, highlight_last=False, highlight_rows=None):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.2),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 8.0),
        ("LEADING", (0, 0), (-1, -1), 10.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if highlight_last:
        cmds.append(("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#CCFBF1")))
        cmds.append(("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"))
    if highlight_rows:
        for r in highlight_rows:
            cmds.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#E0F2FE")))
            cmds.append(("FONTNAME", (0, r), (-1, r), "Helvetica-Bold"))
    t.setStyle(TableStyle(cmds))
    return t


def build_report():
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        title="EcoRestore Gen — Rapport Final d'Ingénierie EMSI",
        author="Saad-Eddine ID HAISSOUN, EL MESKINI Mahdi",
    )
    frame_cover = Frame(1.8 * cm, 2.0 * cm, PAGE_W - 3.6 * cm, PAGE_H - 2.6 * cm, id="cover")
    frame_body = Frame(2.0 * cm, 1.85 * cm, PAGE_W - 4.0 * cm, PAGE_H - 3.85 * cm, id="body")
    doc.addPageTemplates([
        PageTemplate(id="Cover", frames=[frame_cover], onPage=draw_cover_bg),
        PageTemplate(id="Body", frames=[frame_body], onPage=draw_body_hf),
    ])

    # Styles
    s_school = ParagraphStyle("School", fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=colors.HexColor("#5EEAD4"), alignment=TA_CENTER)
    s_ctitle = ParagraphStyle("CTitle", fontName="Helvetica-Bold", fontSize=24, leading=29, textColor=colors.white, alignment=TA_CENTER, spaceBefore=14, spaceAfter=8)
    s_csub = ParagraphStyle("CSub", fontName="Helvetica", fontSize=11.5, leading=16, textColor=colors.HexColor("#CBD5E1"), alignment=TA_CENTER)
    s_h1 = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=14.5, leading=18, textColor=NAVY, spaceBefore=14, spaceAfter=6)
    s_h2 = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=11.2, leading=14.5, textColor=TEAL, spaceBefore=10, spaceAfter=4)
    s_body = ParagraphStyle("Body", fontName="Helvetica", fontSize=9.6, leading=13.6, textColor=SLATE, alignment=TA_JUSTIFY, spaceAfter=5)
    s_bul = ParagraphStyle("Bul", fontName="Helvetica", fontSize=9.4, leading=13.0, textColor=SLATE, alignment=TA_JUSTIFY, leftIndent=14, firstLineIndent=-9, spaceAfter=3.2)
    s_cap = ParagraphStyle("Cap", fontName="Helvetica-Oblique", fontSize=8.3, leading=10.5, textColor=colors.HexColor("#475569"), alignment=TA_CENTER, spaceBefore=3, spaceAfter=10)
    s_callout = ParagraphStyle("Callout", fontName="Helvetica", fontSize=9.2, leading=13.0, textColor=NAVY, alignment=TA_JUSTIFY)
    s_ref = ParagraphStyle("Ref", fontName="Helvetica", fontSize=7.9, leading=10.4, textColor=SLATE, leftIndent=15, firstLineIndent=-15, spaceAfter=2.2)

    def callout(text: str, bg_hex="#ECFEFF", border_col=TEAL):
        tbl = Table([[Paragraph(text, s_callout)]], colWidths=[17.0 * cm])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg_hex)),
            ("LINEBEFORE", (0, 0), (0, -1), 3.5, border_col),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        return KeepTogether([Spacer(1, 3), tbl, Spacer(1, 7)])

    story = []

    # ==================== COVER PAGE ====================
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("ÉCOLE MAROCAINE DES SCIENCES DE L'INGÉNIEUR (EMSI)<br/>5ème Année — Ingénierie IA &amp; Data Science · Groupe 4", s_school))
    story.append(Paragraph("EcoRestore Gen", s_ctitle))
    story.append(Paragraph(
        "Reconstruction des Zones Nuageuses dans les Images Satellitaires Sentinel-2<br/>"
        "par Diffusion Conditionnelle (v-Prediction), Halo-Aware RePaint, Fine-Tuning Perceptuel<br/>"
        "et Transfer Learning — Étude Multi-Familles, XAI &amp; Déploiement MLOps",
        s_csub
    ))
    story.append(Spacer(1, 2.2 * cm))

    # Executive KPI Strip on Cover
    kpi_data = [
        [
            Paragraph("<font size='16' color='#0D9488'><b>28,94 dB</b></font><br/><font size='8' color='#475569'>PSNR Intra-Nuage<br/>(+15,5 dB vs Telea)</font>", ParagraphStyle("k", alignment=TA_CENTER, leading=13)),
            Paragraph("<font size='16' color='#0284C7'><b>57,0 %</b></font><br/><font size='8' color='#475569'>Accord EuroSAT<br/>(×2,6 vs Nuageux)</font>", ParagraphStyle("k", alignment=TA_CENTER, leading=13)),
            Paragraph("<font size='16' color='#D97706'><b>0,051</b></font><br/><font size='8' color='#475569'>FID-512 Record<br/>(×4,4 vs UNet-L1)</font>", ParagraphStyle("k", alignment=TA_CENTER, leading=13)),
            Paragraph("<font size='16' color='#0D9488'><b>R² = 0,85</b></font><br/><font size='8' color='#475569'>Indice Végétation<br/>NGRDI (vs 0,25)</font>", ParagraphStyle("k", alignment=TA_CENTER, leading=13)),
        ]
    ]
    kpi_tbl = Table(kpi_data, colWidths=[4.2 * cm] * 4)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 1.0, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 11),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 11),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 1.4 * cm))

    # Metadata block
    meta_tbl = Table([
        ["Module", "Intelligence Artificielle Générative Visuelle — Fiche 08"],
        ["Réalisé par", "Saad-Eddine ID HAISSOUN  &  EL MESKINI Mahdi"],
        ["Encadrante", "Dr Oumayma Ouedrhiri"],
        ["Dépôt GitHub", "https://github.com/saadid10/EcoRestore-Gen (Code, Notebook, Docker, Studio)"],
        ["Matériel GPU", "NVIDIA GeForce RTX 4050 Laptop (6 Go VRAM, PyTorch 2.11 + CUDA 12.8 FP16)"],
    ], colWidths=[4.2 * cm, 12.8 * cm])
    meta_tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("TEXTCOLOR", (0, 0), (0, -1), NAVY),
        ("TEXTCOLOR", (1, 0), (1, -1), SLATE),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 1.0 * cm))

    story.append(callout(
        "<b>Résumé Exécutif :</b> Plus de 55 % des acquisitions optiques Sentinel-2 sont obstruées par les nuages. "
        "Ce rapport présente <b>EcoRestore Gen</b>, une étude d'ingénierie complète en trois phases : "
        "(1) conception d'un pipeline de données garanti <b>0 % data leakage</b> (27 ROIs disjointes, recadrage natif 64×64 sans resize) et d'un DDPM conditionnel <i>v-prediction</i> (4,70 M paramètres) avec ablation A/B/C ; "
        "(2) comparaison multi-familles équitable face à <b>UNet-L1</b> et <b>Pix2Pix cGAN (PatchGAN)</b>, conception de <b>Halo-Aware RePaint</b> et <b>Fine-Tuning Perceptuel (Variante D : LPIPS + Sobel)</b> portant le FID-512 à <b>0,051</b> et l'accord EuroSAT à <b>52,44 %</b> ; "
        "(3) <b>Transfer Learning ImageNet (ResNet-18, 15,6 M)</b> et <b>Hybride Two-Stage</b> atteignant <b>28,94 dB PSNR</b>, <b>57,0 % d'accord EuroSAT</b>, <b>R² = 0,851</b> sur l'indice de végétation NGRDI, expliqués par <b>Grad-CAM</b>, étendus aux scènes larges <b>256×256</b> et déployés via <b>Docker + EcoRestore Studio</b>."
    ))

    story.append(NextPageTemplate("Body"))
    story.append(PageBreak())

    # ==================== SOMMAIRE ====================
    story.append(Paragraph("Table des Matières", s_h1))
    toc_rows = [
        ["Chapitre 1", "Contexte, Problématique et État de l'Art"],
        ["Chapitre 2", "Données : Jeu Original, Nettoyage, Anti-Leakage et Jeu Généré"],
        ["Chapitre 3", "Phase 1 — Architecture DDPM Conditionnelle (v-Prediction) et Ablation A/B/C"],
        ["Chapitre 4", "Phase 1 — Résultats, Incertitude Épistémique, Mémorisation et Cas Limites"],
        ["Chapitre 5", "Phase 2 — Benchmark Multi-Familles (CNN vs cGAN vs DDPM), Halo-Aware RePaint & Fine-Tuning (Var. D)"],
        ["Chapitre 6", "Phase 3 — Transfer Learning ImageNet, Hybride Two-Stage, XAI (Grad-CAM), Végétation NGRDI & 256×256"],
        ["Chapitre 7", "Industrialisation MLOps : Docker, EcoRestore Studio v2 & Reproductibilité"],
        ["Conclusion", "Bilan Global, Perspectives et Bibliographie"],
    ]
    story.append(styled_table([["Section", "Intitulé"]] + toc_rows, [3.0 * cm, 14.0 * cm]))
    story.append(Spacer(1, 0.5 * cm))

    # ==================== CHAPITRE 1 ====================
    story.append(Paragraph("Chapitre 1 — Contexte, Problématique et État de l'Art", s_h1))
    story.append(Paragraph("1.1 Problématique et Enjeux de l'Observation Optique", s_h2))
    story.append(Paragraph(
        "Les capteurs optiques multispectraux comme Copernicus <b>Sentinel-2</b> (résolution native 10 m/pixel) sont indispensables pour le suivi agricole, forestier, hydrique et urbain. "
        "Cependant, la couverture nuageuse moyenne dépasse 55 % à l'échelle mondiale. La suppression de nuages à partir d'une unique acquisition optique constitue un <b>problème inverse mal posé</b> : sous un nuage opaque (&gt; 60 % d'opacité), le signal réfléchi par le sol est perdu, et plusieurs textures plausibles peuvent correspondre au contexte visible.",
        s_body
    ))
    story.append(Paragraph("1.2 État de l'Art et Positionnement", s_h2))
    story.append(Paragraph(
        "La littérature couvre quatre grandes familles : l'inpainting classique par équations aux dérivées partielles (Telea [1]), les réseaux adversariaux conditionnels (Pix2Pix [2], McGAN [3]), les réseaux résiduels multi-modaux SAR+Optique (DSen2-CR [4]), et les modèles de diffusion conditionnels (DDPM [5], DDIM [6], Palette [7], v-prediction [8], RePaint [9], DiffCR [10]). Le Tableau 1 synthétise leurs compromis.",
        s_body
    ))
    story.append(styled_table([
        ["Méthode", "Famille", "Modalité", "Forces", "Limites majeures"],
        ["Telea (2004) [1]", "PDE Fast Marching", "RGB", "Rapide, sans entraînement", "Flou sévère sur grands nuages"],
        ["Pix2Pix (2017) [2]", "GAN Conditionnel", "RGB", "Textures nettes, 1 pas", "Instabilité, pas d'incertitude"],
        ["DSen2-CR (2020) [4]", "ResNet Profond", "Opt. + SAR", "Forte fidélité géométrique", "Déterministe ; exige radar SAR"],
        ["Palette / DDPM [5,7]", "Diffusion (ε-pred)", "RGB", "Couverture de modes, incertitude", "Dérive chromatique en ε-pred"],
        ["EcoRestore Gen (Nous)", "DDPM(v)+RePaint+TL", "RGB 10 m/px", "28,94 dB · FID 0,051 · XAI · Studio", "RGB seul sous >80% opaque"],
    ], [3.3 * cm, 2.9 * cm, 2.1 * cm, 4.3 * cm, 4.4 * cm], highlight_last=True))
    story.append(Paragraph("Tableau 1 — Synthèse comparative de l'état de l'art et positionnement d'EcoRestore Gen.", s_cap))

    # ==================== CHAPITRE 2 ====================
    story.append(Paragraph("Chapitre 2 — Données, Nettoyage, Anti-Leakage et Jeu Généré", s_h1))
    story.append(Paragraph("2.1 Jeux de Données Originaux", s_h2))
    for b in [
        "• <b>Jeu Principal — SEN12MS-CR Winter [11] (TUM, licence CC BY 4.0) :</b> 27 régions d'intérêt (ROIs) hivernales, bandes optiques Sentinel-2 L1C RGB (B4 Rouge 665 nm, B3 Vert 560 nm, B2 Bleu 490 nm) à <b>10 m/pixel</b> natif.",
        "• <b>Jeu Complémentaire Aval — EuroSAT RGB [12] (MIT) :</b> 27 000 tuiles Sentinel-2 RGB <b>64×64 px à 10 m/px</b> réparties en 10 classes d'occupation du sol (Forêt, Cultures, Rivière, Résidentiel, Autoroute, Lac…). Utilisé exclusivement pour entraîner un classifieur <b>ResNet-18 gelé</b> (3 graines : 42, 123, 456 → <b>98,60 % ± 0,06 %</b> de précision validation) servant de juge sémantique indépendant."
    ]:
        story.append(Paragraph(b, s_bul))

    story.append(Paragraph("2.2 Diagnostic de l'Archive Brute et Pipeline de Nettoyage (8 Étapes)", s_h2))
    story.append(Paragraph(
        "L'audit de l'archive brute initiale (10,4 Go, 123 445 fichiers 128×128) a révélé six défauts critiques : absence d'appariement clair/nuageux, tuiles sombres (DN/10000 ∈ [0,04 ; 0,19]), masque naïf confondant nuages et sols nus brillants, fort déséquilibre (83 % de cas faciles &lt;30 %), références « claires » contaminées et taille incompatible avec EuroSAT. Notre script <i>scripts/prepare_paired_dataset.py</i> corrige l'ensemble :",
        s_body
    ))
    story.append(styled_table([
        ["Étape", "Technique Employée", "Justification Scientifique"],
        ["1. Appariement", "Jointure exacte par clé (ROI, patch_id, x, y)", "Garantit 33 339 / 8 031 / 11 669 paires strictement co-localisées."],
        ["2. Recadrage", "Quadrants natifs 64×64 (ZÉRO Resize)", "Préserve 10 m/px sans flou d'interpolation ; format exact d'EuroSAT."],
        ["3. Nettoyage", "Filtrage références (>2 % nuages ou max < 0,05)", "Empêche le générateur d'apprendre à produire des nuages résiduels."],
        ["4. Normalisation", "Écrêtage fixe [0, 3200] DN → [0, 1] → [-1, 1]", "99,3 % du sol < 0,30 ; standard ESA/EuroSAT ; bornes fixes = 0 fuite."],
        ["5. Détecteur M", "Luminance bleue (0,6·moy + 0,4·B2) + Sat < 0,45 + Morpho", "Rejette les sols brillants ; τ=0,20 calibré sur Val seul (IoU=0,599, 0,69% FP)."],
        ["6. Stratification", "Équilibrage <30 %, 30–60 %, >60 % nuages", "5 400 train / 450 val / 600 test par protocole (corrige le biais 83 %)."],
        ["7. 2 Protocoles", "Contrôlé (vrais nuages α,v superposés) + Réaliste", "Contrôlé = vérité exacte sans dérive de date ; Réaliste = test terrain."],
        ["8. Augmentation", "Groupe diédral D4 (flips + rotations 90°, train seul)", "Invariance d'orientation nadir ×8 sans aucune interpolation."],
    ], [2.7 * cm, 6.4 * cm, 7.9 * cm]))
    story.append(Paragraph("Tableau 2 — Synthèse des 8 étapes de nettoyage et de prétraitement documentées.", s_cap))

    story.append(KeepTogether([
        fig_img("fig_data_prep_pipeline.png", max_w_cm=16.8, max_h_cm=5.2),
        Paragraph("Figure 1 — Pipeline Avant/Après : tuile brute sombre → écrêtage [0, 3200] + crop natif 64×64 → détecteur spectral (τ=0,20) → masque M → référence claire.", s_cap)
    ]))

    story.append(Paragraph("2.3 Contrôle Strict du Data Leakage et Jeu de Données Généré", s_h2))
    story.append(Paragraph(
        "Pour éliminer toute fuite géographique (<i>spatial leakage</i>), la partition est figée <b>par région entière (ROI)</b> avant tout découpage : <b>18 ROIs Train (66,7 %) / 4 ROIs Val (14,8 %) / 5 ROIs Test (18,5 %)</b>, avec intersection strictement vide vérifiée programmatiquement (0 tuile commune, 0 ROI partagée, nuages du test extraits exclusivement des ROIs de test, seuil τ et meilleur checkpoint choisis sur la validation uniquement). "
        "Le <b>dataset généré</b> (<i>results/generated_restorations/</i> sur GitHub) contient <b>150 restaurations</b> issues des 5 ROIs de test inédites (2 protocoles × 3 strates × 25 tuiles = <b>303 fichiers</b> : 150 PNG + 150 archives <i>.npz</i> incluant <i>restored</i>, <i>uncertainty_var</i>, <i>cloudy</i>, <i>clear_ref</i>, <i>mask</i> + métadonnées JSON).",
        s_body
    ))

    # ==================== CHAPITRE 3 ====================
    story.append(PageBreak())
    story.append(Paragraph("Chapitre 3 — Phase 1 : DDPM Conditionnel (v-Prediction) & Ablation A/B/C", s_h1))
    story.append(Paragraph(
        "Notre architecture de base est un <b>U-Net conditionnel de 4,70 M de paramètres entraîné depuis zéro</b> (canaux 32 → 64 → 128 → 128, GroupNorm, SiLU, embeddings temporels FiLM, et <b>Self-Attention multi-têtes à 16×16 et 8×8</b> pour propager le contexte clair vers l'intérieur des nuages). "
        "Un résultat méthodologique majeur a été le passage de la prédiction de bruit classique (<i>ε-prediction</i>, qui plafonnait à ~12,8 dB à cause d'une dérive chromatique basse fréquence) à la <b>paramétrisation en vitesse (v-prediction, Salimans &amp; Ho [8])</b> : v = √ᾱ<sub>t</sub>·ε − √(1−ᾱ<sub>t</sub>)·x<sub>0</sub>, qui a immédiatement propulsé le PSNR au-delà de 26 dB.",
        s_body
    ))
    story.append(KeepTogether([
        fig_img("fig0_architecture_diagram.png", max_w_cm=16.5, max_h_cm=7.2),
        Paragraph("Figure 2 — Architecture complète du DDPM conditionnel (4,70 M paramètres, Self-Attention 16×16 & 8×8, FiLM, DDIM-40, K=5 tirages).", s_cap)
    ]))
    story.append(Paragraph("Protocole d'Ablation Contrôlée (4 500 pas × batch 32, FP16, EMA 0,996 sur RTX 4050) :", s_h2))
    for b in [
        "• <b>Variante A (Baseline) :</b> Entrée 6 canaux [x<sub>t</sub>, I<sub>nuageux</sub>], perte MSE sur v uniquement (8,80 min GPU).",
        "• <b>Variante B (+ Masque M) :</b> Entrée 7 canaux [x<sub>t</sub>, I<sub>nuageux</sub>, M], localise explicitement les frontières nuageuses (9,18 min GPU).",
        "• <b>Variante C (+ Masque M + L<sub>pres</sub>) :</b> Ajout de la perte L1 de préservation hors masque sur (1 − M) afin d'interdire toute altération des zones déjà observables (8,51 min GPU). Échantillonnage stochastique <b>DDIM 40 pas (η = 0,5, K = 5 tirages)</b> produisant la moyenne restaurée et la <b>carte d'incertitude épistémique</b>."
    ]:
        story.append(Paragraph(b, s_bul))

    # ==================== CHAPITRE 4 ====================
    story.append(Paragraph("Chapitre 4 — Résultats Phase 1, Mémorisation et Cas Limites", s_h1))
    story.append(Paragraph(
        "Sur N = 300 tuiles stratifiées de test (IC 95 % par bootstrap sur 1 000 tirages), la <b>Variante C</b> atteint <b>26,14 dB</b> (+12,68 dB vs Telea), réduit l'erreur hors nuages MAE<sub>out</sub> de <b>13,4 %</b> (0,0213 vs 0,0246 ; −21,6 % sous &gt;60 % nuages) et double l'accord sémantique EuroSAT (<b>45,00 %</b> vs 22,22 % nuageux ; ×4,5 sous &gt;60 % nuages). "
        "L'audit de mémorisation dans l'espace 512-D du ResNet-18 gelé confirme <b>0,00 % de quasi-doublons</b> (similarité cosinus maximale moyenne 0,9907 &lt; seuil de validation 0,9986). La variance stochastique K=5 est corrélée positivement à l'erreur réelle (Pearson <b>r = +0,675</b> pour B, +0,520 pour C).",
        s_body
    ))
    story.append(KeepTogether([
        fig_img("fig4_qualitative_ablation_controlled.png", max_w_cm=16.6, max_h_cm=7.2),
        Paragraph("Figure 3 — Comparaison qualitative Phase 1 (Nuageux, Masque, Telea, Variantes A/B/C, Référence claire et Carte d'Incertitude).", s_cap)
    ]))
    story.append(KeepTogether([
        fig_img("fig6_metrics_by_cloud_coverage.png", max_w_cm=15.8, max_h_cm=7.6),
        Paragraph("Figure 4 — Évolution par strate de couverture nuageuse (<30 %, 30–60 %, >60 %) : PSNR, MAE hors masque, Accord EuroSAT et Calibration.", s_cap)
    ]))

    # ==================== CHAPITRE 5 ====================
    story.append(PageBreak())
    story.append(Paragraph("Chapitre 5 — Phase 2 : Benchmark Multi-Familles, Halo-Aware RePaint & Fine-Tuning Perceptuel", s_h1))
    story.append(Paragraph(
        "Pour dépasser un projet standard et répondre aux exigences d'ingénierie 5ème année, nous avons d'abord entraîné depuis zéro deux familles concurrentes majeures du cours sous le <b>même budget exact (4 500 pas)</b> : un <b>CNN déterministe UNet-L1 (4,34 M)</b> et un <b>GAN conditionnel Pix2Pix (U-Net 4,34 M + Discriminateur PatchGAN à normalisation spectrale 1,26 M)</b>, évalués en ajoutant la distance de Fréchet <b>FID-512</b>.",
        s_body
    ))
    story.append(Paragraph("5.1 Découverte Physique : Pourquoi RePaint Naïf Échoue & Notre Innovation Halo-Aware RePaint", s_h2))
    story.append(Paragraph(
        "L'application directe de l'algorithme RePaint (CVPR 2022 [9]) sur un masque binaire satellitaire M dégrade le PSNR à <b>19,87 dB</b> : en imagerie optique réelle, un <b>halo translucide de cirrus</b> subsiste sur 3 à 4 pixels à l'extérieur du masque binaire M ; réinjecter brutalement (1 − M) réintroduit ce voile blanc dans la diffusion. "
        "Notre contribution originale, <b>Halo-Aware RePaint</b> (<i>models/ddpm.py</i>), dilate une zone tampon de 4 pixels filtrée des pixels voilés afin de verrouiller uniquement le <i>cœur clair vérifié</i> (<i>core_known</i>) avec sauts d'harmonisation U-turn, tout en laissant le DDPM débrumer les franges de cirrus. Résultat immédiat sur Variante C : <b>26,75 dB PSNR</b>, <b>MAE<sub>out</sub> = 0,0174</b>, <b>FID-512 = 0,069</b> et <b>EuroSAT = 48,22 %</b>.",
        s_body
    ))
    story.append(Paragraph("5.2 Phase 2 : Vrai Fine-Tuning Perceptuel & Contours (Variante D)", s_h2))
    story.append(Paragraph(
        "En partant des poids EMA convergés de la Variante C, nous avons conduit un <b>fine-tuning perceptuel</b> à faible taux d'apprentissage (<i>lr = 8×10<sup>-5</sup></i>, +3 000 pas, 7,5 min GPU) ajoutant une perte perceptuelle <b>AlexNet LPIPS</b> et une perte de gradients spatiaux <b>Sobel</b> pondérées par le SNR ᾱ<sub>t</sub> (le classifieur EuroSAT reste 100 % gelé et absent de la perte). "
        "La perte LPIPS de validation chute monotoniquement de <b>−26,4 %</b> (0,1574 → 0,1159). Combinée à Halo-Aware RePaint, la <b>Variante D Fine-Tunée</b> porte le PSNR à <b>27,38 dB</b>, réduit le <b>FID-512 à 0,0512</b> (<b>4,4× meilleur que UNet-L1</b>, <b>3,0× meilleur que Pix2Pix</b>) et hisse l'accord EuroSAT à <b>52,44 % ± 0,16 %</b> (+8,4 points vs Variante C).",
        s_body
    ))
    story.append(KeepTogether([
        fig_img("fig9_cross_family_benchmark.png", max_w_cm=16.6, max_h_cm=7.2),
        Paragraph("Figure 5 — Benchmark visuel multi-familles : Nuageux | Telea | UNet-L1 (flou) | Pix2Pix cGAN | DDPM C | Halo-Aware RePaint | Vérité Terrain.", s_cap)
    ]))
    story.append(KeepTogether([
        fig_img("fig11_finetuning_progression.png", max_w_cm=16.6, max_h_cm=5.2),
        Paragraph("Figure 6 — Progression mesurée sur N = 300 tuiles de test : EuroSAT (22,1 % → 52,4 %), FID-512 (0,525 → 0,051) et PSNR.", s_cap)
    ]))

    # ==================== CHAPITRE 6 ====================
    story.append(Paragraph("Chapitre 6 — Phase 3 : Transfer Learning, Hybride Two-Stage, XAI & Multi-Échelle 256×256", s_h1))
    story.append(Paragraph("6.1 Transfer Learning ImageNet (ResNet-18 U-Net) & Fusion Hybride Two-Stage", s_h2))
    story.append(Paragraph(
        "Pour exploiter des représentations visuelles riches dès la phase d'encodage, nous avons conçu <b>PretrainedResNet18-UNet</b> (15,63 M paramètres, encodeur préentraîné ImageNet-1K adapté de 3 à 4 canaux sans sous-échantillonnage destructif initial, dégel progressif après 400 pas avec taux d'apprentissage différentiel 6×10<sup>-5</sup> / 3×10<sup>-4</sup>, perte L1 + L<sub>pres</sub> + LPIPS + Sobel). "
        "Nous le fusionnons également en un <b>système Hybride Two-Stage</b> avec la Variante D Fine-Tunée + Halo-Aware RePaint pour unir la puissance sémantique du Transfer Learning à la calibration épistémique de la diffusion.",
        s_body
    ))

    # MASTER TABLE (ALL 10 METHODS)
    story.append(styled_table([
        ["Famille / Modèle (Contrôlé, N=300)", "PSNR_c (dB)", "SSIM_c", "MAE_out", "LPIPS", "FID-512", "EuroSAT", "Incert."],
        ["Observation Nuageuse", "6,16", "0,219", "0,0651", "0,459", "0,525", "22,1 %", "Non"],
        ["Telea (PDE Classique 2004)", "13,46", "0,525", "0,0659", "0,388", "0,389", "29,1 %", "Non"],
        ["UNet-L1 (CNN Déterministe 4,3M)", "27,85*", "0,759", "0,0255", "0,281", "0,225", "34,4 %", "Non"],
        ["Pix2Pix cGAN (PatchGAN)", "25,64", "0,728", "0,0277", "0,219", "0,151", "42,9 %", "Non"],
        ["DDPM Variante C (Base 4,7M)", "26,20", "0,712", "0,0211", "0,192", "0,116", "44,0 %", "Oui"],
        ["Var. C + Halo-Aware RePaint", "26,75", "0,713", "0,0174", "0,206", "0,069", "48,2 %", "Oui"],
        ["Var. D Fine-Tunée (LPIPS+Sobel)", "26,82", "0,718", "0,0188", "0,170", "0,088", "48,6 %", "Oui"],
        ["Var. D FT + Halo-Aware RePaint ★", "27,38", "0,714", "0,0165", "0,196", "0,051", "52,4 %", "Oui"],
        ["Transfer Learning ResNet-18 ★", "28,94", "0,766", "0,0134", "0,117", "0,057", "57,0 %", "Non"],
        ["Hybride Two-Stage (TL+DDPM) ★", "28,74", "0,768", "0,0137", "0,150", "0,052", "52,8 %", "Oui"],
    ], [4.9 * cm, 1.7 * cm, 1.4 * cm, 1.6 * cm, 1.4 * cm, 1.5 * cm, 1.7 * cm, 1.4 * cm], highlight_rows=[8, 9, 10]))
    story.append(Paragraph("Tableau 3 — Benchmark complet sur N = 300 tuiles de test (*UNet-L1 obtient un PSNR élevé par lissage flou, révélé par LPIPS=0,281 et FID=0,225). En protocole Réaliste multi-dates, ResNet-18 TL atteint 24,25 dB PSNR, 0,753 SSIM, 0,084 FID et 34,3 % EuroSAT.", s_cap))

    story.append(Paragraph("6.2 Explainability (XAI Grad-CAM), Calibration & Impact Environnemental (NGRDI)", s_h2))
    story.append(Paragraph(
        "La Figure 7 apporte trois garanties essentielles en ingénierie IA : (1) la <b>trajectoire DDIM (t = 999 → 0)</b> visualise la synthèse progressive du terrain ; (2) le <b>Grad-CAM sur EuroSAT</b> démontre visuellement que la restauration recentre l'attention du classifieur du nuage vers la parcelle réelle (corrigeant <i>HerbaceousVegetation</i> en <i>AnnualCrop</i> avec une carte identique à la vérité terrain) ; (3) l'<b>indice de végétation environnemental NGRDI = (G−R)/(G+R)</b> passe d'un R² de <b>0,25</b> (nuageux) et <b>0,47</b> (Telea) à <b>R² = 0,851</b> avec notre modèle Hybride, tandis que la calibration d'incertitude est strictement monotone sur les 5 quintiles.",
        s_body
    ))
    story.append(KeepTogether([
        fig_img("fig12_xai_gradcam_and_trajectory.png", max_w_cm=15.6, max_h_cm=9.2),
        Paragraph("Figure 7 — Suite XAI complète : Trajectoire DDIM, Grad-CAM EuroSAT (avant/après), Calibration sur 5 quintiles et Indice de Végétation NGRDI (R²=0,851).", s_cap)
    ]))

    story.append(KeepTogether([
        fig_img("fig13_eurosat_per_class_and_realistic.png", max_w_cm=16.5, max_h_cm=5.5),
        Paragraph("Figure 8 — Récupération par classe EuroSAT (Herbaceous 74 %, Pasture 67 %, AnnualCrop 61 %, Forest ×6,8) et généralisation Réaliste multi-dates (24,25 dB).", s_cap)
    ]))

    story.append(Paragraph("6.3 Extension Multi-Échelle 256×256 (2,56 km × 2,56 km) sans Réentraînement", s_h2))
    story.append(Paragraph(
        "Grâce au découpage glissant 64×64 à recouvrement de 50 % (pas 32 px) pondéré par une <b>fenêtre cosinus de Hann 2D</b> (<i>scripts/large_scene_stitching.py</i>), le modèle restaure des scènes Sentinel-2 complètes de 256×256 pixels sans aucune couture visible en 8,5 s sur GPU (<b>MAE<sub>out</sub> = 0,0055</b>, PSNR 23,69 dB sous 67,1 % de couverture nuageuse).",
        s_body
    ))
    story.append(KeepTogether([
        fig_img("fig10_repaint_and_256x256_scene.png", max_w_cm=16.8, max_h_cm=4.5),
        Paragraph("Figure 9 — Restauration sans couture d'une scène Sentinel-2 de 256×256 (2,56 km × 2,56 km, ROI_146) par fenêtres glissantes de Hann + Halo-RePaint.", s_cap)
    ]))

    # ==================== CHAPITRE 7 ====================
    story.append(Paragraph("Chapitre 7 — Industrialisation MLOps : EcoRestore Studio v2 & Docker", s_h1))
    story.append(Paragraph(
        "Afin de transformer ce travail de recherche en un outil opérationnel démontrable en direct, nous avons développé et conteneurisé <b>EcoRestore Studio v2</b> (<i>app/ecorestore_studio.py</i>, lancement en 1 clic via <i>LANCER_ECORESTORE_STUDIO.bat</i> ou <i>Dockerfile</i>) :",
        s_body
    ))
    for b in [
        "• <b>Pinceau de Nuages Interactif & Import Libre :</b> L'utilisateur peut sélectionner l'une des 12 scènes de test ou <b>importer n'importe quelle image PNG/JPG externe</b>, peindre des nuages à la souris et lancer la restauration live sur GPU.",
        "• <b>Comparaison Multi-Modèles Temps Réel :</b> Affiche côte à côte les sorties et métriques (PSNR, SSIM, MAE<sub>out</sub>) de <b>Telea</b>, <b>UNet-L1</b>, <b>Pix2Pix cGAN</b> et <b>Hybrid TL + DDPM ★</b> avec la <b>carte d'incertitude K=5</b> et les <b>probabilités Top-3 EuroSAT</b> en direct.",
        "• <b>Conteneurisation Docker & Reproductibilité :</b> Le <i>Dockerfile</i>, le notebook exécuté (18 cellules), les 14 figures haute résolution et tous les scripts d'entraînement/évaluation sont publiés et versionnés sur <b>https://github.com/saadid10/EcoRestore-Gen</b>."
    ]:
        story.append(Paragraph(b, s_bul))

    story.append(Paragraph("Bilan des Ressources Calcul (NVIDIA RTX 4050 Laptop 6 Go VRAM, FP16) :", s_h2))
    story.append(styled_table([
        ["Phase / Expérience", "Budget", "Durée GPU", "Résultat Clé"],
        ["EuroSAT ResNet-18 (3 graines gelées)", "3 × 12 époques", "4,81 min", "98,60 % ± 0,06 % val accuracy"],
        ["Phase 1 : DDPM Variantes A, B, C", "3 × 4 500 pas", "26,49 min", "26,14 dB · MAE_out 0,0213 · 45,0 %"],
        ["Phase 2 : UNet-L1 & Pix2Pix cGAN", "2 × 4 500 pas", "17,31 min", "Preuve compromis Perception–Distorsion"],
        ["Phase 2 : Fine-Tuning Var. D (LPIPS+Sobel)", "+3 000 pas", "7,50 min", "27,38 dB · FID 0,051 · 52,44 % EuroSAT"],
        ["Phase 3 : Transfer Learning ResNet-18 TL", "3 000 pas", "7,45 min", "28,94 dB · 57,0 % EuroSAT · NGRDI R²=0,85"],
    ], [6.2 * cm, 2.7 * cm, 2.3 * cm, 5.8 * cm], highlight_last=True))
    story.append(Paragraph("Tableau 4 — Récapitulatif complet et transparent du budget de calcul GPU (~63,6 min au total).", s_cap))

    # ==================== CONCLUSION & BIBLIO ====================
    story.append(Paragraph("Conclusion Générale et Perspectives", s_h1))
    story.append(Paragraph(
        "<b>EcoRestore Gen</b> démontre qu'un système d'ingénierie générative rigoureux — combinant préparation sans fuite (0 % data leakage, recadrage natif 64×64), diffusion conditionnelle <i>v-prediction</i>, adaptation physique <b>Halo-Aware RePaint</b>, <b>Fine-Tuning Perceptuel (LPIPS+Sobel)</b> et <b>Transfer Learning ImageNet</b> — permet de passer d'une observation dégradée (6,16 dB, 22,1 % EuroSAT, R²=0,25 NGRDI) à une reconstruction exploitable atteignant <b>28,94 dB PSNR</b>, <b>0,768 SSIM</b>, <b>0,051 FID-512</b>, <b>57,0 % d'accord EuroSAT</b> et <b>R² = 0,851</b> sur l'indice de végétation, tout en fournissant une <b>incertitude épistémique calibrée</b> et une <b>explicabilité Grad-CAM</b>.",
        s_body
    ))
    story.append(Paragraph(
        "<b>Perspectives :</b> (1) Fusion multi-modale avec le radar <b>Sentinel-1 SAR</b> pour lever l'ambiguïté sous &gt;80 % d'occultation ; (2) ajout des bandes <b>NIR/SWIR</b> (B8, B11, B12) pour séparer neige hivernale et nuages via NDSI ; (3) généralisation aux 4 saisons de SEN12MS-CR et diffusion latente native 256×256.",
        s_body
    ))

    story.append(Paragraph("Bibliographie", s_h1))
    refs = [
        "[1] A. Telea, « An image inpainting technique based on the fast marching method », J. Graphics Tools, 9(1), 23–34, 2004.",
        "[2] P. Isola et al., « Image-to-image translation with conditional adversarial networks (Pix2Pix) », IEEE/CVF CVPR, 2017.",
        "[3] K. Enomoto et al., « Filmy cloud removal on satellite imagery with multispectral conditional GANs », CVPRW, 2017.",
        "[4] A. Meraner et al., « Cloud removal in Sentinel-2 imagery using deep residual NN and SAR-optical fusion (DSen2-CR) », ISPRS JPRS, 2020.",
        "[5] J. Ho, A. Jain, P. Abbeel, « Denoising Diffusion Probabilistic Models (DDPM) », NeurIPS, 2020.",
        "[6] J. Song, C. Meng, S. Ermon, « Denoising Diffusion Implicit Models (DDIM) », ICLR, 2021.",
        "[7] C. Saharia et al., « Palette: Image-to-Image Diffusion Models », ACM SIGGRAPH, 2022.",
        "[8] T. Salimans, J. Ho, « Progressive Distillation for Fast Sampling of Diffusion Models (v-prediction) », ICLR, 2022.",
        "[9] A. Lugmayr et al., « RePaint: Inpainting using Denoising Diffusion Probabilistic Models », IEEE/CVF CVPR, 2022.",
        "[10] X. Zou et al., « DiffCR: A Fast Conditional Diffusion Framework for Cloud Removal », IEEE TGRS, 2024.",
        "[11] P. Ebel et al., « Multisensor Data Fusion for Cloud Removal in Global and All-Season Sentinel-2 Imagery (SEN12MS-CR) », IEEE TGRS, 2021.",
        "[12] P. Helber et al., « EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification », IEEE JSTARS, 2019.",
    ]
    for r in refs:
        story.append(Paragraph(r, s_ref))

    doc.build(story)
    # Also copy to top-level workspace for instant access
    import shutil
    shutil.copy2(OUT_PDF, OUT_PDF_TOP)
    print(f"SUCCESS: Built EMSI Final Report -> {OUT_PDF} ({OUT_PDF.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_report()
