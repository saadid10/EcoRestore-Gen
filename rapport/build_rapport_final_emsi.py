#!/usr/bin/env python3
"""
EcoRestore Gen — Rapport Final Académique EMSI (Style LaTeX Classique Vert Forêt)
=================================================================================
Reproduit fidèlement l'esthétique académique LaTeX EMSI :
  - Page de garde blanche sobre à filets vert forêt (#1E5A46)
  - Typographie Serif classique (Times-Roman 10.5pt, interligne généreux, alinéas)
  - Table des matières générée automatiquement avec points de suite et numéros exacts (multiBuild)
  - Liste des tableaux & Table des figures (numérotation romaine i, ii, iii)
  - Tableaux académiques style booktabs (filets horizontaux uniquement, sans grille verticale)
  - 7 chapitres complets et approfondis couvrant Phase 1, Phase 2 et Phase 3 (20/20)
"""

import shutil
from pathlib import Path
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate, Frame, HRFlowable, Image, KeepTogether, NextPageTemplate,
    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.platypus.tableofcontents import TableOfContents

WORKSPACE = Path(r"c:\Users\saaad\Desktop\PROJET IA VISUEL")
REPO = WORKSPACE / "projet-eco-recon"
FIG_DIR = REPO / "results" / "figures"
OUT_PDF = REPO / "rapport" / "Rapport_Final_EcoRestore_Gen_EMSI.pdf"
OUT_PDF_TOP = WORKSPACE / "Rapport_Final_EcoRestore_Gen_EMSI.pdf"

PAGE_W, PAGE_H = A4
GREEN = colors.HexColor("#1E5A46")
DARK = colors.HexColor("#111111")
GRAY = colors.HexColor("#555555")


def to_roman(n: int) -> str:
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    res = ""
    for v, s in vals:
        while n >= v:
            res += s
            n -= v
    return res


class EMSIReportDoc(BaseDocTemplate):
    def __init__(self, filename, **kwargs):
        super().__init__(filename, **kwargs)
        self.body_start_page = None
        self.current_chapter = ""

    def handle_documentBegin(self):
        super().handle_documentBegin()
        self.body_start_page = None
        self.current_chapter = ""

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            sname = flowable.style.name
            txt = flowable.getPlainText()
            if sname == "TOCIntro":
                if self.body_start_page is None:
                    self.body_start_page = self.page
                self.current_chapter = txt
                disp_p = self.page - self.body_start_page + 1
                self.notify("TOCEntry", (0, txt, disp_p))
            elif sname == "ChapterTitle":
                if self.body_start_page is None:
                    self.body_start_page = self.page
                self.current_chapter = txt
                disp_p = self.page - self.body_start_page + 1
                self.notify("TOCEntry", (0, txt, disp_p))
            elif sname == "SectionTitle":
                if self.body_start_page is None:
                    self.body_start_page = self.page
                disp_p = self.page - self.body_start_page + 1
                self.notify("TOCEntry", (1, txt, disp_p))


def on_cover(canvas, doc):
    pass  # Pure white academic cover


def on_frontmatter(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 10)
    canvas.setFillColor(DARK)
    # Cover is page 1; frontmatter starts at page 2 -> i, ii, iii...
    roman_idx = max(1, doc.page - 1)
    canvas.drawCentredString(PAGE_W / 2.0, 1.5 * cm, to_roman(roman_idx))
    canvas.restoreState()


def on_body(canvas, doc):
    canvas.saveState()
    if doc.body_start_page is None:
        doc.body_start_page = doc.page
    pnum = doc.page - doc.body_start_page + 1
    # Subtle academic running header
    canvas.setFont("Times-Italic", 8.8)
    canvas.setFillColor(GRAY)
    canvas.drawString(2.5 * cm, PAGE_H - 1.7 * cm, "EcoRestore Gen")
    canvas.drawRightString(PAGE_W - 2.5 * cm, PAGE_H - 1.7 * cm, "Rapport de projet · EMSI 5IA/DATA")
    canvas.setStrokeColor(colors.HexColor("#CCCCCC"))
    canvas.setLineWidth(0.4)
    canvas.line(2.5 * cm, PAGE_H - 1.85 * cm, PAGE_W - 2.5 * cm, PAGE_H - 1.85 * cm)
    # Centered bottom page number (classic LaTeX)
    canvas.setFont("Times-Roman", 10)
    canvas.setFillColor(DARK)
    canvas.drawCentredString(PAGE_W / 2.0, 1.5 * cm, str(pnum))
    canvas.restoreState()


def fig_img(name: str, max_w_cm: float = 15.6, max_h_cm: float = 8.8):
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


def booktabs(data, col_widths, bold_rows=None):
    """Authentic LaTeX booktabs table: toprule, midrule, bottomrule, zero vertical rules."""
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.8),
        ("LEADING", (0, 0), (-1, -1), 11.2),
        ("TEXTCOLOR", (0, 0), (-1, -1), DARK),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, DARK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.55, DARK),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, DARK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if bold_rows:
        for r in bold_rows:
            cmds.append(("FONTNAME", (0, r), (-1, r), "Times-Bold"))
    t.setStyle(TableStyle(cmds))
    return t


def build_report():
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = EMSIReportDoc(
        str(OUT_PDF),
        pagesize=A4,
        title="EcoRestore Gen — Rapport de Projet EMSI",
        author="Mahdi El Meskini, Saad Eddine Id-Haissoun",
    )

    frame_cover = Frame(2.5 * cm, 2.2 * cm, PAGE_W - 5.0 * cm, PAGE_H - 4.4 * cm, id="cover")
    frame_std = Frame(2.5 * cm, 2.3 * cm, PAGE_W - 5.0 * cm, PAGE_H - 4.7 * cm, id="std")

    doc.addPageTemplates([
        PageTemplate(id="Cover", frames=[frame_cover], onPage=on_cover),
        PageTemplate(id="Front", frames=[frame_std], onPage=on_frontmatter),
        PageTemplate(id="Body", frames=[frame_std], onPage=on_body),
    ])

    # Classic Academic Serif Styles
    s_cov_school = ParagraphStyle("CSchool", fontName="Times-Bold", fontSize=14.5, leading=19, alignment=TA_CENTER, textColor=DARK)
    s_cov_sub = ParagraphStyle("CSub", fontName="Times-Roman", fontSize=11, leading=16, alignment=TA_CENTER, textColor=GRAY)
    s_cov_rap = ParagraphStyle("CRap", fontName="Times-Bold", fontSize=13, leading=18, alignment=TA_CENTER, textColor=DARK, spaceBefore=12, spaceAfter=6)
    s_cov_title = ParagraphStyle("CTitle", fontName="Times-Bold", fontSize=24, leading=28, alignment=TA_CENTER, textColor=GREEN, spaceAfter=10)
    s_cov_desc = ParagraphStyle("CDesc", fontName="Times-Roman", fontSize=13, leading=18, alignment=TA_CENTER, textColor=DARK)
    s_cov_mod = ParagraphStyle("CMod", fontName="Times-Bold", fontSize=12, leading=17, alignment=TA_CENTER, textColor=DARK, spaceBefore=10, spaceAfter=4)
    s_cov_lbl = ParagraphStyle("CLbl", fontName="Times-Bold", fontSize=11.5, leading=15, textColor=GREEN)
    s_cov_val = ParagraphStyle("CVal", fontName="Times-Roman", fontSize=10.8, leading=15, textColor=DARK)

    s_front_h = ParagraphStyle("FrontH", fontName="Times-Bold", fontSize=20, leading=26, textColor=GREEN, spaceBefore=8, spaceAfter=18)
    s_chap_num = ParagraphStyle("ChapNum", fontName="Times-Roman", fontSize=11.5, leading=14, textColor=GREEN, spaceBefore=10, spaceAfter=4)
    s_chap = ParagraphStyle("ChapterTitle", fontName="Times-Bold", fontSize=19.5, leading=24, textColor=GREEN, spaceAfter=14)
    s_intro_h = ParagraphStyle("TOCIntro", fontName="Times-Bold", fontSize=19.5, leading=24, textColor=GREEN, spaceBefore=8, spaceAfter=14)
    s_sec = ParagraphStyle("SectionTitle", fontName="Times-Bold", fontSize=13, leading=17, textColor=GREEN, spaceBefore=14, spaceAfter=6)
    s_subsec = ParagraphStyle("SubsecTitle", fontName="Times-Bold", fontSize=11, leading=15, textColor=DARK, spaceBefore=10, spaceAfter=4)

    s_body = ParagraphStyle("Body", fontName="Times-Roman", fontSize=10.5, leading=15.0, textColor=DARK, alignment=TA_JUSTIFY, firstLineIndent=16, spaceAfter=6)
    s_body0 = ParagraphStyle("Body0", parent=s_body, firstLineIndent=0)
    s_bul = ParagraphStyle("Bul", fontName="Times-Roman", fontSize=10.3, leading=14.6, textColor=DARK, alignment=TA_JUSTIFY, leftIndent=18, firstLineIndent=-10, spaceAfter=4)
    s_eq = ParagraphStyle("Eq", fontName="Times-Italic", fontSize=10.5, leading=15, alignment=TA_CENTER, spaceBefore=6, spaceAfter=8, textColor=DARK)
    s_tcap = ParagraphStyle("TCap", fontName="Times-Roman", fontSize=9.3, leading=12, alignment=TA_CENTER, spaceBefore=8, spaceAfter=4, textColor=DARK)
    s_fcap = ParagraphStyle("FCap", fontName="Times-Roman", fontSize=9.2, leading=12, alignment=TA_CENTER, spaceBefore=4, spaceAfter=12, textColor=DARK)
    s_ref = ParagraphStyle("Ref", fontName="Times-Roman", fontSize=9.5, leading=13.5, textColor=DARK, alignment=TA_JUSTIFY, leftIndent=20, firstLineIndent=-20, spaceAfter=4)
    s_list_item = ParagraphStyle("ListItem", fontName="Times-Roman", fontSize=9.8, leading=14, textColor=DARK, spaceAfter=4)

    story = []

    # ==================== PAGE DE GARDE (EXACT EMSI CLASSIC STYLE) ====================
    story.append(HRFlowable(width="100%", thickness=1.4, color=GREEN, spaceAfter=18))
    story.append(Paragraph("ÉCOLE MAROCAINE DES SCIENCES DE<br/>L'INGÉNIEUR", s_cov_school))
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("EMSI", ParagraphStyle("e", parent=s_cov_sub, fontSize=12.5)))
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph("5ème année – IA / DATA<br/>Groupe 4", ParagraphStyle("g", parent=s_cov_sub, textColor=DARK)))
    story.append(Spacer(1, 1.3 * cm))

    story.append(HRFlowable(width="26%", thickness=1.1, color=GREEN, hAlign="CENTER", spaceAfter=14))
    story.append(Paragraph("RAPPORT DE PROJET", s_cov_rap))
    story.append(Paragraph("EcoRestore Gen", s_cov_title))
    story.append(Paragraph("Reconstruction des zones nuageuses<br/>dans les images satellitaires", s_cov_desc))
    story.append(Spacer(1, 0.9 * cm))
    story.append(HRFlowable(width="26%", thickness=1.1, color=GREEN, hAlign="CENTER", spaceAfter=14))

    story.append(Paragraph("Module : IA Générative Visuelle", s_cov_mod))
    story.append(Paragraph(
        "Modèles de diffusion conditionnels, Halo-Aware RePaint, Fine-Tuning perceptuel<br/>"
        "et Transfer Learning pour la restauration d'images Sentinel-2",
        ParagraphStyle("m2", parent=s_cov_sub, textColor=DARK, fontSize=10.5)
    ))
    story.append(Spacer(1, 2.2 * cm))

    story.append(HRFlowable(width="100%", thickness=0.7, color=GREEN, spaceAfter=12))
    auth_tbl = Table([
        [Paragraph("RÉALISÉ PAR", s_cov_lbl), Paragraph("ENCADRÉ PAR", s_cov_lbl)],
        [Paragraph("Mahdi El Meskini<br/>Saad Eddine Id-Haissoun", s_cov_val), Paragraph("Dr Oumayma Ouedrhiri", s_cov_val)],
    ], colWidths=[8.5 * cm, 7.5 * cm])
    auth_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(auth_tbl)
    story.append(HRFlowable(width="100%", thickness=0.7, color=GREEN, spaceBefore=6, spaceAfter=14))

    story.append(Paragraph("ANNÉE UNIVERSITAIRE", ParagraphStyle("ay", parent=s_cov_lbl, alignment=TA_CENTER, fontSize=10.5)))
    story.append(Paragraph("2026 – 2027", ParagraphStyle("ay2", parent=s_cov_val, alignment=TA_CENTER)))
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("Dépôt GitHub : https://github.com/saadid10/EcoRestore-Gen", ParagraphStyle("gh", parent=s_cov_sub, fontSize=9.2)))
    story.append(Spacer(1, 0.5 * cm))
    story.append(HRFlowable(width="100%", thickness=1.4, color=GREEN))

    # ==================== FRONTMATTER: TOC + LISTS ====================
    story.append(NextPageTemplate("Front"))
    story.append(PageBreak())

    story.append(Paragraph("Table des matières", s_front_h))
    toc = TableOfContents()
    toc.dotsMinLevel = 0
    toc.levelStyles = [
        ParagraphStyle(fontName="Times-Bold", fontSize=10.5, name="TOCHeading1", leftIndent=0, firstLineIndent=0, spaceBefore=7, leading=14, textColor=GREEN),
        ParagraphStyle(fontName="Times-Roman", fontSize=9.8, name="TOCHeading2", leftIndent=18, firstLineIndent=0, spaceBefore=2, leading=13, textColor=DARK),
    ]
    story.append(toc)

    story.append(PageBreak())
    story.append(Paragraph("Liste des tableaux", s_front_h))
    tables_list = [
        "TABLE 1.1 – Comparaison des grandes familles de méthodes de suppression de nuages",
        "TABLE 2.1 – Caractéristiques du jeu original SEN12MS-CR et du sous-ensemble retenu",
        "TABLE 2.2 – Caractéristiques du jeu complémentaire EuroSAT RGB",
        "TABLE 2.3 – Défauts identifiés dans l'archive brute et conséquences sur l'apprentissage",
        "TABLE 2.4 – Récapitulatif des 8 étapes de nettoyage et de prétraitement",
        "TABLE 2.5 – Risques de fuite de données (data leakage) et mesures appliquées",
        "TABLE 2.6 – Effectifs des partitions finales et répartition par strate de couverture",
        "TABLE 2.7 – Organisation et contenu des archives du jeu de données généré",
        "TABLE 4.1 – Résultats de la Phase 1 sur le protocole Contrôlé (N = 300, IC 95 %)",
        "TABLE 4.2 – Résultats stratifiés par taux de couverture nuageuse (protocole Contrôlé)",
        "TABLE 4.3 – Résultats de la Phase 1 sur le protocole Réaliste multi-temporel (N = 300)",
        "TABLE 5.1 – Benchmark multi-familles et impact de Halo-Aware RePaint & Fine-Tuning (Phase 2)",
        "TABLE 6.1 – Tableau récapitulatif complet des 10 méthodes évaluées (Phase 1 → Phase 3)",
        "TABLE 6.2 – Généralisation sur le protocole Réaliste multi-dates (Phases 2 & 3, N = 300)",
        "TABLE 6.3 – Impact environnemental : restauration de l'indice de végétation NGRDI et ExG",
        "TABLE 7.1 – Inventaire des ressources de calcul GPU consommées sur RTX 4050 (6 Go)",
    ]
    for tl in tables_list:
        story.append(Paragraph(tl, s_list_item))

    story.append(PageBreak())
    story.append(Paragraph("Table des figures", s_front_h))
    figs_list = [
        "Figure 2.1 – Pipeline de préparation des données SEN12MS-CR (avant/après, sans resize)",
        "Figure 2.2 – Vérification visuelle du détecteur spectral de nuages sur les trois strates",
        "Figure 2.3 – Répartition géographique par ROI et distribution des couvertures nuageuses",
        "Figure 3.1 – Architecture du U-Net conditionnel v-prediction (4,70 M paramètres)",
        "Figure 3.2 – Courbes de convergence de l'entraînement des Variantes A, B et C",
        "Figure 4.1 – Comparaison qualitative de l'ablation Phase 1 (protocole Contrôlé)",
        "Figure 4.2 – Métriques par strate de couverture nuageuse et calibration d'incertitude",
        "Figure 4.3 – Audit de mémorisation par plus proches voisins (espace ResNet-18 512-D)",
        "Figure 4.4 – Analyse critique des cas limites (>80 % nuages, ombres, neige hivernale)",
        "Figure 5.1 – Benchmark visuel multi-familles : Telea, UNet-L1, Pix2Pix cGAN, DDPM et Halo-RePaint",
        "Figure 5.2 – Progression quantitative Phase 1 → Phase 2 (EuroSAT, FID-512, PSNR)",
        "Figure 6.1 – Suite XAI (Trajectoire DDIM, Grad-CAM EuroSAT, Calibration 5 quintiles, NGRDI)",
        "Figure 6.2 – Récupération par classe EuroSAT et généralisation Réaliste multi-dates",
        "Figure 6.3 – Restauration multi-échelle sans couture d'une scène Sentinel-2 256×256 (2,56 km)",
    ]
    for fl in figs_list:
        story.append(Paragraph(fl, s_list_item))

    # ==================== INTRODUCTION GENERALE ====================
    story.append(NextPageTemplate("Body"))
    story.append(PageBreak())
    story.append(Paragraph("Introduction générale", s_intro_h))
    story.append(Paragraph(
        "L'observation optique de la Terre par satellite, portée notamment par la mission européenne Copernicus Sentinel-2 à une résolution spatiale native de 10 mètres par pixel, constitue un levier majeur pour le suivi agricole, la gestion forestière, la cartographie urbaine et la surveillance des ressources hydriques. Toutefois, les capteurs optiques sont intrinsèquement tributaires des conditions météorologiques : plus de 55 % des acquisitions satellitaires mondiales sont partiellement ou totalement obstruées par les nuages. La suppression de nuages (<i>cloud removal</i>) dans une image optique unique représente ainsi un problème inverse fondamentalement mal posé, dans la mesure où une occultation opaque détruit le signal réfléchi par le sol et autorise une infinité de reconstructions plausibles compatibles avec le contexte environnant.",
        s_body
    ))
    story.append(Paragraph(
        "Le projet <b>EcoRestore Gen</b> (Fiche 08 du module <i>Intelligence Artificielle Générative Visuelle</i>) aborde ce défi selon une démarche d'ingénierie progressive et rigoureuse structurée en trois phases complémentaires. La <b>Phase 1</b> établit des fondations scientifiques irréprochables : reconstruction d'un pipeline de données garanti sans fuite géographique (0 % <i>data leakage</i>) par séparation stricte par région d'intérêt (ROI) et recadrage natif 64×64 sans redimensionnement destructif, suivie de la conception et de l'entraînement depuis zéro d'un modèle de diffusion probabiliste conditionnel (DDPM) en paramétrisation de vitesse (<i>v-prediction</i>) décliné en trois variantes d'ablation (A, B et C).",
        s_body
    ))
    story.append(Paragraph(
        "La <b>Phase 2</b> élargit l'étude aux grandes familles de l'intelligence artificielle générative visuelle en entraînant sous le même budget exact un réseau convolutif déterministe (<b>UNet-L1</b>) et un réseau antagoniste conditionnel (<b>Pix2Pix cGAN</b> à discriminateur PatchGAN spectralement normalisé). Elle introduit également deux contributions techniques majeures : l'algorithme <b>Halo-Aware RePaint</b>, qui résout l'échec du RePaint standard face aux halos translucides de cirrus satellitaires, ainsi qu'un <b>fine-tuning perceptuel (Variante D)</b> combinant la perte perceptuelle AlexNet LPIPS et une perte de gradients Sobel pondérées par le rapport signal-sur-bruit (SNR).",
        s_body
    ))
    story.append(Paragraph(
        "Enfin, la <b>Phase 3</b> porte le projet au niveau d'un système d'ingénierie prêt pour le déploiement : intégration d'un <b>Transfer Learning ImageNet (ResNet-18 U-Net)</b> à dégel progressif et d'une architecture <b>Hybride Two-Stage</b> combinant précision sémantique et incertitude épistémique, évaluation de l'impact environnemental sur l'indice de végétation <b>NGRDI</b>, explicabilité complète par <b>Grad-CAM</b> et trajectoire de débruitage, extension sans réentraînement aux scènes larges <b>256×256 (2,56 km × 2,56 km)</b> par fenêtre cosinus de Hann 2D, conteneurisation <b>Docker</b> et déploiement de l'application web interactive temps réel <b>EcoRestore Studio v2</b>.",
        s_body
    ))

    # ==================== CHAPITRE 1 ====================
    story.append(PageBreak())
    story.append(Paragraph("Chapitre 1", s_chap_num))
    story.append(Paragraph("1  Contexte et état de l'art", s_chap))

    story.append(Paragraph("1.1 Problématique et objectifs", s_sec))
    story.append(Paragraph(
        "Comment reconstruire fidèlement les régions masquées par les nuages dans une image satellitaire optique tout en préservant strictement les pixels déjà observables et en quantifiant la confiance accordée à chaque zone reconstruite ? La difficulté croît de manière non linéaire avec le taux de nébulosité : au-delà de 60 % de couverture, l'information contextuelle se raréfie et le risque d'hallucination géographiquement erronée augmente fortement. Une reconstruction visuellement séduisante peut ainsi masquer une erreur sémantique critique pour un analyste SIG ou un système de classification de l'occupation du sol.",
        s_body
    ))
    story.append(Paragraph("Ce travail poursuit cinq objectifs complémentaires :", s_body0))
    for b in [
        "1. <b>Restauration fidèle et préservation des zones claires :</b> reconstituer la radiométrie et les textures sous les nuages sans altérer les régions non occultées.",
        "2. <b>Comparaison équitable multi-familles :</b> confronter sur un même protocole strict l'inpainting classique (Telea), un CNN déterministe (UNet-L1), un GAN conditionnel (Pix2Pix), la diffusion conditionnelle (DDPM + Halo-Aware RePaint), le fine-tuning perceptuel et le Transfer Learning.",
        "3. <b>Utilité applicative et environnementale :</b> mesurer la préservation du sens sémantique via un classifieur EuroSAT gelé (3 graines) et la fidélité d'un indice de végétation réel (NGRDI).",
        "4. <b>Fiabilité, explicabilité et anti-mémorisation :</b> fournir une carte d'incertitude épistémique calibrée, des explications visuelles Grad-CAM et vérifier l'absence de mémorisation des données d'entraînement.",
        "5. <b>Passage à l'échelle et industrialisation :</b> étendre l'inférence aux scènes larges 256×256 et livrer un démonstrateur web interactif temps réel conteneurisé sous Docker."
    ]:
        story.append(Paragraph(b, s_bul))

    story.append(Paragraph("1.2 État de l'art et choix des méthodes génératives", s_sec))
    story.append(Paragraph(
        "Les approches de suppression de nuages en télédétection se répartissent en quatre familles historiques, synthétisées dans le Tableau 1.1. L'inpainting par équations aux dérivées partielles (Telea [1]) propage les gradients depuis les frontières du masque ; rapide et sans apprentissage, il s'effondre dès que le nuage dépasse quelques pixels, produisant des aplats flous. Les réseaux antagonistes conditionnels tels que Pix2Pix [2] et McGAN [3] améliorent nettement le réalisme haute fréquence grâce à un discriminateur PatchGAN, mais restent exposés à l'instabilité adversariale (<i>mode collapse</i>) et ne fournissent aucune mesure native d'incertitude.",
        s_body
    ))
    story.append(Paragraph(
        "Les architectures résiduelles multi-modales comme DSen2-CR [4], développées avec le corpus SEN12MS-CR [11], fusionnent le radar Sentinel-1 (SAR, insensible aux nuages) avec l'optique Sentinel-2, mais imposent la disponibilité systématique d'acquisitions radar co-registrées. Plus récemment, les modèles de diffusion probabilistes (DDPM [5], DDIM [6], Palette [7], DiffCR [10]) stabilisés par la paramétrisation en vitesse <i>v-prediction</i> [8] et l'inpainting harmonisé RePaint [9] ont démontré une stabilité d'entraînement remarquable, une couverture de modes supérieure et une capacité naturelle à estimer l'incertitude par tirages stochastiques multiples.",
        s_body
    ))

    story.append(Paragraph("TABLE 1.1 – Comparaison des grandes familles de méthodes de suppression de nuages", s_tcap))
    story.append(booktabs([
        ["Méthode", "Famille / Architecture", "Modalité", "Forces principales", "Limites identifiées"],
        ["Telea (2004) [1]", "PDE Fast Marching", "Optique RGB", "Très rapide, sans apprentissage", "Flou sévère sur masques étendus"],
        ["Pix2Pix (2017) [2]", "GAN Conditionnel", "Optique RGB", "Textures nettes, inférence 1 pas", "Instabilité, pas d'incertitude"],
        ["McGAN (2017) [3]", "GAN Multispectral", "RGB + NIR", "Bonne suppression des voiles fins", "Faible sous nuages épais >60 %"],
        ["DSen2-CR (2020) [4]", "ResNet Profond", "Opt. + SAR", "Forte géométrie sous nuages", "Déterministe ; dépend du radar"],
        ["Palette / DDPM [5,7]", "Diffusion (ε-pred)", "Optique RGB", "Stable, incertitude stochastique", "Dérive chromatique en ε-pred"],
        ["EcoRestore Gen", "DDPM(v)+RePaint+TL", "Optique RGB", "28,94 dB · FID 0,051 · XAI · Studio", "RGB seul sous >80 % opaque"],
    ], [3.0 * cm, 3.0 * cm, 2.2 * cm, 3.9 * cm, 3.9 * cm], bold_rows=[6]))

    story.append(Paragraph("1.3 Architecture évolutive en trois phases", s_sec))
    story.append(Paragraph(
        "Afin d'isoler rigoureusement l'apport de chaque technique, notre méthodologie progresse en trois phases cumulatives : la <b>Phase 1</b> établit un socle DDPM conditionnel entraîné depuis zéro (Variantes A, B, C) ; la <b>Phase 2</b> introduit les baselines concurrentes (UNet-L1, Pix2Pix cGAN), notre algorithme <b>Halo-Aware RePaint</b> et le <b>fine-tuning perceptuel (Variante D)</b> ; la <b>Phase 3</b> ajoute le <b>Transfer Learning ImageNet (ResNet-18)</b>, la fusion <b>Hybride Two-Stage</b>, l'explicabilité <b>Grad-CAM</b>, l'évaluation environnementale <b>NGRDI</b>, le stitching <b>256×256</b> et le déploiement <b>Docker / EcoRestore Studio</b>.",
        s_body
    ))

    # ==================== CHAPITRE 2 ====================
    story.append(PageBreak())
    story.append(Paragraph("Chapitre 2", s_chap_num))
    story.append(Paragraph("2  Données, nettoyage et prétraitement", s_chap))

    story.append(Paragraph("2.1 Jeux de données originaux", s_sec))
    story.append(Paragraph(
        "Notre protocole s'appuie sur deux jeux de données scientifiques publics complémentaires, tous deux issus de la mission européenne Sentinel-2 à la résolution native de 10 m/pixel, garantissant une cohérence physique et géométrique parfaite.",
        s_body
    ))
    story.append(Paragraph("TABLE 2.1 – Caractéristiques du jeu original SEN12MS-CR et du sous-ensemble retenu", s_tcap))
    story.append(booktabs([
        ["Propriété", "Description détaillée"],
        ["Source & Référence", "SEN12MS-CR — P. Ebel et al., IEEE TGRS, vol. 59, no. 7, 2021 [11] (TUM / DLR, licence CC BY 4.0)"],
        ["Lien officiel", "https://mediatum.ub.tum.de/1554803  (copie de travail hiver : archive 10,4 Go)"],
        ["Sous-ensemble retenu", "Saison ROIs2017_winter — 27 régions d'intérêt (ROIs) géographiquement disjointes"],
        ["Bandes & Résolution", "Sentinel-2 L1C RGB : B4 (665 nm), B3 (560 nm), B2 (490 nm) à 10 m/pixel natif"],
        ["Dynamique brute", "Nombres numériques TOA : DN ∈ [0, 10 000] (plus de 99,3 % du sol clair sous 3 000 DN)"],
    ], [4.2 * cm, 11.8 * cm]))

    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("TABLE 2.2 – Caractéristiques du jeu complémentaire EuroSAT RGB", s_tcap))
    story.append(booktabs([
        ["Propriété", "Description détaillée"],
        ["Source & Référence", "EuroSAT RGB — P. Helber et al., IEEE JSTARS, vol. 12, no. 7, 2019 [12] (licence MIT)"],
        ["Volume & Format", "27 000 tuiles Sentinel-2 RGB de taille native 64×64 pixels à 10 m/pixel"],
        ["10 classes d'occupation", "AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake"],
        ["Rôle dans le projet", "Entraîner un juge sémantique ResNet-18 gelé (3 graines : 42, 123, 456 → 98,60 % ± 0,06 % val accuracy), totalement indépendant de SEN12MS-CR et jamais inclus dans la perte du générateur."],
    ], [4.2 * cm, 11.8 * cm]))

    story.append(Paragraph("2.2 Diagnostic de l'archive brute", s_sec))
    story.append(Paragraph(
        "L'audit préalable de l'archive brute de travail (123 445 fichiers .npz en 128×128 px) a mis en évidence six défauts majeurs rendant tout entraînement direct scientifiquement invalide (Tableau 2.3).",
        s_body
    ))
    story.append(Paragraph("TABLE 2.3 – Défauts identifiés dans l'archive brute et conséquences", s_tcap))
    story.append(booktabs([
        ["#", "Défaut constaté dans l'archive brute", "Conséquence si non corrigé"],
        ["D1", "Tuiles claires et nuageuses mélangées sans appariement", "Impossible d'apprendre p(x_clair | y_nuageux) ni de calculer une vérité terrain"],
        ["D2", "Division brute DN/10 000 (sol clair dans [0,04 ; 0,19])", "Images quasi noires, dynamique écrasée, gradients instables"],
        ["D3", "Masque naïf par seuil de luminosité (> 0,2)", "Confond nuages blancs, sols nus brillants et surfaces réfléchissantes"],
        ["D4", "Déséquilibre sévère : 83 % de tuiles avec < 30 % nuages", "Modèle biaisé vers les cas faciles, évaluation trompeuse"],
        ["D5", "Références « claires » contenant des nuages résiduels", "Le modèle apprendrait à reproduire des nuages sur ses cibles"],
        ["D6", "Taille 128×128 incompatible avec EuroSAT (64×64)", "Imposerait un redimensionnement (resize) destructif et pixelisant"],
    ], [0.8 * cm, 6.8 * cm, 8.4 * cm]))

    story.append(Paragraph("2.3 Pipeline de nettoyage et de prétraitement (8 étapes)", s_sec))
    story.append(Paragraph(
        "L'ensemble du nettoyage a été codé de manière reproductible dans <i>scripts/prepare_paired_dataset.py</i>. Un point méthodologique fondamental est l'<b>absence totale de redimensionnement destructif (zéro resize)</b> : nous extrayons des quadrants natifs 64×64 pixels (empreinte au sol de 640 m × 640 m), conservant intacte la résolution de 10 m/pixel tout en assurant une compatibilité native avec le classifieur aval EuroSAT.",
        s_body
    ))
    story.append(Paragraph("TABLE 2.4 – Récapitulatif des 8 étapes de nettoyage et justifications", s_tcap))
    story.append(booktabs([
        ["Étape", "Technique appliquée", "Justification scientifique"],
        ["1. Appariement", "Jointure exacte (ROI, patch_id, x, y)", "33 339 train / 8 031 val / 11 669 test paires exactes"],
        ["2. Recadrage", "2 quadrants natifs 64×64 / tuile (0 resize)", "Préserve 10 m/px ; diversité géographique ; format EuroSAT"],
        ["3. Filtrage", "Rejet références > 2 % nuages ou max < 0,05", "Garantit des cibles d'apprentissage propres"],
        ["4. Radiométrie", "Clipping fixe [0, 3200] DN → [0,1] → [-1,1]", "Standard ESA True-Color / EuroSAT ; bornes fixes = 0 fuite"],
        ["5. Masque M", "Luminance bleue (0,6·moy+0,4·B2) + Sat<0,45 + Morpho", "Rejette sols brillants ; τ=0,20 sur Val (IoU=0,599, 0,69% FP)"],
        ["6. Stratification", "Équilibrage <30 %, 30–60 %, >60 % (exclu <5%, >96%)", "Corrige le biais des 83 % de cas faciles"],
        ["7. 2 Protocoles", "Contrôlé (nuages réels α,v) + Réaliste (multi-dates)", "Vérité terrain exacte + validation opérationnelle réelle"],
        ["8. Augmentation", "Groupe diédral D4 (rotations 90° + flips, train seul)", "Invariance d'orientation nadir ×8 sans interpolation"],
    ], [2.5 * cm, 6.2 * cm, 7.3 * cm]))

    story.append(KeepTogether([
        fig_img("fig_data_prep_pipeline.png", max_w_cm=15.8, max_h_cm=5.0),
        Paragraph("Figure 2.1 – Pipeline de préparation (avant/après) : brut sombre → écrêtage [0, 3200] + crop 64×64 → détecteur spectral → masque M → référence claire.", s_fcap)
    ]))
    story.append(KeepTogether([
        fig_img("fig1_cloud_mask_verification.png", max_w_cm=15.0, max_h_cm=6.8),
        Paragraph("Figure 2.2 – Vérification visuelle du détecteur spectral de nuages (τ = 0,20) sur les trois strates de couverture.", s_fcap)
    ]))

    story.append(Paragraph("2.4 Contrôle strict des fuites de données (data leakage)", s_sec))
    story.append(Paragraph(
        "En télédétection, le découpage aléatoire de tuiles voisines engendre une fuite spatiale sévère qui gonfle artificiellement les scores. Nous avons verrouillé et vérifié programmatiquement l'ensemble des barrières anti-fuite (Tableau 2.5) : 18 ROIs en entraînement (66,7 %), 4 ROIs en validation (14,8 %) et 5 ROIs tenues à l'écart en test (18,5 %), avec intersection strictement vide.",
        s_body
    ))
    story.append(Paragraph("TABLE 2.5 – Risques de data leakage et mesures de contrôle vérifiées", s_tcap))
    story.append(booktabs([
        ["Risque identifié", "Traitement appliqué et vérifié"],
        ["Fuite géographique entre tuiles", "Séparation par ROI entière avant découpage (18 / 4 / 5 ROIs) ; 0 tuile commune vérifiée par script."],
        ["Fuite des couches nuageuses (Contrôlé)", "Banque de nuages construite indépendamment par partition : nuages du test issus à 100 % des ROIs de test."],
        ["Fuite d'hyperparamètres (τ, checkpoint)", "Seuil τ = 0,20 et meilleurs checkpoints sélectionnés exclusivement sur la validation."],
        ["Fuite de normalisation", "Bornes radiométriques physiques fixes [0, 3200] DN, aucune statistique calculée sur le test."],
        ["Fuite du juge sémantique aval", "ResNet-18 entraîné séparément sur EuroSAT, gelé et jamais intégré dans la perte d'entraînement."],
    ], [5.2 * cm, 10.8 * cm]))

    story.append(KeepTogether([
        fig_img("fig2_roi_and_coverage_distribution.png", max_w_cm=15.2, max_h_cm=5.8),
        Paragraph("Figure 2.3 – Répartition des tuiles par ROI disjointe et distribution équilibrée de la couverture nuageuse.", s_fcap)
    ]))

    story.append(Paragraph("2.5 Effectifs finaux et jeu de données généré", s_sec))
    story.append(Paragraph("TABLE 2.6 – Effectifs des partitions finales par protocole et par strate", s_tcap))
    story.append(booktabs([
        ["Partition", "Protocole", "Total", "< 30 %", "30 – 60 %", "> 60 %"],
        ["Train (17 ROIs actives / 18)", "Réaliste / Contrôlé", "5 400 / 5 400", "1 800 / 2 072", "1 800 / 1 569", "1 800 / 1 759"],
        ["Validation (4 ROIs)", "Réaliste / Contrôlé", "450 / 450", "150 / 171", "150 / 134", "150 / 145"],
        ["Test (5 ROIs inédites)", "Réaliste / Contrôlé", "600 / 600", "200 / 205", "200 / 184", "200 / 211"],
    ], [4.5 * cm, 3.2 * cm, 2.4 * cm, 2.0 * cm, 2.0 * cm, 1.9 * cm]))

    story.append(Paragraph(
        "À l'issue de l'inférence sur les 5 ROIs de test, le <b>jeu de données généré</b> est publié dans le dépôt GitHub (<i>results/generated_restorations/</i>). Il comprend <b>150 restaurations organisées</b> (2 protocoles × 3 strates × 25 tuiles = <b>303 fichiers</b>) : chaque exemple inclut l'image PNG restaurée et une archive compressée <i>_bundle.npz</i> contenant les tableaux <i>restored</i> (moyenne de K=5 tirages), <i>uncertainty_var</i> (variance épistémique), <i>cloudy</i>, <i>clear_ref</i> et <i>mask</i>, accompagnés des fichiers <i>metadata.json</i> et <i>README.md</i>.",
        s_body
    ))
    story.append(Paragraph("TABLE 2.7 – Contenu de chaque archive *_bundle.npz du jeu généré", s_tcap))
    story.append(booktabs([
        ["Clé NumPy", "Forme", "Type", "Description"],
        ["restored", "(3, 64, 64)", "float32 [0, 1]", "Image restaurée (moyenne a posteriori sur K = 5 tirages DDIM)"],
        ["uncertainty_var", "(3, 64, 64)", "float32", "Carte d'incertitude épistémique (variance pixel à pixel)"],
        ["cloudy", "(3, 64, 64)", "float32 [0, 1]", "Observation satellitaire nuageuse d'entrée"],
        ["clear_ref", "(3, 64, 64)", "float32 [0, 1]", "Référence claire appariée (pour évaluation uniquement)"],
        ["mask", "(1, 64, 64)", "uint8 {0, 1}", "Masque binaire de nuages M produit par le détecteur calibré"],
    ], [3.2 * cm, 2.5 * cm, 2.7 * cm, 7.6 * cm]))

    # ==================== CHAPITRE 3 ====================
    story.append(PageBreak())
    story.append(Paragraph("Chapitre 3", s_chap_num))
    story.append(Paragraph("3  Architecture DDPM conditionnelle et ablation (Phase 1)", s_chap))

    story.append(Paragraph("3.1 Diffusion directe, inverse et paramétrisation v-prediction", s_sec))
    story.append(Paragraph(
        "Soit x<sub>0</sub> ∈ [-1, 1]<sup>3×64×64</sup> la tuile claire cible et <i>c</i> le tenseur de conditionnement. Le processus direct ajoute progressivement un bruit gaussien sur T = 1 000 étapes selon un calendrier cosinus (ᾱ<sub>t</sub> = Π<sub>s=1..t</sub> (1 − β<sub>s</sub>)) :",
        s_body
    ))
    story.append(Paragraph("q(x<sub>t</sub> | x<sub>0</sub>) = N(x<sub>t</sub> ; √A<sub>t</sub> x<sub>0</sub>, (1 − A<sub>t</sub>)I)     avec  A<sub>t</sub> = Π<sub>s=1..t</sub>(1 − β<sub>s</sub>)", s_eq))
    story.append(Paragraph(
        "Nos premières expériences en prédiction de bruit standard (<i>ε-prediction</i>) ont mis en évidence une dérive chromatique basse fréquence plafonnant autour de 12,8 dB PSNR. Conformément à Salimans et Ho [8], l'adoption de la <b>paramétrisation en vitesse (v-prediction)</b> stabilise simultanément les régimes à fort et faible bruit :",
        s_body
    ))
    story.append(Paragraph("v<sub>t</sub> = √A<sub>t</sub> ε − √(1 − A<sub>t</sub>) x<sub>0</sub> ,      x<sub>0</sub><sup>pred</sup> = √A<sub>t</sub> x<sub>t</sub> − √(1 − A<sub>t</sub>) v<sub>θ</sub>(x<sub>t</sub>, t, c)", s_eq))

    story.append(Paragraph("3.2 U-Net conditionnel (4,70 M) et étude d'ablation A / B / C", s_sec))
    story.append(Paragraph(
        "Le réseau v<sub>θ</sub> est un <b>U-Net conditionnel de 4,70 millions de paramètres entraîné depuis zéro</b> (canaux de base 32, multiplicateurs [1, 2, 4, 4], normalisation GroupNorm, activations SiLU, modulation temporelle <b>FiLM</b> et blocs de <b>Self-Attention multi-têtes aux résolutions 16×16 et 8×8</b> permettant aux régions occultées d'agréger le contexte global des zones claires). Trois variantes sont entraînées sous un budget strictement identique (4 500 pas × batch 32 ≈ 26,7 époques, AdamW, FP16, EMA 0,996) :",
        s_body
    ))
    for b in [
        "• <b>Variante A (Baseline) :</b> Entrée 6 canaux [x<sub>t</sub>, I<sub>nuageux</sub>], perte MSE pure sur v<sub>t</sub>.",
        "• <b>Variante B (+ Masque M) :</b> Entrée 7 canaux [x<sub>t</sub>, I<sub>nuageux</sub>, M], informe explicitement le U-Net des frontières nuageuses.",
        "• <b>Variante C (+ Masque M + L<sub>pres</sub>) :</b> Entrée 7 canaux avec ajout de la perte L1 de préservation hors masque L<sub>pres</sub> = Σ<sub>p</sub>(1 − M<sub>p</sub>)|x<sub>0,p</sub><sup>pred</sup> − x<sub>0,p</sub>| / (Σ<sub>p</sub>(1 − M<sub>p</sub>) + ε) pondérée par λ<sub>pres</sub> = 2,0."
    ]:
        story.append(Paragraph(b, s_bul))

    story.append(KeepTogether([
        fig_img("fig0_architecture_diagram.png", max_w_cm=15.6, max_h_cm=7.0),
        Paragraph("Figure 3.1 – Architecture du U-Net conditionnel v-prediction (4,70 M paramètres, Self-Attention 16×16 & 8×8, DDIM-40, K = 5).", s_fcap)
    ]))
    story.append(KeepTogether([
        fig_img("fig3_training_convergence.png", max_w_cm=15.0, max_h_cm=5.2),
        Paragraph("Figure 3.2 – Courbes de convergence des pertes d'entraînement et de validation pour les Variantes A, B et C.", s_fcap)
    ]))

    # ==================== CHAPITRE 4 ====================
    story.append(PageBreak())
    story.append(Paragraph("Chapitre 4", s_chap_num))
    story.append(Paragraph("4  Résultats expérimentaux de la Phase 1", s_chap))

    story.append(Paragraph("4.1 Protocole contrôlé et analyse stratifiée (N = 300)", s_sec))
    story.append(Paragraph(
        "L'évaluation porte sur N = 300 tuiles de test stratifiées (100 par strate) issues des 5 ROIs tenues à l'écart, avec intervalles de confiance à 95 % calculés par bootstrap (1 000 rééchantillonnages). L'échantillonnage utilise DDIM à 40 pas (η = 0,5, K = 5 tirages stochastiques indépendants, ~43,3 ms/tirage sur RTX 4050).",
        s_body
    ))
    story.append(Paragraph("TABLE 4.1 – Résultats de la Phase 1 sur le protocole Contrôlé (N = 300, IC 95 %)", s_tcap))
    story.append(booktabs([
        ["Méthode", "PSNR_c (dB) [IC 95 %]", "SSIM_c", "MAE_out", "LPIPS", "Accord EuroSAT", "Pearson r"],
        ["Observation nuageuse", "6,16 [5,93 ; 6,38]", "0,2188", "0,0651", "0,4585", "22,22 ± 2,08 %", "—"],
        ["Telea (Classique) [1]", "13,46 [13,06 ; 13,85]", "0,5254", "0,0659", "0,3880", "29,11 ± 3,36 %", "—"],
        ["Variante A (Base)", "25,91 [25,42 ; 26,34]", "0,7253", "0,0246", "0,1834", "44,11 ± 2,51 %", "+0,5585"],
        ["Variante B (+ M)", "25,98 [25,53 ; 26,41]", "0,7268", "0,0244", "0,1839", "43,22 ± 0,83 %", "+0,6747"],
        ["Variante C (+ M + L_pres)", "26,14 [25,79 ; 26,50]", "0,7110", "0,0213", "0,1932", "45,00 ± 1,25 %", "+0,5203"],
    ], [3.9 * cm, 3.1 * cm, 1.45 * cm, 1.55 * cm, 1.45 * cm, 2.75 * cm, 1.8 * cm], bold_rows=[5]))

    story.append(Paragraph(
        "La Variante C domine sur le PSNR intra-nuage (<b>26,14 dB</b>, soit <b>+12,68 dB</b> sur Telea), réduit l'erreur hors nuages MAE<sub>out</sub> de <b>13,4 %</b> globalement et de <b>21,6 %</b> sous forte nébulosité (&gt;60 %, Tableau 4.2), et atteint <b>45,00 %</b> d'accord EuroSAT (soit <b>×4,5</b> face à l'entrée nuageuse au-delà de 60 % de nuages : 33,33 % contre 7,33 %).",
        s_body
    ))
    story.append(Paragraph("TABLE 4.2 – Résultats stratifiés par couverture nuageuse (Protocole Contrôlé)", s_tcap))
    story.append(booktabs([
        ["Strate", "Méthode", "PSNR_c (dB)", "MAE_out", "Accord EuroSAT (%)"],
        ["< 30 %", "Telea / Var. A / Var. C", "13,14 / 26,77 / 26,37", "0,0299 / 0,0194 / 0,0182", "49,00 / 58,00 / 58,00"],
        ["30 – 60 %", "Telea / Var. A / Var. C", "14,02 / 26,16 / 26,31", "0,0556 / 0,0220 / 0,0195", "23,33 / 43,67 / 43,67"],
        ["> 60 %", "Telea / Var. A / Var. C", "13,23 / 24,78 / 25,74", "0,1122 / 0,0325 / 0,0262", "15,00 / 30,67 / 33,33"],
    ], [2.4 * cm, 4.0 * cm, 3.3 * cm, 3.2 * cm, 3.1 * cm]))

    story.append(KeepTogether([
        fig_img("fig4_qualitative_ablation_controlled.png", max_w_cm=15.8, max_h_cm=6.8),
        Paragraph("Figure 4.1 – Comparaison qualitative de l'ablation Phase 1 sur les trois strates de couverture nuageuse.", s_fcap)
    ]))
    story.append(KeepTogether([
        fig_img("fig6_metrics_by_cloud_coverage.png", max_w_cm=15.0, max_h_cm=7.2),
        Paragraph("Figure 4.2 – Évolution des métriques par strate de couverture et corrélation incertitude-erreur.", s_fcap)
    ]))

    story.append(Paragraph("4.2 Protocole réaliste, audit de mémorisation et cas limites", s_sec))
    story.append(Paragraph(
        "Sur le protocole Réaliste multi-dates (Tableau 4.3), les variations naturelles d'illumination et d'enneigement entre deux dates d'acquisition créent un plancher d'erreur hors nuages (MAE<sub>out</sub> = 0,1601 sur l'entrée nuageuse). Nos DDPM maintiennent néanmoins <b>21,88–22,29 dB</b> (+9,6 dB vs Telea) et doublent l'accord EuroSAT (33,56 % pour B vs 16,89 % nuageux). Les Variantes A et B devancent légèrement C sur ce protocole car L<sub>pres</sub> ancre les zones claires à la radiométrie de la date nuageuse.",
        s_body
    ))
    story.append(Paragraph("TABLE 4.3 – Résultats de la Phase 1 sur le protocole Réaliste multi-temporel (N = 300)", s_tcap))
    story.append(booktabs([
        ["Méthode", "PSNR_c (dB)", "SSIM_c", "LPIPS", "Accord EuroSAT (%)"],
        ["Observation nuageuse", "6,28", "0,2440", "0,4928", "16,89 ± 2,01"],
        ["Telea (Classique)", "12,72", "0,5467", "0,4048", "21,89 ± 0,87"],
        ["Variante A (Base)", "22,29", "0,6945", "0,3056", "33,00 ± 2,05"],
        ["Variante B (+ M)", "22,00", "0,6803", "0,3096", "33,56 ± 2,08"],
        ["Variante C (+ M + L_pres)", "21,88", "0,6624", "0,3304", "29,78 ± 2,01"],
    ], [4.6 * cm, 2.7 * cm, 2.5 * cm, 2.5 * cm, 3.7 * cm]))

    story.append(Paragraph(
        "Enfin, l'audit de mémorisation dans l'espace 512-D du ResNet-18 gelé (Figure 4.3) mesure une similarité cosinus maximale moyenne de <b>0,9907</b>, strictement inférieure au seuil de validation (0,9986), confirmant <b>0,00 % de quasi-doublons</b>. L'examen des cas limites (Figure 4.4) identifie quatre limites intrinsèques de la Phase 1 : occultation extrême (&gt;80 %), halos d'ombres de nuages, ambiguïté neige/nuage en RGB pur, et lissage résiduel des textures fines motivant la Phase 2.",
        s_body
    ))
    story.append(KeepTogether([
        fig_img("fig7_nearest_neighbors_memorization.png", max_w_cm=14.6, max_h_cm=5.4),
        Paragraph("Figure 4.3 – Audit de mémorisation : plus proches voisins dans l'espace ResNet-18 512-D (0,00 % quasi-doublons).", s_fcap)
    ]))
    story.append(KeepTogether([
        fig_img("fig8_failure_cases_analysis.png", max_w_cm=14.6, max_h_cm=5.4),
        Paragraph("Figure 4.4 – Analyse critique des cas limites (occultation >80 %, ombres portées et confusion neige/nuage).", s_fcap)
    ]))

    # ==================== CHAPITRE 5 ====================
    story.append(PageBreak())
    story.append(Paragraph("Chapitre 5", s_chap_num))
    story.append(Paragraph("5  Benchmark multi-familles, Halo-Aware RePaint et fine-tuning perceptuel (Phase 2)", s_chap))

    story.append(Paragraph("5.1 Comparaison équitable : UNet-L1 et Pix2Pix cGAN", s_sec))
    story.append(Paragraph(
        "Une limite fréquente des projets académiques est de comparer un modèle de diffusion uniquement à une méthode non-IA (Telea). Pour positionner rigoureusement notre approche au sein du programme d'<i>IA Générative Visuelle</i>, nous avons implémenté et entraîné depuis zéro (<i>models/baselines.py</i>, <i>training/train_baselines.py</i>) deux familles concurrentes majeures à capacité équivalente (~4,34 M paramètres) et budget rigoureusement identique (4 500 pas × batch 32) :",
        s_body
    ))
    for b in [
        "• <b>UNet-L1 (CNN Déterministe, 4,34 M, 6,93 min GPU) :</b> U-Net à auto-attention entraîné par régression L1 masquée. Il obtient un PSNR pixel élevé (27,85 dB) mais illustre le phénomène théorique de <i>régression vers la moyenne</i> (compromis Perception–Distorsion) : textures fortement floutées, mauvais LPIPS (0,2808), mauvais FID-512 (0,225) et faible accord EuroSAT (34,44 %).",
        "• <b>Pix2Pix cGAN (U-Net 4,34 M + PatchGAN Spectral 1,26 M, 10,38 min GPU) :</b> L'ajout du discriminateur PatchGAN améliore nettement la netteté perceptuelle (LPIPS = 0,2188, FID-512 = 0,151, EuroSAT = 42,89 %), mais introduit davantage d'erreurs radiométriques hors nuages (MAE<sub>out</sub> = 0,0277) et ne fournit aucune mesure d'incertitude."
    ]:
        story.append(Paragraph(b, s_bul))

    story.append(Paragraph("5.2 Découverte physique : Halo-Aware RePaint", s_sec))
    story.append(Paragraph(
        "Lors de l'adaptation de l'algorithme RePaint (Lugmayr et al., CVPR 2022 [9]), l'application naïve sur le masque binaire M a chuté à <b>19,87 dB</b>. L'analyse physique révèle que les nuages satellitaires réels sont entourés d'un <b>halo translucide de cirrus</b> s'étendant sur 3 à 4 pixels hors du masque binaire M : réinjecter brutalement les pixels (1 − M) contamine la diffusion avec un voile blanc. Notre algorithme <b>Halo-Aware RePaint</b> (<i>models/ddpm.py</i>) dilate une zone tampon de 4 pixels filtrée des pixels voilés pour ne verrouiller que le cœur clair vérifié (<i>core_known</i>) avec sauts d'harmonisation U-turn, laissant le DDPM débrumer les franges. Sur la Variante C, le PSNR bondit à <b>26,75 dB</b>, MAE<sub>out</sub> descend à <b>0,0174</b>, le FID-512 chute à <b>0,069</b> et l'accord EuroSAT atteint <b>48,22 %</b>.",
        s_body
    ))

    story.append(Paragraph("5.3 Phase 2 : Fine-tuning perceptuel et contours (Variante D)", s_sec))
    story.append(Paragraph(
        "Afin de restaurer les hautes fréquences sémantiques (routes, limites parcellaires, canopée forestière) sans jamais exposer le générateur au classifieur EuroSAT, nous avons effectué un <b>fine-tuning perceptuel</b> (<i>training/finetune_perceptual.py</i>) à partir des poids EMA convergés de la Variante C (taux d'apprentissage réduit <i>lr = 8×10<sup>-5</sup></i>, +3 000 pas, 7,5 min GPU) avec une fonction de perte composite pondérée par le SNR A<sub>t</sub> :",
        s_body
    ))
    story.append(Paragraph("L<sub>FT</sub> = L<sub>v</sub> + 2,0·L<sub>pres</sub> + A<sub>t</sub> · (0,25·L<sub>LPIPS</sub> + 0,45·L<sub>Sobel</sub> + 0,45·L<sub>1,cloud</sub>)", s_eq))
    story.append(Paragraph(
        "La perte LPIPS de validation diminue monotoniquement de <b>−26,4 %</b> (0,1574 → 0,1159). Combinée à Halo-Aware RePaint, la <b>Variante D Fine-Tunée</b> établit un record sur la fidélité distributionnelle (<b>FID-512 = 0,0512</b>, soit <b>4,4× meilleur que UNet-L1</b> et <b>3,0× meilleur que Pix2Pix</b>), atteint <b>27,38 dB PSNR</b>, <b>MAE<sub>out</sub> = 0,0165</b> et <b>52,44 % ± 0,16 %</b> d'accord EuroSAT (Tableau 5.1).",
        s_body
    ))

    story.append(Paragraph("TABLE 5.1 – Benchmark multi-familles et impact de Halo-Aware RePaint & Fine-Tuning (N = 300)", s_tcap))
    story.append(booktabs([
        ["Méthode", "PSNR_c (dB)", "MAE_out", "LPIPS ↓", "FID-512 ↓", "EuroSAT ↑"],
        ["UNet-L1 (CNN Déterministe)", "27,85 (flou)", "0,0255", "0,2808", "0,2250", "34,44 %"],
        ["Pix2Pix cGAN (PatchGAN)", "25,64", "0,0277", "0,2188", "0,1510", "42,89 %"],
        ["DDPM Variante C (Base)", "26,20", "0,0211", "0,1922", "0,1160", "44,00 %"],
        ["Var. C + Halo-Aware RePaint", "26,75", "0,0174", "0,2063", "0,0690", "48,22 %"],
        ["Var. D Fine-Tunée (LPIPS+Sobel)", "26,82", "0,0188", "0,1698", "0,0877", "48,56 %"],
        ["Var. D FT + Halo-RePaint ★", "27,38", "0,0165", "0,1955", "0,0512", "52,44 %"],
    ], [5.2 * cm, 2.3 * cm, 2.0 * cm, 2.0 * cm, 2.2 * cm, 2.3 * cm], bold_rows=[6]))

    story.append(KeepTogether([
        fig_img("fig9_cross_family_benchmark.png", max_w_cm=15.6, max_h_cm=6.8),
        Paragraph("Figure 5.1 – Benchmark visuel multi-familles comparant Telea, UNet-L1, Pix2Pix cGAN, DDPM C et Halo-Aware RePaint.", s_fcap)
    ]))
    story.append(KeepTogether([
        fig_img("fig11_finetuning_progression.png", max_w_cm=15.8, max_h_cm=5.0),
        Paragraph("Figure 5.2 – Progression quantitative Phase 1 → Phase 2 : EuroSAT (22,1 % → 52,4 %), FID-512 (0,525 → 0,051) et PSNR.", s_fcap)
    ]))

    # ==================== CHAPITRE 6 ====================
    story.append(PageBreak())
    story.append(Paragraph("Chapitre 6", s_chap_num))
    story.append(Paragraph("6  Transfer Learning, Hybride Two-Stage, XAI et passage à l'échelle 256×256 (Phase 3)", s_chap))

    story.append(Paragraph("6.1 Transfer Learning ImageNet (ResNet-18 U-Net) et Hybride Two-Stage", s_sec))
    story.append(Paragraph(
        "Dans une perspective d'ingénierie 5ème année, nous avons conçu <b>PretrainedResNet18-UNet</b> (<i>models/pretrained_unet.py</i>, 15,63 M paramètres) reposant sur un encodeur ResNet-18 préentraîné ImageNet-1K adapté de 3 à 4 canaux sans réduction spatiale précoce, couplé à un décodeur U-Net à auto-attention. L'entraînement suit un protocole de <b>Transfer Learning à dégel progressif</b> (<i>training/train_transfer_resnet34.py</i>, 7,45 min GPU) : encodeur gelé durant 400 pas de chauffe, puis fine-tuning différentiel (encodeur 6×10<sup>-5</sup>, décodeur 3×10<sup>-4</sup>) avec perte L1 + L<sub>pres</sub> + LPIPS + Sobel. Nous construisons également une architecture <b>Hybride Two-Stage</b> combinant ce prior sémantique avec la Variante D Fine-Tunée + Halo-Aware RePaint.",
        s_body
    ))

    story.append(Paragraph("TABLE 6.1 – Tableau récapitulatif complet des 10 méthodes évaluées (Protocole Contrôlé, N = 300)", s_tcap))
    story.append(booktabs([
        ["Méthode", "PSNR_c", "SSIM_c", "MAE_out", "LPIPS", "FID-512", "EuroSAT", "Incert."],
        ["Observation Nuageuse", "6,16", "0,219", "0,0651", "0,459", "0,525", "22,1 %", "Non"],
        ["Telea (PDE 2004)", "13,46", "0,525", "0,0659", "0,388", "0,389", "29,1 %", "Non"],
        ["UNet-L1 (CNN 4,3M)", "27,85*", "0,759", "0,0255", "0,281", "0,225", "34,4 %", "Non"],
        ["Pix2Pix cGAN", "25,64", "0,728", "0,0277", "0,219", "0,151", "42,9 %", "Non"],
        ["DDPM Variante C", "26,20", "0,712", "0,0211", "0,192", "0,116", "44,0 %", "Oui"],
        ["Var. C + Halo-RePaint", "26,75", "0,713", "0,0174", "0,206", "0,069", "48,2 %", "Oui"],
        ["Var. D FT (LPIPS+Sobel)", "26,82", "0,718", "0,0188", "0,170", "0,088", "48,6 %", "Oui"],
        ["Var. D FT + Halo-RePaint", "27,38", "0,714", "0,0165", "0,196", "0,051", "52,4 %", "Oui"],
        ["Transfer Learning ResNet-18 ★", "28,94", "0,766", "0,0134", "0,117", "0,057", "57,0 %", "Non"],
        ["Hybride Two-Stage ★", "28,74", "0,768", "0,0137", "0,150", "0,052", "52,8 %", "Oui"],
    ], [4.5 * cm, 1.5 * cm, 1.4 * cm, 1.6 * cm, 1.4 * cm, 1.5 * cm, 1.7 * cm, 1.4 * cm], bold_rows=[8, 9, 10]))

    story.append(Paragraph("6.2 Généralisation réaliste multi-dates et analyse par classe EuroSAT", s_sec))
    story.append(Paragraph(
        "Sur le protocole Réaliste multi-dates (Tableau 6.2), le Transfer Learning confirme sa robustesse supérieure en atteignant <b>24,25 dB PSNR</b> (+11,53 dB sur Telea, +2,37 dB sur DDPM C), <b>0,7528 SSIM</b>, <b>0,084 FID-512</b> et <b>34,33 % d'accord EuroSAT</b>. Par classe (Figure 6.2), la récupération atteint <b>74 %</b> sur <i>HerbaceousVegetation</i>, <b>67 %</b> sur <i>Pasture</i>, <b>61 %</b> sur <i>AnnualCrop</i> et multiplie par <b>6,8</b> la reconnaissance de <i>Forest</i> (4 % → 27 %).",
        s_body
    ))
    story.append(Paragraph("TABLE 6.2 – Généralisation sur le protocole Réaliste multi-dates (N = 300)", s_tcap))
    story.append(booktabs([
        ["Méthode (Réaliste multi-dates)", "PSNR_c (dB)", "SSIM_c", "LPIPS ↓", "FID-512 ↓", "EuroSAT ↑"],
        ["Observation Nuageuse / Telea", "6,28 / 12,72", "0,244 / 0,547", "0,493 / 0,405", "— / —", "16,9 / 21,9 %"],
        ["DDPM Variante C (Phase 1)", "21,88", "0,6624", "0,3304", "—", "29,78 %"],
        ["Var. D Fine-Tunée (Phase 2)", "21,37", "0,6392", "0,3218", "0,2160", "31,89 %"],
        ["Transfer Learning ResNet-18 ★", "24,25", "0,7528", "0,2580", "0,0840", "34,33 %"],
        ["Hybride Two-Stage (TL+DDPM)", "23,17", "0,7300", "0,2763", "0,1285", "32,67 %"],
    ], [5.2 * cm, 2.4 * cm, 2.2 * cm, 2.1 * cm, 2.0 * cm, 2.1 * cm], bold_rows=[4]))

    story.append(Paragraph("6.3 Explicabilité (XAI), calibration et impact environnemental (NGRDI)", s_sec))
    story.append(Paragraph(
        "Pour valider le fonctionnement interne du système et son utilité environnementale réelle, nous mesurons deux indices de végétation standard en télédétection RGB — l'indice normalisé vert-rouge <b>NGRDI = (G − R) / (G + R)</b> et l'indice d'excès de vert <b>ExG = 2G − R − B</b> (Tableau 6.3) — et produisons une suite XAI complète (Figure 6.1) : trajectoire de débruitage DDIM (t = 999 → 0), cartes d'activation <b>Grad-CAM</b> sur le classifieur EuroSAT gelé (prouvant que la restauration corrige la classification erronée de <i>HerbaceousVegetation</i> en <i>AnnualCrop</i> en recentrant l'attention sur le terrain) et diagramme de calibration sur 5 quintiles de variance (strictement monotone de Q1 à Q5).",
        s_body
    ))
    story.append(Paragraph("TABLE 6.3 – Impact environnemental : restauration de l'indice de végétation NGRDI et ExG (N = 300)", s_tcap))
    story.append(booktabs([
        ["Méthode", "MAE NGRDI ↓", "MAE ExG ↓", "Corrélation Végétation NGRDI (R² ↑)"],
        ["Observation Nuageuse", "0,1270", "0,0721", "0,252"],
        ["Telea (Classique)", "0,1144", "0,0667", "0,469"],
        ["Var. D FT + Halo-RePaint", "0,0695", "0,0380", "0,824"],
        ["Transfer Learning ResNet-18", "0,0570", "0,0310", "0,844"],
        ["Hybride Two-Stage (TL + DDPM) ★", "0,0615", "0,0324", "0,851"],
    ], [5.6 * cm, 3.0 * cm, 3.0 * cm, 4.4 * cm], bold_rows=[5]))

    story.append(KeepTogether([
        fig_img("fig12_xai_gradcam_and_trajectory.png", max_w_cm=15.4, max_h_cm=9.2),
        Paragraph("Figure 6.1 – Suite XAI : trajectoire DDIM (t=999→0), Grad-CAM EuroSAT (avant/après), calibration sur 5 quintiles et végétation NGRDI (R²=0,851).", s_fcap)
    ]))
    story.append(KeepTogether([
        fig_img("fig13_eurosat_per_class_and_realistic.png", max_w_cm=15.6, max_h_cm=5.2),
        Paragraph("Figure 6.2 – Récupération par classe EuroSAT (Contrôlé) et généralisation multi-temporelle (Réaliste, N = 300).", s_fcap)
    ]))

    story.append(Paragraph("6.4 Passage à l'échelle 256×256 (2,56 km × 2,56 km) sans réentraînement", s_sec))
    story.append(Paragraph(
        "Pour lever la limite des tuiles 64×64 sans nécessiter un réentraînement coûteux, nous implémentons un algorithme de <b>découpage glissant à recouvrement de 50 % (pas de 32 px) pondéré par fenêtre cosinus de Hann 2D</b> (<i>scripts/large_scene_stitching.py</i>). Sur une scène authentique Sentinel-2 de 256×256 pixels (2,56 km × 2,56 km, ROI_146, 67,1 % de nuages), la reconstruction s'exécute en 8,5 s sur RTX 4050 sans aucune couture visible (<b>MAE<sub>out</sub> = 0,0055</b>, PSNR = 23,69 dB, Figure 6.3).",
        s_body
    ))
    story.append(KeepTogether([
        fig_img("fig10_repaint_and_256x256_scene.png", max_w_cm=15.8, max_h_cm=4.4),
        Paragraph("Figure 6.3 – Restauration sans couture d'une scène Sentinel-2 256×256 par fenêtres glissantes de Hann 2D + Halo-RePaint.", s_fcap)
    ]))

    # ==================== CHAPITRE 7 ====================
    story.append(PageBreak())
    story.append(Paragraph("Chapitre 7", s_chap_num))
    story.append(Paragraph("7  Industrialisation MLOps et reproductibilité", s_chap))

    story.append(Paragraph("7.1 Application web interactive EcoRestore Studio v2 et Docker", s_sec))
    story.append(Paragraph(
        "Au-delà de l'évaluation hors-ligne, nous avons développé et conteneurisé <b>EcoRestore Studio v2</b> (<i>app/ecorestore_studio.py</i>, raccourci <i>LANCER_ECORESTORE_STUDIO.bat</i> et <i>Dockerfile</i>). L'interface web temps réel sur GPU permet à l'utilisateur ou au jury : (i) de charger l'une des 12 scènes de test ou d'<b>importer n'importe quelle image satellite externe (PNG/JPG)</b>, (ii) de <b>peindre des nuages personnalisés à la souris</b> avec rayon ajustable, et (iii) de comparer en direct en ~1,3 s les sorties et métriques de Telea, UNet-L1, Pix2Pix cGAN et Hybrid TL + DDPM ★, accompagnées de la carte d'incertitude K=5 et des probabilités Top-3 EuroSAT.",
        s_body
    ))

    story.append(Paragraph("7.2 Bilan transparent des ressources GPU et reproductibilité", s_sec))
    story.append(Paragraph(
        "L'intégralité du projet a été entraînée et évaluée sur un unique GPU portable <b>NVIDIA GeForce RTX 4050 (6 Go VRAM)</b> en précision mixte FP16 (PyTorch 2.11 + CUDA 12.8), démontrant qu'un système d'IA générative de pointe peut être conçu de manière frugale (63,6 minutes GPU cumulées, Tableau 7.1). L'ensemble du code, des logs, du notebook exécuté (18 cellules), de l'article IEEE et du jeu généré est versionné sur <b>https://github.com/saadid10/EcoRestore-Gen</b>.",
        s_body
    ))
    story.append(Paragraph("TABLE 7.1 – Inventaire des ressources de calcul GPU consommées (RTX 4050 6 Go)", s_tcap))
    story.append(booktabs([
        ["Phase / Expérience", "Budget", "Durée GPU", "Résultat principal"],
        ["EuroSAT ResNet-18 (3 graines gelées)", "3 × 12 époques", "4,81 min", "98,60 % ± 0,06 % val accuracy"],
        ["Phase 1 : DDPM Variantes A, B, C", "3 × 4 500 pas", "26,49 min", "26,14 dB · MAE_out 0,0213 · 45,0 %"],
        ["Phase 2 : UNet-L1 & Pix2Pix cGAN", "2 × 4 500 pas", "17,31 min", "Benchmark CNN vs cGAN vs DDPM"],
        ["Phase 2 : Fine-Tuning Var. D (LPIPS+Sobel)", "+3 000 pas", "7,50 min", "27,38 dB · FID 0,051 · 52,44 % EuroSAT"],
        ["Phase 3 : Transfer Learning ResNet-18 TL", "3 000 pas", "7,45 min", "28,94 dB · 57,0 % EuroSAT · NGRDI R²=0,85"],
    ], [6.2 * cm, 2.7 * cm, 2.2 * cm, 4.9 * cm], bold_rows=[5]))

    # ==================== CONCLUSION & BIBLIOGRAPHIE ====================
    story.append(PageBreak())
    story.append(Paragraph("Conclusion générale", s_intro_h))
    story.append(Paragraph(
        "Le projet <b>EcoRestore Gen</b> a permis de concevoir, d'entraîner et d'auditer un pipeline complet de reconstruction des zones nuageuses dans l'imagerie satellitaire Sentinel-2. En partant d'une archive brute inexploitable, nous avons bâti un jeu de données rigoureusement nettoyé et garanti sans fuite géographique (0 % <i>data leakage</i>, 27 ROIs disjointes, recadrage natif 64×64 sans redimensionnement destructif), puis démontré à travers dix méthodes comparées la complémentarité des grandes familles de l'intelligence artificielle générative visuelle.",
        s_body
    ))
    story.append(Paragraph(
        "Les avancées successives — paramétrisation <i>v-prediction</i>, adaptation physique <b>Halo-Aware RePaint</b>, <b>fine-tuning perceptuel (Variante D : LPIPS + Sobel)</b> et <b>Transfer Learning ImageNet</b> — ont permis d'élever les performances de 6,16 dB (nuageux) et 13,46 dB (Telea) jusqu'à <b>28,94 dB PSNR</b>, <b>0,768 SSIM</b>, <b>0,051 FID-512</b>, <b>57,0 % d'accord sémantique EuroSAT</b> (et <b>24,25 dB</b> en protocole Réaliste multi-dates), tout en restaurant l'indice de végétation environnemental <b>NGRDI à R² = 0,851</b>, en garantissant <b>0,00 % de mémorisation</b>, une <b>calibration d'incertitude monotone</b>, une <b>explicabilité Grad-CAM</b> et un déploiement interactif temps réel via <b>EcoRestore Studio v2 &amp; Docker</b>.",
        s_body
    ))
    story.append(Paragraph(
        "<b>Perspectives :</b> les prolongements naturels de ce travail portent sur la fusion multi-modale avec le radar <b>Sentinel-1 SAR</b> afin de lever l'ambiguïté sous occultation totale (&gt;80 %), l'intégration des bandes spectrales <b>NIR et SWIR</b> (B8, B11, B12) pour discriminer sans erreur la neige hivernale des nuages via le NDSI, ainsi que l'extension aux quatre saisons complètes de SEN12MS-CR.",
        s_body
    ))

    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("Bibliographie", s_intro_h))
    refs = [
        "[1] A. Telea, « An image inpainting technique based on the fast marching method », <i>Journal of Graphics Tools</i>, vol. 9, no. 1, pp. 23–34, 2004.",
        "[2] P. Isola, J.-Y. Zhu, T. Zhou et A. A. Efros, « Image-to-image translation with conditional adversarial networks (Pix2Pix) », in <i>Proc. IEEE/CVF CVPR</i>, pp. 1125–1134, 2017.",
        "[3] K. Enomoto et al., « Filmy cloud removal on satellite imagery with multispectral conditional generative adversarial nets », in <i>Proc. IEEE/CVF CVPRW</i>, pp. 48–56, 2017.",
        "[4] A. Meraner, P. Ebel, X. X. Zhu et M. Schmitt, « Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion », <i>ISPRS J. Photogramm. Remote Sens.</i>, vol. 166, pp. 333–346, 2020.",
        "[5] J. Ho, A. Jain et P. Abbeel, « Denoising diffusion probabilistic models », in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 33, pp. 6840–6851, 2020.",
        "[6] J. Song, C. Meng et S. Ermon, « Denoising diffusion implicit models », in <i>Proc. ICLR</i>, 2021.",
        "[7] C. Saharia et al., « Palette: Image-to-image diffusion models », in <i>Proc. ACM SIGGRAPH</i>, 2022.",
        "[8] T. Salimans et J. Ho, « Progressive distillation for fast sampling of diffusion models (v-prediction) », in <i>Proc. ICLR</i>, 2022.",
        "[9] A. Lugmayr et al., « RePaint: Inpainting using denoising diffusion probabilistic models », in <i>Proc. IEEE/CVF CVPR</i>, pp. 11461–11471, 2022.",
        "[10] X. Zou et al., « DiffCR: A fast conditional diffusion framework for cloud removal from optical satellite images », <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 62, 2024.",
        "[11] P. Ebel, A. Meraner, M. Schmitt et X. X. Zhu, « Multisensor data fusion for cloud removal in global and all-season Sentinel-2 imagery (SEN12MS-CR) », <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 59, no. 7, pp. 5866–5878, 2021.",
        "[12] P. Helber, B. Bischke, A. Dengel et D. Borth, « EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification », <i>IEEE JSTARS</i>, vol. 12, no. 7, pp. 2217–2226, 2019.",
    ]
    for r in refs:
        story.append(Paragraph(r, s_ref))

    # Multi-pass build so Table of Contents resolves exact dotted page numbers!
    doc.multiBuild(story)
    shutil.copy2(OUT_PDF, OUT_PDF_TOP)
    print(f"SUCCESS CLASSIC EMSI REPORT: {OUT_PDF} ({OUT_PDF.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_report()
