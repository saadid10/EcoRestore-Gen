import os
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
    Image, NextPageTemplate, FrameBreak, KeepTogether
)
from PIL import Image as PILImage

BASE_DIR = r"c:\Users\saaad\Desktop\PROJET IA VISUEL\projet-eco-recon"
FIG_DIR = os.path.join(BASE_DIR, "results", "figures")
OUT_PDF = os.path.join(BASE_DIR, "paper", "EcoRestore_Gen_IEEE.pdf")

PAGE_W, PAGE_H = letter  # 8.5 x 11 inches
MARGIN_L = 0.625 * inch
MARGIN_R = 0.625 * inch
MARGIN_T = 0.72 * inch
MARGIN_B = 0.78 * inch
COL_GAP = 0.22 * inch
FULL_W = PAGE_W - MARGIN_L - MARGIN_R
COL_W = (FULL_W - COL_GAP) / 2.0


def header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont("Times-Italic", 8)
        canvas.setFillColor(colors.HexColor("#333333"))
        canvas.drawString(MARGIN_L, PAGE_H - 0.48 * inch,
                          "EcoRestore Gen: Conditional v-Prediction Diffusion for Sentinel-2 Cloud Removal")
        canvas.drawRightString(PAGE_W - MARGIN_R, PAGE_H - 0.48 * inch, f"Page {doc.page}")
        canvas.setStrokeColor(colors.HexColor("#CCCCCC"))
        canvas.setLineWidth(0.4)
        canvas.line(MARGIN_L, PAGE_H - 0.54 * inch, PAGE_W - MARGIN_R, PAGE_H - 0.54 * inch)
    else:
        canvas.setFont("Times-Roman", 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawCentredString(PAGE_W / 2.0, 0.45 * inch,
                                 "IEEE Conference Format Manuscript — Visual Generative AI Research Project (Fiche 08)")
    canvas.restoreState()


def make_image(filename, target_w):
    path = os.path.join(FIG_DIR, filename)
    with PILImage.open(path) as im:
        w, h = im.size
    aspect = h / float(w)
    return Image(path, width=target_w, height=target_w * aspect)


def build_pdf():
    # Page 1: Top banner frame for Title + Authors (height 2.05 in), then two columns below
    banner_h = 2.05 * inch
    body_h_p1 = PAGE_H - MARGIN_T - MARGIN_B - banner_h - 0.10 * inch
    body_h_pn = PAGE_H - MARGIN_T - MARGIN_B

    frame_p1_top = Frame(
        MARGIN_L, PAGE_H - MARGIN_T - banner_h, FULL_W, banner_h,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p1_top"
    )
    frame_p1_left = Frame(
        MARGIN_L, MARGIN_B, COL_W, body_h_p1,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p1_left"
    )
    frame_p1_right = Frame(
        MARGIN_L + COL_W + COL_GAP, MARGIN_B, COL_W, body_h_p1,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p1_right"
    )

    frame_pn_left = Frame(
        MARGIN_L, MARGIN_B, COL_W, body_h_pn,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="pn_left"
    )
    frame_pn_right = Frame(
        MARGIN_L + COL_W + COL_GAP, MARGIN_B, COL_W, body_h_pn,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="pn_right"
    )

    doc = BaseDocTemplate(
        OUT_PDF,
        pagesize=letter,
        title="EcoRestore Gen: Conditional v-Prediction Diffusion for Sentinel-2 Cloud Removal",
        author="Saad-Eddine ID HAISSOUN, EL MESKINI Mahdi"
    )
    doc.addPageTemplates([
        PageTemplate(id="FirstPage", frames=[frame_p1_top, frame_p1_left, frame_p1_right], onPage=header_footer),
        PageTemplate(id="TwoCol", frames=[frame_pn_left, frame_pn_right], onPage=header_footer),
    ])

    # Authentic IEEE Typography Styles
    s_title = ParagraphStyle(
        "IEEETitle", fontName="Times-Bold", fontSize=17.2, leading=20.5,
        alignment=TA_CENTER, spaceAfter=6
    )
    s_author_name = ParagraphStyle(
        "IEEEAuthorName", fontName="Times-Roman", fontSize=10.5, leading=13,
        alignment=TA_CENTER
    )
    s_author_aff = ParagraphStyle(
        "IEEEAuthorAff", fontName="Times-Italic", fontSize=8.8, leading=11,
        alignment=TA_CENTER, textColor=colors.HexColor("#222222")
    )
    s_abstract = ParagraphStyle(
        "IEEEAbstract", fontName="Times-Bold", fontSize=8.8, leading=10.8,
        alignment=TA_JUSTIFY, spaceAfter=5
    )
    s_keywords = ParagraphStyle(
        "IEEEKeywords", fontName="Times-BoldItalic", fontSize=8.6, leading=10.5,
        alignment=TA_JUSTIFY, spaceAfter=8
    )
    s_sec = ParagraphStyle(
        "IEEESection", fontName="Times-Bold", fontSize=10, leading=12.5,
        alignment=TA_CENTER, spaceBefore=9, spaceAfter=4
    )
    s_subsec = ParagraphStyle(
        "IEEESubsection", fontName="Times-Italic", fontSize=9.6, leading=11.8,
        alignment=TA_LEFT, spaceBefore=6, spaceAfter=2.5
    )
    s_body = ParagraphStyle(
        "IEEEBody", fontName="Times-Roman", fontSize=9.4, leading=11.3,
        alignment=TA_JUSTIFY, firstLineIndent=11, spaceAfter=3.5
    )
    s_body_noindent = ParagraphStyle(
        "IEEEBodyNoIndent", parent=s_body, firstLineIndent=0
    )
    s_bullet = ParagraphStyle(
        "IEEEBullet", fontName="Times-Roman", fontSize=9.2, leading=11.0,
        alignment=TA_JUSTIFY, leftIndent=12, firstLineIndent=-8, spaceAfter=2.5
    )
    s_eq = ParagraphStyle(
        "IEEEEq", fontName="Times-Italic", fontSize=9.3, leading=11.5,
        alignment=TA_CENTER, spaceBefore=4, spaceAfter=4
    )
    s_cap = ParagraphStyle(
        "IEEECaption", fontName="Times-Roman", fontSize=8.2, leading=9.8,
        alignment=TA_JUSTIFY, spaceBefore=3, spaceAfter=7, textColor=colors.HexColor("#111111")
    )
    s_tcap = ParagraphStyle(
        "IEEETableCap", fontName="Times-Roman", fontSize=8.2, leading=9.8,
        alignment=TA_CENTER, spaceBefore=5, spaceAfter=3
    )
    s_ref = ParagraphStyle(
        "IEEERef", fontName="Times-Roman", fontSize=8.0, leading=9.6,
        alignment=TA_JUSTIFY, leftIndent=14, firstLineIndent=-14, spaceAfter=2.2
    )

    story = []

    # --- PAGE 1 TOP BANNER (FULL WIDTH) ---
    story.append(Paragraph(
        "EcoRestore Gen: Conditional <i>v</i>-Prediction Diffusion Models with Explicit Cloud Masking and Outside-Cloud Preservation for Sentinel-2 Cloud Removal",
        s_title
    ))

    authors_tbl = Table([
        [
            Paragraph("Saad-Eddine ID HAISSOUN", s_author_name),
            Paragraph("EL MESKINI Mahdi", s_author_name),
        ],
        [
            Paragraph("Department of Computer Science &amp; AI<br/>EcoRestore Gen Research Project<br/>github.com/saadid10/EcoRestore-Gen", s_author_aff),
            Paragraph("Department of Computer Science &amp; AI<br/>EcoRestore Gen Research Project<br/>Sentinel-2 Generative Restoration", s_author_aff),
        ],
    ], colWidths=[FULL_W / 2.0, FULL_W / 2.0])
    authors_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
    ]))
    story.append(authors_tbl)
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())  # move into p1_left

    # --- ABSTRACT & INDEX TERMS ---
    story.append(Paragraph(
        "<i>Abstract</i>—Cloud cover obstructs over 55% of optical Earth observation acquisitions, severely degrading downstream land-cover monitoring and environmental analytics. While deterministic convolutional neural networks and generative adversarial networks (GANs) have been widely explored for optical cloud removal, they frequently suffer from over-smoothing, training instability, or uncalibrated hallucinations under dense occlusion. In this paper, we present <b>EcoRestore Gen</b>, a lightweight conditional Denoising Diffusion Probabilistic Model (DDPM) built from scratch (4.70M parameters) for Sentinel-2 cloud removal. We demonstrate that replacing standard noise (<i>ε</i>) prediction with velocity (<i>v</i>-prediction) eliminates low-frequency chromatic drift and dramatically improves radiometric fidelity. Through a controlled three-variant ablation study—baseline conditioning (Variant A), explicit binary cloud-mask conditioning (Variant B), and an outside-cloud preservation loss L<sub>pres</sub> (Variant C)—we evaluate reconstruction quality on a strictly geographically disjoint split of SEN12MS-CR Winter across both Controlled and Realistic multi-temporal protocols (<i>N</i> = 300 stratified test tiles each). On the Controlled protocol, Variant C achieves <b>26.14 dB</b> in-cloud PSNR (+12.68 dB over Telea inpainting), reduces outside-cloud MAE by 13.4% (0.0213 vs. 0.0246), and doubles semantic land-cover agreement on a frozen 3-seed EuroSAT ResNet-18 evaluator (45.00% vs. 22.22% cloudy; 4.5× gain above 60% cloud cover). Furthermore, stochastic DDIM sampling (<i>S</i> = 40, η = 0.5, <i>K</i> = 5) yields well-calibrated epistemic uncertainty maps (Pearson <i>r</i> = +0.6747 with pixel-wise error), and a 512-D nearest-neighbor audit confirms 0.00% training-set memorization.",
        s_abstract
    ))
    story.append(Paragraph(
        "<i>Index Terms</i>—Cloud removal, conditional diffusion models, DDPM, v-prediction, Sentinel-2, SEN12MS-CR, EuroSAT, uncertainty quantification, remote sensing.",
        s_keywords
    ))

    # --- I. INTRODUCTION ---
    story.append(Paragraph("I. INTRODUCTION", s_sec))
    story.append(Paragraph(
        "Optical satellite imagery from missions such as Copernicus Sentinel-2 provides 10 m/pixel multispectral observations essential for agriculture, forestry, urban planning, and disaster response. However, persistent cloud cover obscures more than half of global optical acquisitions at any given time [11]. Removing clouds from a single optical acquisition is a fundamentally ill-posed inverse problem: under optically thick clouds (&gt;60% opacity), surface reflectance information is largely extinguished, meaning infinitely many plausible ground textures are consistent with the surrounding context.",
        s_body
    ))
    story.append(Paragraph(
        "Classical image inpainting methods such as fast marching (Telea [1]) propagate boundary gradients locally and fail catastrophically on large cloud masks, producing blurred smears devoid of semantic structure. Deep learning approaches based on conditional GANs (e.g., Pix2Pix [2], McGAN [3]) and residual convolutional networks (e.g., DSen2-CR [4]) substantially improve visual sharpness, yet deterministic regression tends to average over plausible modes (blurring), while adversarial training is prone to mode collapse and lacks native epistemic uncertainty estimates.",
        s_body
    ))
    story.append(Paragraph(
        "Denoising Diffusion Probabilistic Models (DDPMs) [5] and their accelerated samplers (DDIM [6]) offer stable likelihood-based training, superior mode coverage, and natural multi-sample uncertainty estimation. Recent remote sensing adaptations such as DDPM-CR [9] and DiffCR [10] show promising results, but often rely on heavy multi-modal SAR inputs or large backbones requiring multi-GPU clusters. In this work, we design, train, and rigorously audit <b>EcoRestore Gen</b>, an end-to-end optical conditional diffusion framework trainable on a single consumer laptop GPU (NVIDIA RTX 4050, 6 GB VRAM). Our contributions are fourfold:",
        s_body
    ))
    for b in [
        "1) <b>Leakage-Free Curation &amp; Native Cropping:</b> Exact clear/cloudy pairing from SEN12MS-CR Winter across 27 disjoint ROIs (18 train / 4 val / 5 test, 0% overlap), TOA reflectance clipping [0, 3200] DN, a validation-calibrated spectral-achromatic cloud detector, and native 64×64 cropping preserving 10 m/px fidelity without destructive downsampling.",
        "2) <b>Velocity (<i>v</i>-Prediction) Conditional U-Net:</b> A compact 4.70M-parameter U-Net from scratch with self-attention at 16×16 and 8×8 and FiLM time conditioning, showing that <i>v</i>-prediction [8] eliminates the low-frequency DC color shifts observed in standard ε-prediction.",
        "3) <b>Controlled Three-Variant Ablation:</b> Isolating explicit binary cloud-mask conditioning (<i>M</i>) and outside-cloud preservation loss (L<sub>pres</sub>), reducing clear-region distortion while boosting in-cloud PSNR and downstream semantic fidelity.",
        "4) <b>Multi-Dimensional Scientific Audit:</b> Evaluating pixel metrics with 95% bootstrap CIs, semantic recovery via a frozen 3-seed EuroSAT ResNet-18 classifier (98.60% accuracy), stochastic uncertainty calibration, and a 512-D feature-space memorization audit."
    ]:
        story.append(Paragraph(b, s_bullet))

    # --- II. RELATED WORK ---
    story.append(Paragraph("II. RELATED WORK", s_sec))
    story.append(Paragraph(
        "Cloud removal in remote sensing spans classical interpolation, adversarial image-to-image translation, multi-modal SAR-optical fusion, and diffusion-based generative restoration. Table I contrasts representative methods with EcoRestore Gen.",
        s_body
    ))

    # TABLE I
    t1_data = [
        ["Method", "Architecture", "Modality", "Key Limitation / Trait"],
        ["Telea [1]", "Fast Marching", "Optical RGB", "Severe blur on large masks"],
        ["Pix2Pix [2]", "Cond. GAN", "Optical RGB", "Mode collapse; unstable"],
        ["McGAN [3]", "Multispec. GAN", "Opt. + NIR", "Weak thick-cloud fidelity"],
        ["DSen2-CR [4]", "Deep ResNet", "Opt. + SAR", "Deterministic; needs SAR"],
        ["Palette [7]", "Cond. DDPM (ε)", "Natural RGB", "Heavy; ε-pred color drift"],
        ["DDPM-CR [9]", "Cond. Diffusion", "Opt. + SAR", "High compute; SAR-reliant"],
        ["EcoRestore Gen", "Cond. DDPM (v)", "Optical RGB", "4.7M; Mask + L_pres"],
    ]
    t1 = Table(t1_data, colWidths=[0.82*inch, 0.82*inch, 0.64*inch, 1.18*inch])
    t1.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -2), "Times-Roman"),
        ("FONTNAME", (0, -1), (-1, -1), "Times-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("LEADING", (0, 0), (-1, -1), 8.6),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#F0F4F8")),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(KeepTogether([
        Paragraph("TABLE I<br/>COMPARISON OF REPRESENTATIVE CLOUD REMOVAL APPROACHES", s_tcap),
        t1,
        Spacer(1, 5)
    ]))

    story.append(Paragraph(
        "<b>Classical and GAN-Based Restoration.</b> Telea's fast marching algorithm [1] remains a standard non-learning baseline for inpainting small holes via weighted boundary extrapolation. Conditional GANs (Pix2Pix [2], McGAN [3]) generate crisp textures, but suffer from adversarial instability and provide no native uncertainty quantification.",
        s_body
    ))
    story.append(Paragraph(
        "<b>Multi-Modal and Diffusion Methods.</b> DSen2-CR [4] fuses Sentinel-1 SAR with optical Sentinel-2 on SEN12MS-CR [11], achieving strong structural recovery at the cost of requiring co-registered radar imagery. Conditional diffusion models—introduced via DDPM [5], DDIM [6], Palette [7], and stabilized via <i>v</i>-prediction [8]—outperform GANs in perceptual fidelity and diversity (DDPM-CR [9], DiffCR [10]). EcoRestore Gen adapts <i>v</i>-prediction conditional diffusion with explicit cloud-masking and outside-cloud preservation into an accessible optical-only pipeline.",
        s_body
    ))

    # --- III. METHODOLOGY ---
    story.append(Paragraph("III. METHODOLOGY", s_sec))
    story.append(Paragraph("A. Data Curation, Pairing, and Radiometric Normalization", s_subsec))
    story.append(Paragraph(
        "Raw SEN12MS-CR Winter archives [11] store un-paired 128×128 tiles scaled by DN/10000 (leaving clear ground dark in [0.04, 0.19]) with an uncalibrated brightness threshold. We rebuild a clean, leakage-free pipeline (Fig. 1):",
        s_body
    ))
    for b in [
        "• <b>Exact Pairing &amp; ROI Split:</b> Clear (s2) and cloudy (s2_cloudy) tiles are matched by (ROI, patch_id, x, y) across 27 geographically disjoint ROIs (18 Train / 4 Val / 5 Test; 0% spatial leakage).",
        "• <b>Reference Cleaning &amp; Clipping:</b> Contaminated clear references (&gt;2% residual clouds or dead dark tiles) are removed. Reflectance is clipped to [0, 3200] DN (R ∈ [0, 0.32]) → [0, 1] (matching ESA True-Color and EuroSAT [12]) → [-1, 1] for DDPM.",
        "• <b>Calibrated Cloud Masking:</b> A spectral-achromatic detector combines visible-blue luminance (0.6·mean + 0.4·B2) with low-saturation whiteness (S &lt; 0.45 to reject bright soil) plus morphological opening/dilation. Calibrated strictly on val (τ = 0.20), it reaches IoU = 0.599 and 0.69% clear false positives.",
        "• <b>Native 64×64 Cropping (Zero Resize):</b> Native 64×64 quadrants preserve Sentinel-2's 10 m/px resolution without destructive downsampling and match EuroSAT's exact input size.",
        "• <b>Stratification &amp; Dual Protocols:</b> Stratified across &lt;30%, 30–60%, and &gt;60% cloud cover (5,400 train / 450 val / 600 test per protocol) under both <i>Controlled</i> (real cloud opacities superimposed on clear tiles → exact GT) and <i>Realistic</i> (true multi-temporal pairs) protocols."
    ]:
        story.append(Paragraph(b, s_bullet))

    story.append(KeepTogether([
        Spacer(1, 3),
        make_image("fig_data_prep_pipeline.png", COL_W),
        Paragraph("Fig. 1. Before-and-after data curation pipeline: raw dark un-paired SEN12MS-CR tiles undergo radiometric clipping ([0, 3200] DN), calibrated spectral-achromatic cloud masking (τ = 0.20), and native 64×64 cropping at 10 m/px.", s_cap)
    ]))

    story.append(Paragraph("B. Conditional Diffusion with v-Prediction", s_subsec))
    story.append(Paragraph(
        "Let x<sub>0</sub> ∈ [-1, 1]<sup>3×64×64</sup> denote the cloud-free target tile and <i>c</i> the conditioning tensor. Forward diffusion adds Gaussian noise over <i>T</i> = 1000 steps (linear β<sub>t</sub> ∈ [10<sup>-4</sup>, 0.02], with cumulative product A<sub>t</sub> = Π<sub>s=1..t</sub>(1 − β<sub>s</sub>)):",
        s_body
    ))
    story.append(Paragraph("q(x<sub>t</sub> | x<sub>0</sub>) = N(x<sub>t</sub> ; √A<sub>t</sub> x<sub>0</sub>, (1 − A<sub>t</sub>)I)          (1)", s_eq))
    story.append(Paragraph(
        "Preliminary ε-prediction experiments suffered from low-frequency DC color shifts under limited compute (plateauing near 12.8 dB PSNR). Following Salimans and Ho [8], we adopt velocity (<i>v</i>-prediction):",
        s_body
    ))
    story.append(Paragraph("v<sub>t</sub> = √A<sub>t</sub> ε − √(1 − A<sub>t</sub>) x<sub>0</sub> ,   x<sub>0</sub><sup>pred</sup> = √A<sub>t</sub> x<sub>t</sub> − √(1 − A<sub>t</sub>) v<sub>θ</sub>          (2)", s_eq))
    story.append(Paragraph(
        "The backbone v<sub>θ</sub>(x<sub>t</sub>, t, c) is a 4.70M-parameter U-Net built from scratch (Fig. 2) with base channels C = 32, multipliers [1, 2, 4, 4], GroupNorm, SiLU, FiLM sinusoidal time embeddings, and multi-head self-attention at 16×16 and 8×8 resolutions to propagate global clear-sky context into occluded cloud interiors.",
        s_body
    ))

    story.append(KeepTogether([
        Spacer(1, 2),
        make_image("fig0_architecture_diagram.png", COL_W),
        Paragraph("Fig. 2. EcoRestore Gen conditional v-prediction DDPM architecture (4.70M-parameter U-Net with Self-Attention at 16×16 and 8×8, FiLM time conditioning, and 7-channel concatenation for Variants B and C).", s_cap)
    ]))

    story.append(Paragraph("C. Ablation Variants and Outside-Cloud Preservation", s_subsec))
    story.append(Paragraph(
        "We isolate spatial cloud guidance and clear-region regularization via three controlled variants trained identically:",
        s_body
    ))
    for b in [
        "• <b>Variant A (Baseline):</b> 6-channel input [x<sub>t</sub>, I<sub>cloudy</sub>] with pure velocity MSE loss L<sub>v</sub> = E[||v<sub>t</sub> − v<sub>θ</sub>||<sub>2</sub><sup>2</sup>].",
        "• <b>Variant B (+ Mask M):</b> 7-channel input [x<sub>t</sub>, I<sub>cloudy</sub>, M], explicitly providing binary cloud boundaries with L = L<sub>v</sub>.",
        "• <b>Variant C (+ Mask M + L<sub>pres</sub>):</b> 7-channel input with outside-cloud preservation loss L<sub>total</sub> = L<sub>v</sub> + λ<sub>pres</sub> L<sub>pres</sub> (λ<sub>pres</sub> = 0.2), where:"
    ]:
        story.append(Paragraph(b, s_bullet))
    story.append(Paragraph("L<sub>pres</sub> = Σ<sub>p</sub> (1 − M<sub>p</sub>) |x<sub>0,p</sub><sup>pred</sup> − I<sub>cloudy,p</sub>| / (Σ<sub>p</sub> (1 − M<sub>p</sub>) + ε)          (3)", s_eq))

    story.append(Paragraph("D. Stochastic DDIM Sampling and Epistemic Uncertainty", s_subsec))
    story.append(Paragraph(
        "At inference, we run DDIM [6] for <i>S</i> = 40 steps with η = 0.5 (~43.3 ms/sample on RTX 4050). Drawing <i>K</i> = 5 independent reconstructions per tile yields a per-pixel epistemic uncertainty map U(p) = Var<sub>k</sub>(x<sub>0</sub><sup>(k)</sup>(p)). Calibration is quantified via the Pearson correlation <i>r</i> between U(p) and true pixel-wise error |μ<sub>0</sub>(p) − x<sub>0</sub>(p)|.",
        s_body
    ))

    # --- IV. EXPERIMENTAL SETUP ---
    story.append(Paragraph("IV. EXPERIMENTAL SETUP", s_sec))
    story.append(Paragraph(
        "<b>Training Configuration.</b> All three DDPM variants are trained from scratch in PyTorch 2.11 (CUDA 12.8, FP16 mixed precision) on a single NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM). We use AdamW (lr = 2×10<sup>-4</sup>, weight decay 10<sup>-4</sup>, cosine schedule with 200-step warmup), batch size 32, dihedral D<sub>4</sub> augmentations (flips and 90° rotations), and vectorized EMA (decay 0.996). Each variant runs for 4,500 steps (144,000 samples, ~26.7 epochs), completing all three models in <b>31.3 minutes total GPU time</b>.",
        s_body
    ))
    story.append(Paragraph(
        "<b>Frozen Semantic Evaluator &amp; Metrics.</b> We train a 3-seed ensemble of ResNet-18 classifiers (seeds 42, 123, 456; 12 epochs) on EuroSAT RGB [12] (27,000 native 64×64 Sentinel-2 tiles), achieving <b>98.60% ± 0.06%</b> validation accuracy (Macro-F1 98.54% ± 0.06%). Over <i>N</i> = 300 stratified test tiles per protocol (100/bin), we report in-cloud PSNR/SSIM, outside-cloud MAE, LPIPS (AlexNet), EuroSAT Top-1 agreement with ground-truth predictions, uncertainty-error Pearson <i>r</i>, and 95% bootstrap CIs (1,000 resamples).",
        s_body
    ))

    # --- V. RESULTS AND DISCUSSION ---
    story.append(Paragraph("V. RESULTS AND DISCUSSION", s_sec))
    story.append(Paragraph("A. Controlled Protocol Evaluation and Ablation", s_subsec))
    story.append(Paragraph(
        "Table II summarizes overall results on the Controlled protocol (<i>N</i> = 300). All three DDPM variants outperform raw cloudy inputs (+19.75 to +19.98 dB) and classical Telea inpainting (+12.44 to +12.68 dB in-cloud PSNR) decisively.",
        s_body
    ))

    # TABLE II
    t2_data = [
        ["Method", "PSNR_c (dB)", "SSIM_c", "MAE_out", "LPIPS", "EuroSAT%", "Unc r"],
        ["Cloudy", "6.16", "0.219", "0.0651", "0.459", "22.2±2.1", "—"],
        ["Telea [1]", "13.46", "0.525", "0.0659", "0.388", "29.1±3.4", "—"],
        ["Var. A", "25.91", "0.725", "0.0246", "0.183", "44.1±2.5", "+0.559"],
        ["Var. B (+M)", "25.98", "0.727", "0.0244", "0.184", "43.2±0.8", "+0.675"],
        ["Var. C (+L)", "26.14", "0.711", "0.0213", "0.193", "45.0±1.3", "+0.520"],
    ]
    t2 = Table(t2_data, colWidths=[0.66*inch, 0.52*inch, 0.42*inch, 0.47*inch, 0.40*inch, 0.56*inch, 0.45*inch])
    t2.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -2), "Times-Roman"),
        ("FONTNAME", (0, -1), (-1, -1), "Times-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.0),
        ("LEADING", (0, 0), (-1, -1), 8.4),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEABOVE", (0, 3), (-1, 3), 0.4, colors.grey),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#F0F4F8")),
        ("LEFTPADDING", (0, 0), (-1, -1), 1.8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 1.8),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
    ]))
    story.append(KeepTogether([
        Paragraph("TABLE II<br/>CONTROLLED PROTOCOL RESULTS (<i>N</i> = 300 TEST TILES)", s_tcap),
        t2,
        Spacer(1, 5)
    ]))

    story.append(Paragraph(
        "Explicit cloud masking (Variant B) improves boundary localization, raising uncertainty-error correlation from <i>r</i> = +0.5585 to <b>+0.6747</b> and reaching peak in-cloud SSIM (0.7268). Adding outside-cloud preservation L<sub>pres</sub> (Variant C) delivers the highest overall in-cloud PSNR (<b>26.14 dB</b>, 95% CI [25.79, 26.50]), reduces clear-region MAE by <b>13.4%</b> overall (0.0213 vs. 0.0246) and <b>21.6%</b> under &gt;60% clouds (Table III, Fig. 3), and achieves peak semantic agreement (<b>45.00% ± 1.25%</b>; 4.5× gain over cloudy under &gt;60% occlusion: 33.33% vs. 7.33%).",
        s_body
    ))

    # TABLE III
    t3_data = [
        ["Coverage", "Method", "PSNR_c (dB)", "MAE_out", "EuroSAT (%)"],
        ["< 30%", "Telea", "13.14", "0.0299", "49.00"],
        ["< 30%", "Variant A", "26.77", "0.0194", "58.00"],
        ["< 30%", "Variant C", "26.37", "0.0182", "58.00"],
        ["30–60%", "Telea", "14.02", "0.0556", "23.33"],
        ["30–60%", "Variant A", "26.16", "0.0220", "43.67"],
        ["30–60%", "Variant C", "26.31", "0.0195", "43.67"],
        ["> 60%", "Telea", "13.23", "0.1122", "15.00"],
        ["> 60%", "Variant A", "24.78", "0.0325", "30.67"],
        ["> 60%", "Variant C", "25.74", "0.0262", "33.33"],
    ]
    t3 = Table(t3_data, colWidths=[0.64*inch, 0.78*inch, 0.72*inch, 0.64*inch, 0.72*inch])
    t3.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTNAME", (0, 3), (-1, 3), "Times-Bold"),
        ("FONTNAME", (0, 6), (-1, 6), "Times-Bold"),
        ("FONTNAME", (0, 9), (-1, 9), "Times-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("LEADING", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEABOVE", (0, 4), (-1, 4), 0.35, colors.lightgrey),
        ("LINEABOVE", (0, 7), (-1, 7), 0.35, colors.lightgrey),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
        ("TOPPADDING", (0, 0), (-1, -1), 2.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
    ]))
    story.append(KeepTogether([
        Paragraph("TABLE III<br/>STRATIFIED PERFORMANCE BY CLOUD COVERAGE (CONTROLLED)", s_tcap),
        t3,
        Spacer(1, 5)
    ]))

    story.append(KeepTogether([
        make_image("fig6_metrics_by_cloud_coverage.png", COL_W),
        Paragraph("Fig. 3. Stratified metrics across cloud coverage strata (&lt;30%, 30–60%, &gt;60%). Variant C exhibits strongest resilience under heavy occlusion (&gt;60%), retaining 25.74 dB PSNR and lowest clear-region MAE.", s_cap)
    ]))

    story.append(Paragraph("B. Realistic Multi-Temporal Generalization", s_subsec))
    story.append(Paragraph(
        "On authentic multi-temporal Sentinel-2 pairs (Table IV, <i>N</i> = 300), natural inter-date surface and lighting variations introduce an irreducible baseline discrepancy (MAE<sub>out</sub> = 0.1601 on clear pixels). Even so, our DDPM variants achieve <b>21.88–22.29 dB</b> in-cloud PSNR (+9.16 to +9.57 dB over Telea) and double EuroSAT agreement (33.56% for Variant B vs. 16.89% cloudy). Notably, Variants A and B slightly outperform Variant C on multi-temporal pairs because L<sub>pres</sub> strictly anchors clear regions to the cloudy-date radiometry rather than adapting to reference-date seasonal shifts.",
        s_body
    ))

    # TABLE IV
    t4_data = [
        ["Method", "PSNR_c (dB)", "SSIM_c", "LPIPS", "EuroSAT (%)"],
        ["Cloudy Input", "6.28", "0.2440", "0.4928", "16.89 ± 2.01"],
        ["Telea [1]", "12.72", "0.5467", "0.4048", "21.89 ± 0.87"],
        ["Variant A", "22.29", "0.6945", "0.3056", "33.00 ± 2.05"],
        ["Variant B (+M)", "22.00", "0.6803", "0.3096", "33.56 ± 2.08"],
        ["Variant C (+L)", "21.88", "0.6624", "0.3304", "29.78 ± 2.01"],
    ]
    t4 = Table(t4_data, colWidths=[0.88*inch, 0.64*inch, 0.56*inch, 0.54*inch, 0.88*inch])
    t4.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("LEADING", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEABOVE", (0, 3), (-1, 3), 0.4, colors.grey),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
    ]))
    story.append(KeepTogether([
        Paragraph("TABLE IV<br/>REALISTIC MULTI-TEMPORAL PROTOCOL (<i>N</i> = 300 TEST TILES)", s_tcap),
        t4,
        Spacer(1, 5)
    ]))

    story.append(Paragraph("C. Qualitative Analysis, Uncertainty, and Memorization Audit", s_subsec))
    story.append(Paragraph(
        "Qualitative comparisons (Fig. 4) demonstrate that EcoRestore Gen reconstructs sharp parcel boundaries, roads, and vegetation textures seamlessly aligned with unoccluded borders, whereas Telea produces severe smearing. The epistemic uncertainty map U(p) remains near zero outside the cloud mask and highlights opaque cloud cores, giving analysts an interpretable confidence indicator.",
        s_body
    ))

    story.append(KeepTogether([
        make_image("fig4_qualitative_ablation_controlled.png", COL_W),
        Paragraph("Fig. 4. Qualitative ablation across low, moderate, and heavy cloud cover showing Cloudy input, Mask M, Ground Truth, Telea, Variants A/B/C, and epistemic uncertainty maps.", s_cap)
    ]))

    story.append(Paragraph(
        "To verify generalization against training-set memorization, we embed all restored test tiles and all 5,400 training tiles into the frozen 512-D ResNet-18 feature space (Fig. 5). The mean maximum cosine similarity is <b>0.9907</b>, strictly below the validation near-duplicate threshold (<b>0.9986</b>), confirming <b>0.00%</b> near-duplicate memorization.",
        s_body
    ))

    story.append(KeepTogether([
        make_image("fig7_nearest_neighbors_memorization.png", COL_W),
        Paragraph("Fig. 5. Memorization audit in frozen 512-D ResNet-18 feature space: 0.00% near-duplicates detected (mean max cosine similarity 0.9907 &lt; τ<sub>val</sub> = 0.9986).", s_cap)
    ]))

    story.append(Paragraph("D. Limitations and Failure Modes", s_subsec))
    story.append(Paragraph(
        "Worst-case analysis (Fig. 6) identifies four intrinsic optical-only limitations: (1) under &gt;80% occlusion, the model synthesizes plausible textures rather than exact unseen field geometry; (2) dark cloud-shadow halos adjacent to bright clouds are partially missed by bright-cloud masks; (3) winter snow can trigger false-positive masks due to shared high reflectance and low saturation; and (4) RGB-only inputs lack cloud-penetrating radar or SWIR spectral cues.",
        s_body
    ))

    story.append(KeepTogether([
        make_image("fig8_failure_cases_analysis.png", COL_W),
        Paragraph("Fig. 6. Failure-case analysis highlighting extreme occlusion (&gt;80%), cloud-shadow halos, and winter snow/cloud ambiguity.", s_cap)
    ]))

    story.append(Paragraph("E. Cross-Family Benchmark, Fine-Tuning, Transfer Learning &amp; XAI", s_subsec))
    story.append(Paragraph(
        "To position conditional diffusion against competing deep generative paradigms under identical budgets (4,500 steps, N = 300), we train a deterministic UNet-L1 (4.34M) and a Pix2Pix cGAN (4.34M U-Net + 1.26M Spectral PatchGAN), introduce <b>Halo-Aware RePaint</b> (dilating a 4-px cirrus buffer around M to prevent translucent haze re-injection), perform Phase-2 perceptual fine-tuning (<b>Variant D</b>: AlexNet LPIPS + Sobel gradients weighted by SNR), and evaluate Phase-3 ImageNet-1K <b>Transfer Learning</b> (ResNet-18 U-Net, 15.63M) plus a Two-Stage Hybrid (Table V, Fig. 7).",
        s_body
    ))

    t5_data = [
        ["Method (N = 300)", "PSNR_c", "MAE_out", "LPIPS", "FID512", "EuroSAT"],
        ["UNet-L1 (CNN)", "27.85", "0.0255", "0.281", "0.225", "34.4%"],
        ["Pix2Pix cGAN", "25.64", "0.0277", "0.219", "0.151", "42.9%"],
        ["DDPM Var. C", "26.20", "0.0211", "0.192", "0.116", "44.0%"],
        ["Var. C + Halo-ReP.", "26.75", "0.0174", "0.206", "0.069", "48.2%"],
        ["Var. D FT + Halo-ReP.", "27.38", "0.0165", "0.196", "0.051", "52.4%"],
        ["ResNet-18 TL ★", "28.94", "0.0134", "0.117", "0.057", "57.0%"],
        ["Hybrid TL+DDPM ★", "28.74", "0.0137", "0.150", "0.052", "52.8%"],
    ]
    t5 = Table(t5_data, colWidths=[1.05*inch, 0.46*inch, 0.50*inch, 0.44*inch, 0.46*inch, 0.54*inch])
    t5.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -3), "Times-Roman"),
        ("FONTNAME", (0, -2), (-1, -1), "Times-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.8),
        ("LEADING", (0, 0), (-1, -1), 8.2),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
        ("BACKGROUND", (0, -2), (-1, -1), colors.HexColor("#F0F4F8")),
        ("LEFTPADDING", (0, 0), (-1, -1), 1.6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 1.6),
        ("TOPPADDING", (0, 0), (-1, -1), 2.1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.1),
    ]))
    story.append(KeepTogether([
        Paragraph("TABLE V<br/>CROSS-FAMILY, FINE-TUNING &amp; TRANSFER LEARNING BENCHMARK", s_tcap),
        t5,
        Spacer(1, 5)
    ]))

    story.append(Paragraph(
        "Phase-2 fine-tuning + Halo-Aware RePaint achieves the lowest distributional FID-512 (<b>0.051</b>, 4.4× better than UNet-L1) and 52.4% EuroSAT agreement. Phase-3 ImageNet Transfer Learning reaches <b>28.94 dB</b> PSNR, <b>0.117</b> LPIPS, and <b>57.0%</b> EuroSAT agreement (and <b>24.25 dB / 0.753 SSIM</b> on Realistic multi-temporal pairs), while the Two-Stage Hybrid achieves peak SSIM (<b>0.768</b>) and highest environmental vegetation index recovery (<b>NGRDI R² = 0.851</b> vs. 0.252 cloudy, Fig. 7). Seamless 256×256 swath stitching via 2D Hann windows achieves MAE<sub>out</sub> = 0.0055 without retraining.",
        s_body
    ))

    story.append(KeepTogether([
        make_image("fig12_xai_gradcam_and_trajectory.png", COL_W),
        Paragraph("Fig. 7. Explainability (DDIM trajectory t=999→0, Grad-CAM refocusing on terrain), monotonic 5-quintile uncertainty calibration, and NGRDI vegetation recovery (R²=0.851).", s_cap)
    ]))

    # --- VI. CONCLUSION ---
    story.append(Paragraph("VI. CONCLUSION AND FUTURE WORK", s_sec))
    story.append(Paragraph(
        "We introduced <b>EcoRestore Gen</b>, a lightweight 4.70M-parameter conditional <i>v</i>-prediction DDPM for Sentinel-2 cloud removal trainable in 31.3 minutes on a single 6 GB consumer GPU. Combining leakage-free native 64×64 curation, explicit cloud-mask conditioning, and outside-cloud preservation (L<sub>pres</sub>) achieves 26.14 dB in-cloud PSNR (+12.68 dB over Telea), lowers clear-region distortion by 13.4%, doubles downstream EuroSAT semantic agreement, yields calibrated epistemic uncertainty (<i>r</i> = +0.6747), and confirms 0.00% memorization.",
        s_body
    ))
    story.append(Paragraph(
        "Future work will integrate cloud-penetrating <b>Sentinel-1 SAR</b> conditioning to resolve dense &gt;80% occlusion, incorporate <b>NIR/SWIR bands</b> (B8, B11, B12) to separate snow from clouds via NDSI, scale training across all four seasons of SEN12MS-CR, and explore latent diffusion for 256×256 wide-swath restoration.",
        s_body
    ))

    # --- REFERENCES ---
    story.append(Paragraph("REFERENCES", s_sec))
    refs = [
        "[1] A. Telea, “An image inpainting technique based on the fast marching method,” <i>J. Graphics Tools</i>, vol. 9, no. 1, pp. 23–34, 2004.",
        "[2] P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros, “Image-to-image translation with conditional adversarial networks,” in <i>Proc. IEEE/CVF CVPR</i>, 2017, pp. 1125–1134.",
        "[3] K. Enomoto et al., “Filmy cloud removal on satellite imagery with multispectral conditional generative adversarial nets,” in <i>Proc. IEEE/CVF CVPRW</i>, 2017, pp. 48–56.",
        "[4] A. Meraner, P. Ebel, X. X. Zhu, and M. Schmitt, “Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion,” <i>ISPRS J. Photogramm. Remote Sens.</i>, vol. 166, pp. 333–346, 2020.",
        "[5] J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” in <i>Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, vol. 33, pp. 6840–6851, 2020.",
        "[6] J. Song, C. Meng, and S. Ermon, “Denoising diffusion implicit models,” in <i>Proc. ICLR</i>, 2021.",
        "[7] C. Saharia et al., “Palette: Image-to-image diffusion models,” in <i>Proc. ACM SIGGRAPH</i>, 2022, pp. 1–10.",
        "[8] T. Salimans and J. Ho, “Progressive distillation for fast sampling of diffusion models,” in <i>Proc. ICLR</i>, 2022.",
        "[9] R. Jing, F. Duan, F. Lu, M. Zhang, and W. Zhao, “Denoising diffusion probabilistic feature-based network for cloud removal in Sentinel-2 imagery,” <i>Remote Sensing</i>, vol. 15, no. 9, p. 2217, 2023.",
        "[10] X. Zou et al., “DiffCR: A fast conditional diffusion framework for cloud removal from optical satellite images,” <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 62, pp. 1–14, 2024.",
        "[11] P. Ebel, A. Meraner, M. Schmitt, and X. X. Zhu, “Multisensor data fusion for cloud removal in global and all-season Sentinel-2 imagery,” <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 59, no. 7, pp. 5866–5878, 2021.",
        "[12] P. Helber, B. Bischke, A. Dengel, and D. Borth, “EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification,” <i>IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.</i>, vol. 12, no. 7, pp. 2217–2226, 2019."
    ]
    for r in refs:
        story.append(Paragraph(r, s_ref))

    doc.build(story)
    print(f"Successfully generated IEEE PDF: {OUT_PDF}")


if __name__ == "__main__":
    build_pdf()
