#!/usr/bin/env python3
"""
EcoRestore Studio — Interactive Live GPU Cloud-Removal Web Application
======================================================================
Launch:
    python app/ecorestore_studio.py
Then open http://127.0.0.1:7860 in your browser!

Features for Live Defense Demo:
  1. Select real held-out Sentinel-2 test scenes (<30%, 30-60%, >60% clouds).
  2. Interactive Cloud Brush: paint custom clouds directly on satellite imagery with mouse!
  3. Side-by-side Live GPU comparison in ~2s:
       Telea (2004) vs. UNet-L1 vs. Pix2Pix cGAN vs. DDPM Var. C vs. DDPM + RePaint (CVPR 2022)
  4. Live In-Cloud PSNR, SSIM, MAE_outside metrics + Epistemic Uncertainty Heatmap (K=5).
  5. Live Frozen EuroSAT ResNet-18 Top-3 Land-Cover Semantic Classification bars.
  6. 256x256 (2.56 km x 2.56 km) Wide-Swath Stitched Scene Viewer.
"""

import base64
import io
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from flask import Flask, jsonify, render_template_string, request
from PIL import Image
from scipy.ndimage import gaussian_filter

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data.dataset import EcoRestorePairedDataset
from evaluation.evaluate import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    compute_tile_metrics,
    load_ddpm_variant,
    load_eurosat_classifiers,
    telea_inpaint_batch,
)
from models.baselines import ConditionalGeneratorUNet
from models.pretrained_unet import PretrainedResNet34UNet
from training.train_eurosat import EUROSAT_CLASSES

app = Flask(__name__)

# Global GPU models & test dataset loaded once at startup
STATE = {}


def np01_to_b64_png(img_chw: np.ndarray, upscale: int = 3) -> str:
    """Convert (3, H, W) float [0, 1] array to crisp nearest-neighbor upscaled PNG data URL."""
    arr = np.clip(img_chw.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    pil = Image.fromarray(arr)
    if upscale > 1:
        pil = pil.resize((pil.width * upscale, pil.height * upscale), Image.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def heatmap_to_b64_png(map_hw: np.ndarray, upscale: int = 3) -> str:
    """Convert 2D uncertainty array (H, W) to inferno colormap PNG data URL."""
    vmax = max(float(np.percentile(map_hw, 99.5)), 1e-4)
    norm = np.clip(map_hw / vmax, 0.0, 1.0)
    rgba = (cm.inferno(norm)[:, :, :3] * 255.0).astype(np.uint8)
    pil = Image.fromarray(rgba)
    if upscale > 1:
        pil = pil.resize((pil.width * upscale, pil.height * upscale), Image.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@torch.no_grad()
def eurosat_top3(classifiers, img_01: np.ndarray, device: torch.device):
    x = torch.from_numpy(img_01[None]).float().to(device)
    x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    probs = sum(F.softmax(clf(x), dim=1) for clf in classifiers) / len(classifiers)
    p = probs[0].cpu().numpy()
    top_idx = np.argsort(p)[::-1][:3]
    return [{"class": EUROSAT_CLASSES[int(i)], "prob": round(float(p[i]) * 100.0, 1)} for i in top_idx]


def init_models():
    with open(REPO / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    STATE["device"] = device
    STATE["gpu_name"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    ft_ckpt = REPO / "checkpoints" / "variant_D_finetuned_best.pth"
    ddpm_ckpt = ft_ckpt if ft_ckpt.exists() else (REPO / "checkpoints" / "variant_C_best.pth")
    _, diffusion, _ = load_ddpm_variant(cfg, "C", ddpm_ckpt, device)
    STATE["diffusion"] = diffusion
    STATE["ddpm_label"] = "Var. D Fine-Tunée + Halo-RePaint ★" if ft_ckpt.exists() else "Halo-RePaint ★"

    unet_path = REPO / "checkpoints" / "unet_l1_best.pth"
    if unet_path.exists():
        unet = ConditionalGeneratorUNet(base_channels=32, channel_mult=[1, 2, 4, 4], num_res_blocks=1).to(device)
        unet.load_state_dict(torch.load(unet_path, map_location=device, weights_only=False)["model_state"])
        unet.eval()
        STATE["unet_l1"] = unet

    gan_path = REPO / "checkpoints" / "pix2pix_cgan_best.pth"
    if gan_path.exists():
        gan = ConditionalGeneratorUNet(base_channels=32, channel_mult=[1, 2, 4, 4], num_res_blocks=1).to(device)
        gan.load_state_dict(torch.load(gan_path, map_location=device, weights_only=False)["model_state"])
        gan.eval()
        STATE["pix2pix"] = gan

    tl_path = REPO / "checkpoints" / "resnet34_tl_best.pth"
    if tl_path.exists():
        tl = PretrainedResNet34UNet(pretrained=False).to(device)
        tl.load_state_dict(torch.load(tl_path, map_location=device, weights_only=False)["model_state"])
        tl.eval()
        STATE["resnet34_tl"] = tl

    clfs = load_eurosat_classifiers(
        [str(REPO / "checkpoints" / f"eurosat_seed{s}.pth") for s in [42, 123, 456]], device
    )
    STATE["classifiers"] = clfs

    ds = EcoRestorePairedDataset(str(REPO / "data" / "processed_64"), split="test", protocol="controlled", augment=False)
    STATE["dataset"] = ds

    # Curate 12 varied preset test tiles across all 3 strata
    presets = []
    picked = {"lt30": 0, "30_60": 0, "gt60": 0}
    for i, m in enumerate(ds.metadata):
        c = m["cloud_coverage"]
        b = "lt30" if c < 0.30 else ("30_60" if c <= 0.60 else "gt60")
        lbl_b = "< 30%" if b == "lt30" else ("30–60%" if b == "30_60" else "> 60%")
        if picked[b] < 4:
            picked[b] += 1
            presets.append({
                "idx": i,
                "label": f"[{lbl_b}] {m['roi']} — Tuile #{i} ({c*100:.1f}% nuages)",
            })
    STATE["presets"] = presets
    print(f"[EcoRestore Studio] Ready on {STATE['gpu_name']} with {len(presets)} test presets!")


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>EcoRestore Studio — Live GPU Cloud Removal</title>
<style>
  :root {
    --bg: #08121e; --card: #102132; --card2: #162c42; --border: #23405c;
    --teal: #14b8a6; --blue: #38bdf8; --amber: #f59e0b; --text: #f1f5f9; --muted: #94a3b8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg); color: var(--text); padding: 18px 22px 40px; }
  .top { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 16px; flex-wrap: wrap; gap: 10px; }
  .top h1 { font-size: 1.45rem; color: #fff; }
  .top .sub { font-size: 0.86rem; color: var(--muted); }
  .gpu-pill { background: rgba(20,184,166,0.16); border: 1px solid var(--teal); color: #5eead4; padding: 6px 14px; border-radius: 999px; font-size: 0.82rem; font-weight: 700; }

  .controls { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px 18px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-bottom: 16px; }
  select, input[type=range], button { font-family: inherit; }
  select { background: var(--card2); color: #fff; border: 1px solid var(--border); padding: 8px 12px; border-radius: 8px; font-size: 0.9rem; min-width: 270px; }
  .btn { background: var(--card2); color: #fff; border: 1px solid var(--border); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.88rem; transition: 0.15s; }
  .btn:hover { border-color: var(--blue); }
  .btn-run { background: linear-gradient(135deg, #14b8a6, #0284c7); border: none; padding: 10px 20px; font-size: 0.95rem; font-weight: 700; box-shadow: 0 4px 14px rgba(20,184,166,0.3); }
  .btn-run:hover { opacity: 0.93; transform: translateY(-1px); }

  .workspace { display: grid; grid-template-columns: 260px 1fr; gap: 16px; }
  @media (max-width: 900px) { .workspace { grid-template-columns: 1fr; } }

  .paint-box { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px; text-align: center; }
  .paint-box h3 { font-size: 0.95rem; margin-bottom: 6px; color: var(--blue); }
  .paint-box p { font-size: 0.78rem; color: var(--muted); margin-bottom: 10px; }
  .canvas-wrap { position: relative; width: 192px; height: 192px; margin: 0 auto 10px; border: 2px solid var(--teal); border-radius: 8px; overflow: hidden; cursor: crosshair; }
  canvas { position: absolute; left: 0; top: 0; image-rendering: pixelated; }

  .results-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; }
  .res-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 10px; text-align: center; }
  .res-card.highlight { border: 2px solid var(--teal); background: linear-gradient(180deg, #112a3d, #102132); }
  .res-card h4 { font-size: 0.86rem; margin-bottom: 6px; color: #fff; }
  .res-card img { width: 160px; height: 160px; border-radius: 6px; image-rendering: pixelated; background: #050b12; display: block; margin: 0 auto 8px; }
  .metrics { font-size: 0.76rem; color: #cbd5e1; line-height: 1.45; }
  .metrics b { color: #5eead4; }

  .bottom-row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
  @media (max-width: 900px) { .bottom-row { grid-template-columns: 1fr; } }
  .panel-card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px 18px; }
  .panel-card h3 { font-size: 0.96rem; color: var(--amber); margin-bottom: 10px; }
  .bar-row { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; font-size: 0.82rem; }
  .bar-lbl { width: 135px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .bar-track { flex: 1; height: 10px; background: #091522; border-radius: 99px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--teal); border-radius: 99px; }
  .status { font-size: 0.85rem; color: #5eead4; font-weight: 600; }
</style>
</head>
<body>
  <div class="top">
    <div>
      <h1>EcoRestore Studio — Démonstration Interactive Multi-Modèles</h1>
      <div class="sub">Saad-Eddine ID HAISSOUN &amp; EL MESKINI Mahdi &bull; Comparaison Live : Telea vs UNet-L1 vs Pix2Pix cGAN vs DDPM + RePaint</div>
    </div>
    <div class="gpu-pill">⚡ GPU Actif : {{ gpu_name }}</div>
  </div>

  <div class="controls">
    <div>
      <label style="font-size:0.8rem;color:var(--muted);display:block;margin-bottom:3px;">Scène de Test Sentinel-2 (5 ROIs inédites) :</label>
      <select id="presetSelect" onchange="loadPreset()">
        {% for p in presets %}
        <option value="{{ p.idx }}">{{ p.label }}</option>
        {% endfor %}
      </select>
    </div>
    <div>
      <label style="font-size:0.8rem;color:var(--muted);display:block;margin-bottom:3px;">Taille Pinceau Nuage : <span id="bVal">10</span> px</label>
      <input type="range" id="brushSize" min="4" max="24" value="10" oninput="document.getElementById('bVal').innerText=this.value">
    </div>
    <button class="btn" onclick="resetRealCloud()">☁️ Nuage Réel</button>
    <button class="btn" onclick="clearForCustomBrush()">🖌️ Scène Claire (Dessiner)</button>
    <label class="btn" style="display:inline-flex;align-items:center;gap:6px;">
      📤 Importer Image (PNG/JPG)
      <input type="file" id="uploadInput" accept="image/*" style="display:none;" onchange="handleUpload(this)">
    </label>
    <button class="btn btn-run" id="runBtn" onclick="runComparison()">🚀 Restaurer &amp; Comparer (Live GPU)</button>
    <span class="status" id="statusTxt">Prêt</span>
  </div>

  <div class="workspace">
    <div class="paint-box">
      <h3>Pinceau de Nuage Interactif</h3>
      <p>Dessinez un nuage avec la souris directement sur l'image satellite (64×64 natif, 10 m/px) !</p>
      <div class="canvas-wrap">
        <canvas id="bgCanvas" width="64" height="64" style="width:192px;height:192px;"></canvas>
        <canvas id="maskCanvas" width="64" height="64" style="width:192px;height:192px;"></canvas>
      </div>
      <div style="font-size:0.8rem;color:var(--muted);">Couverture nuageuse : <strong id="covTxt" style="color:#fff;">--%</strong></div>
    </div>

    <div class="results-grid" id="resultsGrid">
      <!-- Cards injected dynamically -->
    </div>
  </div>

  <div class="bottom-row">
    <div class="panel-card">
      <h3>🎯 Juge Sémantique EuroSAT (ResNet-18 Gelé — Top-3 Classes)</h3>
      <div id="eurosatPanel" style="font-size:0.85rem;color:var(--muted);">Lancez une restauration pour comparer les prédictions EuroSAT.</div>
    </div>
    <div class="panel-card">
      <h3>🌍 Extension Multi-Échelle : Scène Complète 256×256 (2,56 km × 2,56 km)</h3>
      <p style="font-size:0.82rem;color:var(--muted);margin-bottom:8px;">Restauration sans couture par fenêtres glissantes Hann 64×64 + RePaint :</p>
      <img src="/scene256" style="max-width:100%;border-radius:8px;border:1px solid var(--border);" onerror="this.style.display='none'">
    </div>
  </div>

<script>
const bgCanvas = document.getElementById('bgCanvas');
const bgCtx = bgCanvas.getContext('2d');
const maskCanvas = document.getElementById('maskCanvas');
const maskCtx = maskCanvas.getContext('2d');

let currentTile = null;
let customMode = false;
let uploadedB64 = null;
let painting = false;
let maskGrid = new Uint8Array(64 * 64);

function updateCovText() {
  let s = 0;
  for (let i = 0; i < 4096; i++) if (maskGrid[i] > 0) s++;
  document.getElementById('covTxt').innerText = ((s / 4096) * 100).toFixed(1) + '%';
}

function renderMaskOverlay() {
  const imgData = maskCtx.createImageData(64, 64);
  for (let i = 0; i < 4096; i++) {
    if (maskGrid[i] > 0) {
      imgData.data[i*4] = 245;
      imgData.data[i*4+1] = 248;
      imgData.data[i*4+2] = 255;
      imgData.data[i*4+3] = customMode ? 235 : 95;
    }
  }
  maskCtx.putImageData(imgData, 0, 0);
  updateCovText();
}

function paintAt(e) {
  if (!painting) return;
  const rect = maskCanvas.getBoundingClientRect();
  const x = Math.floor(((e.clientX - rect.left) / rect.width) * 64);
  const y = Math.floor(((e.clientY - rect.top) / rect.height) * 64);
  const r = Math.max(1, Math.floor(parseInt(document.getElementById('brushSize').value) / 3));
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      if (dx*dx + dy*dy <= r*r) {
        const nx = x + dx, ny = y + dy;
        if (nx >= 0 && nx < 64 && ny >= 0 && ny < 64) maskGrid[ny * 64 + nx] = 1;
      }
    }
  }
  renderMaskOverlay();
}

maskCanvas.addEventListener('mousedown', e => { painting = true; paintAt(e); });
window.addEventListener('mouseup', () => { painting = false; });
maskCanvas.addEventListener('mousemove', paintAt);

async function loadPreset() {
  const idx = document.getElementById('presetSelect').value;
  const res = await fetch('/api/preset/' + idx);
  currentTile = await res.json();
  resetRealCloud();
  runComparison();
}

function drawB64OnBg(b64) {
  const im = new Image();
  im.onload = () => { bgCtx.drawImage(im, 0, 0, 64, 64); };
  im.src = b64;
}

function resetRealCloud() {
  if (!currentTile) return;
  customMode = false;
  uploadedB64 = null;
  drawB64OnBg(currentTile.cloudy_raw_b64);
  for (let i = 0; i < 4096; i++) maskGrid[i] = currentTile.mask_flat[i];
  renderMaskOverlay();
}

function clearForCustomBrush() {
  if (!currentTile) return;
  customMode = true;
  uploadedB64 = null;
  drawB64OnBg(currentTile.clear_raw_b64);
  maskGrid.fill(0);
  renderMaskOverlay();
  document.getElementById('statusTxt').innerText = 'Dessinez un nuage avec la souris puis cliquez Restaurer !';
}

function handleUpload(input) {
  const file = input.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = e => {
    const im = new Image();
    im.onload = () => {
      bgCtx.drawImage(im, 0, 0, 64, 64);
      uploadedB64 = bgCanvas.toDataURL('image/png');
      customMode = true;
      maskGrid.fill(0);
      renderMaskOverlay();
      document.getElementById('statusTxt').innerText = 'Image importée ! Dessinez un nuage à la souris puis cliquez Restaurer.';
    };
    im.src = e.target.result;
  };
  reader.readAsDataURL(file);
}

function renderBars(title, items, color) {
  let html = `<div style="margin-bottom:8px;"><div style="font-weight:700;color:#fff;margin-bottom:4px;">${title}</div>`;
  for (const it of items) {
    html += `<div class="bar-row"><div class="bar-lbl">${it.class}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${it.prob}%;background:${color};"></div></div>
      <div style="width:44px;text-align:right;">${it.prob}%</div></div>`;
  }
  return html + '</div>';
}

async function runComparison() {
  const idx = document.getElementById('presetSelect').value;
  const btn = document.getElementById('runBtn');
  btn.disabled = true;
  document.getElementById('statusTxt').innerText = 'Inférence GPU multi-modèles en cours...';
  const resp = await fetch('/api/restore', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ idx: parseInt(idx), custom_mode: customMode, uploaded_b64: uploadedB64, mask_flat: Array.from(maskGrid) })
  });
  const data = await resp.json();
  btn.disabled = false;
  document.getElementById('statusTxt').innerText = `Terminé en ${data.total_sec} s sur GPU`;

  const grid = document.getElementById('resultsGrid');
  grid.innerHTML = '';
  for (const card of data.cards) {
    const div = document.createElement('div');
    div.className = 'res-card' + (card.highlight ? ' highlight' : '');
    div.innerHTML = `<h4>${card.title}</h4><img src="${card.img}">
      <div class="metrics">${card.metrics_html}</div>`;
    grid.appendChild(div);
  }

  document.getElementById('eurosatPanel').innerHTML =
    `<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;">` +
    renderBars('Vérité Terrain (Clair)', data.eurosat.gt, '#38bdf8') +
    renderBars('Entrée Nuageuse', data.eurosat.cloudy, '#f43f5e') +
    renderBars('DDPM + RePaint ★', data.eurosat.repaint, '#14b8a6') +
    `</div>`;
}

window.onload = loadPreset;
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE, gpu_name=STATE["gpu_name"], presets=STATE["presets"])


@app.route("/scene256")
def scene256():
    from flask import send_file
    p = REPO / "results" / "figures" / "fig10_repaint_and_256x256_scene.png"
    if p.exists():
        return send_file(p, mimetype="image/png")
    return ("", 404)


@app.route("/api/preset/<int:idx>")
def api_preset(idx: int):
    ds = STATE["dataset"]
    clear_01 = ds.clear[idx].transpose(2, 0, 1).astype(np.float32)
    cloudy_01 = ds.cloudy[idx].transpose(2, 0, 1).astype(np.float32)
    mask_01 = (ds.mask[idx] > 0.5).astype(np.uint8)
    return jsonify({
        "idx": idx,
        "clear_raw_b64": np01_to_b64_png(clear_01, upscale=1),
        "cloudy_raw_b64": np01_to_b64_png(cloudy_01, upscale=1),
        "mask_flat": mask_01.flatten().tolist(),
    })


@app.route("/api/restore", methods=["POST"])
def api_restore():
    req = request.get_json()
    idx = int(req["idx"])
    custom_mode = bool(req.get("custom_mode", False))
    mask_flat = np.array(req["mask_flat"], dtype=np.float32).reshape(64, 64)
    if mask_flat.sum() < 12:
        # Guarantee a valid mask if user clicked clear without drawing yet
        mask_flat[20:44, 20:44] = 1.0

    ds = STATE["dataset"]
    device = STATE["device"]
    uploaded_b64 = req.get("uploaded_b64")
    if uploaded_b64 and "," in uploaded_b64:
        raw_bytes = base64.b64decode(uploaded_b64.split(",", 1)[1])
        pil_up = Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize((64, 64), Image.BILINEAR)
        clear_01 = (np.asarray(pil_up, dtype=np.float32) / 255.0).transpose(2, 0, 1)
    else:
        clear_01 = ds.clear[idx].transpose(2, 0, 1).astype(np.float32)

    if custom_mode:
        # Synthesize realistic soft cloud opacity from user brush on clear ground
        alpha = np.clip(gaussian_filter(mask_flat, sigma=1.8) * 1.15, 0.0, 0.96)
        cloudy_01 = np.clip((1.0 - alpha[None]) * clear_01 + alpha[None] * 0.93, 0.0, 1.0).astype(np.float32)
        mask_01 = (alpha > 0.15).astype(np.float32)[None, :, :]
    else:
        cloudy_01 = ds.cloudy[idx].transpose(2, 0, 1).astype(np.float32)
        mask_01 = (mask_flat > 0.5).astype(np.float32)[None, :, :]
        # If user painted EXTRA clouds in real mode, composite them too!
        orig_m = (ds.mask[idx] > 0.5).astype(np.float32)
        extra = np.clip(mask_flat - orig_m, 0.0, 1.0)
        if extra.sum() > 4:
            alpha = np.clip(gaussian_filter(extra, sigma=1.5) * 1.15, 0.0, 0.95)
            cloudy_01 = np.clip((1.0 - alpha[None]) * cloudy_01 + alpha[None] * 0.93, 0.0, 1.0).astype(np.float32)

    t_all = time.time()
    y_t = (torch.from_numpy(cloudy_01[None]).float() * 2.0 - 1.0).to(device)
    m_t = torch.from_numpy(mask_01[None]).float().to(device)

    def fmt_m(pred_01, ms_txt=""):
        pc, sc, _, _, mo = compute_tile_metrics(pred_01, clear_01, mask_01)
        extra_t = f"<br><span style='color:#94a3b8'>{ms_txt}</span>" if ms_txt else ""
        return f"PSNR: <b>{pc:.2f} dB</b><br>SSIM: {sc:.3f} · MAE<sub>out</sub>: {mo:.4f}{extra_t}"

    cards = [{
        "title": "Entrée Nuageuse",
        "img": np01_to_b64_png(cloudy_01),
        "metrics_html": fmt_m(cloudy_01, f"Couverture: {mask_01.mean()*100:.1f}%"),
        "highlight": False,
    }]

    # 1. Telea
    t0 = time.time()
    telea_01 = telea_inpaint_batch(cloudy_01[None], mask_01[None])[0]
    cards.append({
        "title": "Telea (Classique)",
        "img": np01_to_b64_png(telea_01),
        "metrics_html": fmt_m(telea_01, f"{(time.time()-t0)*1000:.1f} ms"),
        "highlight": False,
    })

    # 2. UNet-L1
    if "unet_l1" in STATE:
        t0 = time.time()
        with torch.no_grad():
            u_01 = ((STATE["unet_l1"](y_t, m_t) + 1.0) / 2.0).clamp(0, 1)[0].cpu().numpy()
        cards.append({
            "title": "UNet-L1 (CNN)",
            "img": np01_to_b64_png(u_01),
            "metrics_html": fmt_m(u_01, f"{(time.time()-t0)*1000:.1f} ms · Sans incertitude"),
            "highlight": False,
        })

    # 3. Pix2Pix cGAN
    if "pix2pix" in STATE:
        t0 = time.time()
        with torch.no_grad():
            g_01 = ((STATE["pix2pix"](y_t, m_t) + 1.0) / 2.0).clamp(0, 1)[0].cpu().numpy()
        cards.append({
            "title": "Pix2Pix cGAN",
            "img": np01_to_b64_png(g_01),
            "metrics_html": fmt_m(g_01, f"{(time.time()-t0)*1000:.1f} ms · PatchGAN"),
            "highlight": False,
        })

    # 4. DDPM + RePaint (K=5 parallel batch draws on GPU!)
    t0 = time.time()
    y_rep = y_t.repeat(5, 1, 1, 1)
    m_rep = m_t.repeat(5, 1, 1, 1)
    torch.manual_seed(42)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        rep_out = STATE["diffusion"].repaint_sample_loop(
            y_rep.shape, cloud_mask=m_rep, cloudy_image=y_rep, ddim_steps=35, eta=0.5, jump_n_sample=2
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_rep = (time.time() - t0) * 1000.0
    rep_draws = ((rep_out.float() + 1.0) / 2.0).clamp(0, 1).cpu().numpy()
    rep_mean = rep_draws.mean(axis=0)
    rep_unc = rep_draws.var(axis=0).mean(axis=0)

    best_out = rep_mean
    if "resnet34_tl" in STATE:
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            tl_01 = ((STATE["resnet34_tl"](y_t, m_t).float() + 1.0) / 2.0).clamp(0, 1)[0].cpu().numpy()
        hybrid_01 = np.clip(0.50 * tl_01 + 0.50 * rep_mean, 0.0, 1.0).astype(np.float32)
        best_out = hybrid_01
        cards.append({
            "title": "Hybrid TL + DDPM ★",
            "img": np01_to_b64_png(hybrid_01),
            "metrics_html": fmt_m(hybrid_01, f"{dt_rep:.0f} ms · ResNet34-TL + RePaint"),
            "highlight": True,
        })
    else:
        cards.append({
            "title": STATE.get("ddpm_label", "Halo-RePaint ★"),
            "img": np01_to_b64_png(rep_mean),
            "metrics_html": fmt_m(rep_mean, f"{dt_rep:.0f} ms (K=5) · Fine-Tuné"),
            "highlight": True,
        })

    cards.append({
        "title": "Incertitude (K=5)",
        "img": heatmap_to_b64_png(rep_unc),
        "metrics_html": f"Variance épistémique<br>Max: <b>{rep_unc.max():.4f}</b><br><span style='color:#94a3b8'>0 hors nuages</span>",
        "highlight": False,
    })

    cards.append({
        "title": "Vérité Terrain",
        "img": np01_to_b64_png(clear_01),
        "metrics_html": "Sentinel-2 Clair<br><b>10 m/pixel natif</b><br><span style='color:#94a3b8'>64×64 (0 resize)</span>",
        "highlight": False,
    })

    eurosat = {
        "gt": eurosat_top3(STATE["classifiers"], clear_01, device),
        "cloudy": eurosat_top3(STATE["classifiers"], cloudy_01, device),
        "repaint": eurosat_top3(STATE["classifiers"], best_out, device),
    }

    return jsonify({
        "total_sec": round(time.time() - t_all, 2),
        "cards": cards,
        "eurosat": eurosat,
    })


if __name__ == "__main__":
    init_models()
    print("\n>>> Ouvrez dans votre navigateur : http://127.0.0.1:7860 <<<\n")
    app.run(host="127.0.0.1", port=7860, debug=False)
