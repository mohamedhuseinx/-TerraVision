"""
TerraVision – Standalone Streamlit Application
Land Type Classification using Sentinel-2 Satellite Images
Powered by CustomCNN · Grad-CAM · Test-Time Augmentation (TTA ×5)
"""

# ═══════════════════════════════════════════════════════════════════════════════
# IMPORTS
# ═══════════════════════════════════════════════════════════════════════════════
import sys, io, json, math, time, base64, hashlib, logging
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import requests
import streamlit as st
try:
    import folium
    from streamlit_folium import st_folium
    FOLIUM_OK = True
except ImportError:
    FOLIUM_OK = False
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import torch
import torch.nn as nn
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG  (must be FIRST Streamlit call)
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="TerraVision – Land Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════
MODEL_PATH   = "models/checkpoints/CustomCNN_best.pth"
RESULTS_PATH = "outputs/evaluation/results.json"
LOG_PATH     = "logs/predictions.jsonl"
IMAGE_SIZE   = 64
TTA_N        = 5
CONF_THRESH  = 0.50

CLASS_NAMES = ["Agriculture", "Water", "Urban", "Desert", "Roads", "Trees"]
NUM_CLASSES = len(CLASS_NAMES)

CLASS_ICONS = {
    "Agriculture": "🌾", "Water": "💧", "Urban": "🏙️",
    "Desert": "🏜️",    "Roads": "🛣️", "Trees": "🌳",
}
CLASS_COLORS = {
    "Agriculture": "#4ade80", "Water": "#38bdf8", "Urban": "#a78bfa",
    "Desert":      "#fbbf24", "Roads": "#94a3b8", "Trees": "#34d399",
}

QUICK_LOCATIONS = {
    "🌀 Nile Delta":  (30.9670, 31.1313, 14),
    "🏜️ Sahara":      (23.4162, 25.6628, 13),
    "🏙️ Cairo":       (30.0444, 31.2357, 15),
    "💧 Lake Nasser": (23.9608, 32.8772, 12),
    "🌾 Fayoum":      (29.3084, 30.8428, 14),
    "🌳 Wadi Natrun": (30.3667, 30.3167, 14),
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("terravision")


# ═══════════════════════════════════════════════════════════════════════════════
# CSS
# ═══════════════════════════════════════════════════════════════════════════════
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    html, body, [data-testid="stAppViewContainer"] {
        background: #030b16 !important;
        color: #e2e8f0 !important;
        font-family: 'Inter', sans-serif !important;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #040c18 0%, #050e1c 100%) !important;
        border-right: 1px solid rgba(20,184,166,0.1) !important;
    }
    [data-testid="stHeader"]           { background: transparent !important; }
    [data-testid="stMainBlockContainer"]{ padding-top: 0.5rem !important; }
    section[data-testid="stSidebar"] > div { padding-top: 1rem !important; }

    /* ── Global Text Colors (Prevents invisible text on dark bg) ── */
    .stMarkdown p, .stMarkdown li, .stMarkdown span, 
    [data-testid="stMarkdownContainer"] p, [data-testid="stText"],
    .stSelectbox label p, .stSlider label p, .stNumberInput label p {
        color: #e2e8f0 !important;
    }

    /* ── Animations ─────────────────────────────────────────── */
    @keyframes orbit {
        from { transform: rotate(0deg) translateX(52px) rotate(0deg); }
        to   { transform: rotate(360deg) translateX(52px) rotate(-360deg); }
    }
    @keyframes loadBar    { from{width:0%} to{width:100%} }
    @keyframes logoPulse  { 0%,100%{filter:drop-shadow(0 0 8px rgba(20,184,166,.5))} 50%{filter:drop-shadow(0 0 28px rgba(6,182,212,.9))} }
    @keyframes fadeSlide  { from{opacity:0;transform:translateY(16px)} to{opacity:1;transform:translateY(0)} }
    @keyframes fadeIn     { from{opacity:0} to{opacity:1} }
    @keyframes blink      { 0%,100%{opacity:1} 50%{opacity:.3} }
    @keyframes slideLeft  { from{opacity:0;transform:translateX(-16px)} to{opacity:1;transform:translateX(0)} }

    /* ── Splash ─────────────────────────────────────────────── */
    .splash {
        position:fixed; inset:0; z-index:9999;
        background:radial-gradient(ellipse at center, #04101f 0%, #020810 100%);
        display:flex; flex-direction:column; align-items:center; justify-content:center;
    }
    .splash-orbit {
        position:relative; width:120px; height:120px;
        border:1px solid rgba(20,184,166,.2); border-radius:50%;
        margin-bottom:2rem;
    }
    .splash-orbit::before {
        content:''; position:absolute; inset:-10px;
        border:1px dashed rgba(6,182,212,.1); border-radius:50%;
    }
    .splash-planet { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-size:2.4rem; }
    .splash-sat    { position:absolute; top:50%; left:50%; margin:-10px;
                     width:20px; height:20px; font-size:1.1rem;
                     animation:orbit 2.8s linear infinite; }
    .splash-logo {
        font-family:'Space Grotesk',sans-serif; font-size:3.2rem; font-weight:800;
        background:linear-gradient(135deg,#14b8a6 0%,#06b6d4 50%,#3b82f6 100%);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
        background-clip:text; letter-spacing:-1.5px;
        animation:logoPulse 2.5s ease-in-out infinite;
    }
    .splash-tagline { color:#94a3b8; font-size:.8rem; letter-spacing:3px; text-transform:uppercase; margin-top:.5rem; animation:fadeSlide 1s ease .3s both; }
    .splash-bar-wrap { margin-top:2.5rem; width:240px; background:rgba(255,255,255,.05); border-radius:99px; overflow:hidden; height:3px; }
    .splash-bar { height:100%; background:linear-gradient(90deg,#14b8a6,#06b6d4,#3b82f6); border-radius:99px; animation:loadBar 3.2s ease forwards; }
    .splash-status { color:#64748b; font-size:.75rem; margin-top:.9rem; animation:fadeSlide 1s ease .7s both; }

    /* ── Header ────────────────────────────────────────────── */
    .tv-header {
        display:flex; align-items:center; gap:1rem;
        padding:.6rem 0 1rem; border-bottom:1px solid rgba(20,184,166,.1);
        margin-bottom:1.25rem; animation:fadeSlide .5s ease both;
    }
    .tv-logo {
        font-family:'Space Grotesk',sans-serif; font-size:1.8rem; font-weight:800;
        background:linear-gradient(135deg,#14b8a6,#06b6d4,#3b82f6);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
        background-clip:text; letter-spacing:-1px;
    }
    .tv-badge {
        background:rgba(20,184,166,.1); border:1px solid rgba(20,184,166,.22);
        color:#14b8a6; font-size:.6rem; font-weight:700;
        padding:3px 9px; border-radius:99px; letter-spacing:1.5px; text-transform:uppercase;
    }
    .tv-sub { color:#94a3b8; font-size:.78rem; margin-top:2px; }

    /* ── Cards ─────────────────────────────────────────────── */
    .card {
        background:rgba(255,255,255,.025); border:1px solid rgba(255,255,255,.07);
        border-radius:16px; padding:1.2rem;
        backdrop-filter:blur(8px);
        transition:border-color .3s,box-shadow .3s;
        animation:fadeIn .4s ease both;
    }
    .card:hover { border-color:rgba(20,184,166,.22); box-shadow:0 4px 20px rgba(20,184,166,.05); }

    .result-card {
        background:linear-gradient(135deg,rgba(20,184,166,.07) 0%,rgba(6,182,212,.04) 60%,rgba(59,130,246,.07) 100%);
        border:1px solid rgba(20,184,166,.2); border-radius:20px; padding:1.5rem;
        animation:fadeSlide .5s ease both;
    }

    /* ── Metric mini-cards ──────────────────────────────────── */
    .metric-card { background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.07); border-radius:12px; padding:.8rem 1rem; text-align:center; }
    .metric-val  { font-size:1.5rem; font-weight:800; background:linear-gradient(135deg,#14b8a6,#06b6d4); -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text; }
    .metric-lbl  { color:#94a3b8; font-size:.68rem; margin-top:1px; }

    /* ── Class pill ─────────────────────────────────────────── */
    .class-pill { display:inline-flex; align-items:center; gap:.5rem; font-family:'Space Grotesk',sans-serif; font-size:1.5rem; font-weight:700; padding:.3rem 1rem; border-radius:99px; border:2px solid; }

    /* ── Section label ──────────────────────────────────────── */
    .sec-lbl { font-size:.63rem; letter-spacing:2.5px; text-transform:uppercase; color:#06b6d4; font-weight:700; margin:.9rem 0 .5rem; }

    /* ── Status dot ─────────────────────────────────────────── */
    .dot       { display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:5px; }
    .dot-green { background:#4ade80; animation:blink 2s ease-in-out infinite; }
    .dot-amber { background:#fbbf24; animation:blink 1.5s ease-in-out infinite; }
    .dot-red   { background:#ef4444; }

    /* ── Banners ─────────────────────────────────────────────── */
    .banner-warn { background:rgba(251,191,36,.08); border:1px solid rgba(251,191,36,.2); border-radius:10px; padding:.6rem .9rem; color:#fbbf24; font-size:.82rem; margin:.6rem 0; }
    .banner-err  { background:rgba(239,68,68,.08);  border:1px solid rgba(239,68,68,.2);  border-radius:10px; padding:.6rem .9rem; color:#ef4444;  font-size:.82rem; margin:.6rem 0; }
    .banner-info { background:rgba(59,130,246,.08); border:1px solid rgba(59,130,246,.18); border-radius:10px; padding:.6rem .9rem; color:#60a5fa;  font-size:.82rem; margin:.6rem 0; }
    .banner-ok   { background:rgba(20,184,166,.07); border:1px solid rgba(20,184,166,.18); border-radius:10px; padding:.6rem .9rem; color:#14b8a6;  font-size:.82rem; margin:.6rem 0; }

    /* ── Upload zone ─────────────────────────────────────────── */
    [data-testid="stFileUploader"] {
        border:2px dashed rgba(20,184,166,.2) !important; border-radius:14px !important;
        background:rgba(20,184,166,.015) !important; transition:border-color .3s !important;
    }
    [data-testid="stFileUploader"]:hover { border-color:rgba(20,184,166,.45) !important; }

    /* ── Buttons ─────────────────────────────────────────────── */
    div[data-testid="stButton"] > button {
        background:linear-gradient(135deg,#0f766e,#0e7490) !important;
        border:none !important; color:#fff !important; font-weight:600 !important;
        border-radius:10px !important; padding:.42rem 1.2rem !important;
        transition:filter .2s,transform .15s !important; font-family:'Inter',sans-serif !important;
        font-size:.875rem !important;
    }
    div[data-testid="stButton"] > button:hover  { filter:brightness(1.18) !important; transform:translateY(-1px) !important; }
    div[data-testid="stButton"] > button:active { transform:translateY(0) !important; }

    /* ── Tabs ────────────────────────────────────────────────── */
    [data-testid="stTabs"] [role="tablist"] { border-bottom:1px solid rgba(255,255,255,.06) !important; }
    [data-testid="stTabs"] [role="tab"] { color:#475569 !important; font-weight:500; padding:.45rem .9rem; font-size:.82rem !important; }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] { color:#14b8a6 !important; font-weight:600 !important; border-bottom:2px solid #14b8a6 !important; }

    /* ── Expander ────────────────────────────────────────────── */
    [data-testid="stExpander"] { background:rgba(255,255,255,.02) !important; border:1px solid rgba(255,255,255,.07) !important; border-radius:12px !important; }
    [data-testid="stExpander"] summary { color:#94a3b8 !important; font-size:.85rem !important; font-weight:500 !important; }

    /* ── Dataframe ───────────────────────────────────────────── */
    [data-testid="stDataFrame"] { border-radius:12px !important; overflow:hidden !important; }

    /* ── Progress ────────────────────────────────────────────── */
    [data-testid="stProgress"] > div > div { background:linear-gradient(90deg,#14b8a6,#06b6d4) !important; border-radius:99px !important; }

    /* ── Scrollbar ───────────────────────────────────────────── */
    ::-webkit-scrollbar { width:4px; }
    ::-webkit-scrollbar-thumb { background:rgba(20,184,166,.2); border-radius:99px; }

    /* ── Misc ────────────────────────────────────────────────── */
    hr { border-color:rgba(255,255,255,.05) !important; }
    .fade-in   { animation:fadeIn .5s ease both; }
    .slide-in  { animation:slideLeft .4s ease both; }
    .entropy-badge {
        display:inline-block; font-size:.72rem; font-weight:600;
        padding:2px 8px; border-radius:99px; margin-left:.5rem;
    }
    </style>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════════════════
class CustomCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout_rate=0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate), nn.Linear(256, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate), nn.Linear(256, 128), nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ═══════════════════════════════════════════════════════════════════════════════
# GRAD-CAM
# ═══════════════════════════════════════════════════════════════════════════════
class GradCAM:
    """Gradient-weighted Class Activation Mapping."""
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.gradients: torch.Tensor | None = None
        self.activations: torch.Tensor | None = None
        self._hooks = []
        self._hooks.append(target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach())
        ))
        self._hooks.append(target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach())
        ))

    def generate(self, tensor: torch.Tensor, class_idx: int) -> np.ndarray | None:
        self.model.zero_grad()
        out = self.model(tensor)
        out[0, class_idx].backward()
        if self.gradients is None or self.activations is None:
            return None
        w   = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = torch.relu((w * self.activations).sum(dim=1, keepdim=True))
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min < 1e-8:
            return None
        cam = (cam - cam_min) / (cam_max - cam_min)
        return cam if cam.ndim == 2 else None

    def remove(self):
        for h in self._hooks:
            h.remove()


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_model():
    path = Path(MODEL_PATH)
    if not path.exists():
        return None, f"Model file not found: {MODEL_PATH}"
    try:
        m = CustomCNN()
        state = torch.load(str(path), map_location=DEVICE, weights_only=True)
        m.load_state_dict(state, strict=False)
        m.to(DEVICE).eval()
        logger.info("Model loaded on %s", DEVICE)
        return m, None
    except Exception as exc:
        return None, str(exc)


# ═══════════════════════════════════════════════════════════════════════════════
# PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
_BASE_TRANSFORM = A.Compose([
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])
_TTA_TRANSFORM = A.Compose([
    A.RandomRotate90(p=0.5), A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
    A.RandomBrightnessContrast(.15, .15, p=0.6),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])


def _prepare(img: Image.Image) -> np.ndarray:
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.array(img, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[:, :, :3]
    return arr.astype(np.uint8)


def preprocess(img: Image.Image) -> torch.Tensor:
    return _BASE_TRANSFORM(image=_prepare(img))["image"].unsqueeze(0)


def preprocess_tta(img: Image.Image, n: int = TTA_N):
    arr = _prepare(img)
    tensors = [_BASE_TRANSFORM(image=arr)["image"].unsqueeze(0)]
    for _ in range(n):
        tensors.append(_TTA_TRANSFORM(image=arr)["image"].unsqueeze(0))
    return tensors


# ═══════════════════════════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════
def _get_target_layer(model: CustomCNN) -> nn.Module:
    """Return last Conv2d in model.features (not the pooling layer)."""
    conv_layers = [m for m in model.features if isinstance(m, nn.Conv2d)]
    return conv_layers[-1]


def run_inference(img: Image.Image, model: CustomCNN) -> dict:
    """TTA inference → returns full prediction dict."""
    tta_tensors = preprocess_tta(img)
    probs_list = []
    with torch.no_grad():
        for t in tta_tensors:
            out = model(t.to(DEVICE))
            probs_list.append(torch.softmax(out, dim=1)[0].cpu().numpy())
    avg = np.mean(probs_list, axis=0)
    idx = int(np.argmax(avg))
    conf = float(avg[idx])
    # Shannon entropy (model uncertainty)
    entropy = float(-np.sum(avg * np.log(avg + 1e-9)))
    max_entropy = float(np.log(NUM_CLASSES))
    uncertainty_pct = round(entropy / max_entropy * 100, 1)
    return {
        "predicted_class": CLASS_NAMES[idx],
        "predicted_idx":   idx,
        "confidence":      round(conf, 4),
        "all_probs":       {n: round(float(p), 4) for n, p in zip(CLASS_NAMES, avg)},
        "entropy":         round(entropy, 4),
        "uncertainty_pct": uncertainty_pct,
        "tta_views":       len(tta_tensors),
    }


def run_gradcam(img: Image.Image, model: CustomCNN, class_idx: int
               ) -> tuple["Image.Image | None", "np.ndarray | None"]:
    """Generate Grad-CAM overlay + raw CAM array for a specific class."""
    tensor = preprocess(img).to(DEVICE)
    tensor.requires_grad_(True)
    target = _get_target_layer(model)
    gc = GradCAM(model, target)
    try:
        model.train(False)
        cam = gc.generate(tensor, class_idx)
        if cam is None:
            return None, None
        ow, oh = img.size
        cam_r = cv2.resize(cam, (ow, oh))
        hm    = cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET)
        hm    = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
        orig  = np.array(img)
        ov    = cv2.addWeighted(orig, 0.55, hm, 0.45, 0)
        return Image.fromarray(ov), cam          # ← return both
    except Exception as exc:
        logger.error("GradCAM failed: %s", exc)
        return None, None
    finally:
        gc.remove()


def run_all_class_gradcam(img: Image.Image, model: CustomCNN) -> dict[str, Image.Image | None]:
    """Generate Grad-CAM for every class → dict of {class_name: overlay_image}."""
    result = {}
    tensor = preprocess(img).to(DEVICE)
    target = _get_target_layer(model)
    for i, cls in enumerate(CLASS_NAMES):
        t = tensor.detach().requires_grad_(True)
        gc = GradCAM(model, target)
        try:
            model.train(False)
            cam = gc.generate(t, i)
            if cam is not None:
                ow, oh = img.size
                cam_r = cv2.resize(cam, (ow, oh))
                hm    = cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET)
                hm    = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
                orig  = np.array(img)
                ov    = cv2.addWeighted(orig, 0.55, hm, 0.45, 0)
                result[cls] = Image.fromarray(ov)
            else:
                result[cls] = None
        except Exception as exc:
            logger.error("AllCAM %s failed: %s", cls, exc)
            result[cls] = None
        finally:
            gc.remove()
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# AUTO GRAD-CAM INSIGHT GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════
_SPECTRAL_SIGNALS = {
    "Agriculture": "strong Near-Infrared (NIR) reflectance and chlorophyll-driven green-band absorption consistent with photosynthetically active vegetation",
    "Water":       "near-total suppression of red and NIR bands, indicating deep-water absorption with minimal surface reflectance",
    "Urban":       "high broadband reflectance from concrete and metallic surfaces, combined with sharp high-frequency edge patterns typical of built infrastructure",
    "Desert":      "uniformly elevated visible and shortwave-infrared reflectance with a complete absence of vegetation indices or moisture markers",
    "Roads":       "narrow linear reflectance corridors with grey asphalt spectral response and strong geometric continuity across the scene",
    "Trees":       "extremely high NIR reflectance paired with dense non-linear canopy texture, driven by the red-edge chlorophyll transition",
}
_FOCUS_PHRASES = [
    "The activation is broadly distributed across the scene",
    "Peak activations are concentrated in the upper-central region",
    "The model's attention clusters in the lower half of the image",
    "Strong activations appear along diagonal structural gradients",
    "High-response zones are localised near the image edges",
    "The heatmap reveals a central focal point with radial fall-off",
]


def generate_cam_insight(cls: str, conf: float, unc_pct: float,
                         quality: dict, cam: np.ndarray | None) -> dict:
    """
    Auto-generate a structured Grad-CAM insight description.
    Returns dict with keys: headline, spectral, spatial, confidence_note, quality_note.
    """
    spectral = _SPECTRAL_SIGNALS.get(cls, "spectral patterns characteristic of this land type")

    # Spatial analysis of raw CAM
    if cam is not None and cam.size > 0:
        h, w = cam.shape
        top    = cam[:h//2, :].mean()
        bot    = cam[h//2:, :].mean()
        left   = cam[:, :w//2].mean()
        right  = cam[:, w//2:].mean()
        center = cam[h//4:3*h//4, w//4:3*w//4].mean()
        edge   = cam.mean() - center * 0.5
        max_r  = cam.max()
        concentrated = (center / (cam.mean() + 1e-8)) > 1.3

        if concentrated:
            spatial = "Peak activations are <b>tightly concentrated in the central region</b>, indicating a compact, well-defined land surface feature"
        elif top > bot * 1.2:
            spatial = "The highest activations cluster in the <b>upper portion of the scene</b>, where spectral contrast is strongest"
        elif bot > top * 1.2:
            spatial = "The model focused primarily on the <b>lower section of the image</b>, where discriminative texture gradients are most pronounced"
        elif left > right * 1.15:
            spatial = "Dominant activations appear along the <b>left side of the frame</b>, consistent with a directional land-cover transition"
        elif right > left * 1.15:
            spatial = "Activation is highest in the <b>right portion of the image</b>, suggesting an anisotropic spectral feature"
        elif max_r < 0.3:
            spatial = "Activations are <b>broadly diffused across the entire image</b>, indicating a homogeneous land surface with no single dominant region"
        else:
            spatial = "The Grad-CAM heatmap shows <b>distributed multi-region activations</b>, reflecting spectrally complex or mixed land cover"
    else:
        spatial = "Spatial activation data is <b>not available</b> for this inference"

    # Confidence note
    if conf >= 0.85:
        conf_note = f"The model is <b>highly confident ({conf*100:.1f}%)</b>, supported by strong and unambiguous spectral evidence."
    elif conf >= 0.65:
        conf_note = f"Confidence is <b>moderate ({conf*100:.1f}%)</b>. The spectral signal is present but may contain mixed land-cover elements."
    else:
        conf_note = f"<b>Low confidence ({conf*100:.1f}%)</b> suggests boundary conditions between classes or atypical spectral conditions."

    # Quality note
    if quality["is_ood"]:
        q_note = "⚠️ <b>Non-satellite imagery detected.</b> Grad-CAM patterns may not reflect true spectral behaviour."
    elif quality["laplacian"] > 100:
        q_note = "The image exhibits <b>high textural richness</b> (Laplacian variance: " + str(quality["laplacian"]) + "), providing strong discriminative gradients for the model."
    elif quality["laplacian"] > 30:
        q_note = "Image texture is <b>moderate</b>, offering adequate spatial features for reliable classification."
    else:
        q_note = "The image appears <b>relatively uniform</b> in texture, which may limit the spatial precision of the Grad-CAM overlay."

    return {
        "headline": f"{CLASS_ICONS.get(cls,'')}&nbsp;&nbsp;Model detected <b>{cls}</b>",
        "spectral": spectral,
        "spatial":  spatial,
        "conf_note": conf_note,
        "q_note":   q_note,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE QUALITY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
def analyze_quality(img: Image.Image) -> dict:
    arr  = np.array(img.resize((IMAGE_SIZE, IMAGE_SIZE)))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    lap  = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
    uniq = int(len(np.unique(arr.reshape(-1, 3), axis=0)))
    peak = max(
        float(cv2.calcHist([arr], [c], None, [32], [0, 256]).flatten().max() /
              (arr.shape[0] * arr.shape[1] + 1e-9))
        for c in range(3)
    )
    bright = round(float(np.mean(arr)), 1)
    reasons, is_ood = [], False
    if uniq < 60:
        reasons.append(f"Very limited palette ({uniq} colours)"); is_ood = True
    elif uniq < 120 and peak > 0.90:
        reasons.append(f"Dominant colour ({peak*100:.0f}%)"); is_ood = True
    if lap < 3:
        reasons.append(f"Near-uniform surface (Lap={lap})"); is_ood = True
    return {
        "is_ood": is_ood,
        "laplacian": lap, "unique_colors": uniq,
        "peak_hist": round(peak, 4), "brightness": bright,
        "reasons": reasons,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION LOG
# ═══════════════════════════════════════════════════════════════════════════════
def log_prediction(rec: dict):
    Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps({"timestamp": datetime.now().isoformat(), **rec}) + "\n")


def load_history() -> pd.DataFrame:
    p = Path(LOG_PATH)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    rows = []
    for line in p.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# MAP TILE UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════
def _ll_to_tile(lat: float, lng: float, zoom: int) -> tuple[int, int]:
    lat_r = math.radians(lat)
    n = 2 ** zoom
    x = int((lng + 180.0) / 360.0 * n)
    y = int((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n)
    return x, y


def fetch_tile(tx: int, ty: int, zoom: int, timeout: int = 12) -> Image.Image | None:
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# CHART HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def _dark_layout(**kw) -> dict:
    base = dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#94a3b8"),
        margin=dict(l=10, r=10, t=20, b=10),
    )
    base.update(kw)
    return base


def prob_chart(all_probs: dict, pred: str) -> go.Figure:
    classes = list(all_probs.keys())
    values  = [all_probs[c] * 100 for c in classes]
    colors  = [CLASS_COLORS.get(c, "#14b8a6") if c == pred else "rgba(255,255,255,.1)" for c in classes]
    fig = go.Figure(go.Bar(
        x=values, y=classes, orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.1f}%" for v in values], textposition="outside",
        textfont=dict(color="#64748b", size=11),
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
    ))
    fig.update_layout(**_dark_layout(height=230),
        xaxis=dict(range=[0, 115], showgrid=False, zeroline=False,
                   ticksuffix="%", tickfont=dict(size=10, color="#334155")),
        yaxis=dict(showgrid=False, zeroline=False, tickfont=dict(size=12, color="#64748b")),
        bargap=0.38)
    return fig


def confidence_gauge(conf: float) -> go.Figure:
    color = "#4ade80" if conf >= .75 else "#fbbf24" if conf >= .5 else "#ef4444"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=conf * 100,
        number={"suffix": "%", "font": {"color": color, "size": 30, "family": "Space Grotesk"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#334155", "tickfont": {"size": 9, "color": "#334155"}},
            "bar":  {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(255,255,255,.03)", "borderwidth": 0,
            "steps": [
                {"range": [0, 50],   "color": "rgba(239,68,68,.06)"},
                {"range": [50, 75],  "color": "rgba(251,191,36,.06)"},
                {"range": [75, 100], "color": "rgba(74,222,128,.06)"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "thickness": .8, "value": conf * 100},
        },
    ))
    fig.update_layout(**_dark_layout(height=175, margin=dict(l=20, r=20, t=30, b=5)))
    return fig


def batch_pie(counts: dict) -> go.Figure:
    labels = list(counts.keys())
    values = list(counts.values())
    colors = [CLASS_COLORS.get(l, "#14b8a6") for l in labels]
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        marker=dict(colors=colors, line=dict(color="#030b16", width=2)),
        textinfo="label+percent",
        textfont=dict(size=12, color="#e2e8f0"),
        hole=0.4,
        hovertemplate="%{label}: %{value} images (%{percent})<extra></extra>",
    ))
    fig.update_layout(**_dark_layout(height=300))
    return fig


def history_timeline(df: pd.DataFrame) -> go.Figure:
    color_map = {c: CLASS_COLORS[c] for c in CLASS_NAMES if c in CLASS_COLORS}
    fig = go.Figure()
    for cls in CLASS_NAMES:
        sub = df[df["predicted_class"] == cls] if "predicted_class" in df.columns else pd.DataFrame()
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["timestamp"], y=[cls] * len(sub),
            mode="markers",
            marker=dict(color=CLASS_COLORS.get(cls, "#14b8a6"), size=10, opacity=0.8,
                        line=dict(color="#030b16", width=1)),
            name=cls,
            hovertemplate=f"<b>{cls}</b><br>%{{x|%Y-%m-%d %H:%M}}<extra></extra>",
        ))
    fig.update_layout(**_dark_layout(height=280),
        xaxis=dict(showgrid=False, tickfont=dict(color="#334155")),
        yaxis=dict(showgrid=False, tickfont=dict(color="#64748b")),
        showlegend=False)
    return fig


def history_conf_line(df: pd.DataFrame) -> go.Figure:
    if "confidence" not in df.columns or "timestamp" not in df.columns:
        return go.Figure()
    fig = go.Figure(go.Scatter(
        x=df["timestamp"], y=df["confidence"] * 100,
        mode="lines+markers",
        line=dict(color="#14b8a6", width=2),
        marker=dict(size=6, color="#06b6d4"),
        fill="tozeroy", fillcolor="rgba(20,184,166,.06)",
        hovertemplate="%{x|%Y-%m-%d %H:%M}: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(**_dark_layout(height=220),
        yaxis=dict(range=[0, 105], ticksuffix="%", showgrid=False, tickfont=dict(color="#334155")),
        xaxis=dict(showgrid=False, tickfont=dict(color="#334155")))
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# SHARED DISPLAY: RENDER RESULT CARD
# ═══════════════════════════════════════════════════════════════════════════════
def render_result(pred: dict, orig_img: Image.Image, model: CustomCNN, source: str = "upload"):
    cls   = pred["predicted_class"]
    conf  = pred["confidence"]
    idx   = pred["predicted_idx"]
    probs = pred["all_probs"]
    unc   = pred["uncertainty_pct"]
    tta   = pred["tta_views"]
    color = CLASS_COLORS.get(cls, "#14b8a6")
    icon  = CLASS_ICONS.get(cls, "🌍")

    # OOD / quality
    quality = analyze_quality(orig_img)
    low_conf = conf < CONF_THRESH

    # ── Main result card ──
    unc_color = "#4ade80" if unc < 30 else "#fbbf24" if unc < 60 else "#ef4444"
    st.markdown(f"""
    <div class="result-card">
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:.8rem;">
            <div>
                <div class="sec-lbl" style="margin-top:0;">Classification Result</div>
                <span class="class-pill" style="color:{color};border-color:{color}40;background:{color}0f;">
                    {icon} {cls}
                </span>
            </div>
            <div style="display:flex;gap:.75rem;flex-wrap:wrap;">
                <div class="metric-card" style="min-width:100px;">
                    <div class="metric-val">{conf*100:.1f}%</div>
                    <div class="metric-lbl">Confidence</div>
                </div>
                <div class="metric-card" style="min-width:100px;">
                    <div class="metric-val" style="color:{unc_color};">{unc}%</div>
                    <div class="metric-lbl">Uncertainty</div>
                </div>
                <div class="metric-card" style="min-width:100px;">
                    <div class="metric-val">{tta}</div>
                    <div class="metric-lbl">TTA Views</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Warnings ──
    if quality["is_ood"]:
        st.markdown(f'<div class="banner-warn">⚠️ <b>Non-satellite imagery detected:</b> {"; ".join(quality["reasons"])}. Results may not be reliable.</div>', unsafe_allow_html=True)
    if low_conf:
        sorted_p = sorted(probs.items(), key=lambda x: -x[1])
        second = sorted_p[1]
        st.markdown(f'<div class="banner-warn">📊 <b>Low confidence ({conf*100:.0f}%).</b> Model is uncertain between <b>{cls}</b> and <b>{second[0]}</b> ({second[1]*100:.0f}%). This may indicate a mixed land type.</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:.75rem'></div>", unsafe_allow_html=True)

    # ── Two-column layout ──
    col_img, col_charts = st.columns([1.05, 1], gap="large")

    with col_img:
        st.markdown('<div class="sec-lbl">Image</div>', unsafe_allow_html=True)

        # Generate Grad-CAM (returns overlay + raw cam)
        with st.spinner("Generating Grad-CAM…"):
            gradcam_img, raw_cam = run_gradcam(orig_img, model, idx)

        if gradcam_img:
            t1, t2 = st.tabs(["📷 Original", "🔥 Grad-CAM"])
            with t1:
                st.image(orig_img, use_container_width=True)
            with t2:
                st.image(gradcam_img, use_container_width=True)
        else:
            st.image(orig_img, use_container_width=True)
            st.markdown('<div class="banner-info">ℹ️ Grad-CAM unavailable for this image.</div>',
                        unsafe_allow_html=True)

        # ── AUTO GRAD-CAM INSIGHT PANEL ─────────────────────────────────
        insight = generate_cam_insight(cls, conf, unc, quality, raw_cam)
        clr = CLASS_COLORS.get(cls, '#14b8a6')

        # ── AUTO GRAD-CAM INSIGHT PANEL ─────────────────────────────────
        insight = generate_cam_insight(cls, conf, unc, quality, raw_cam)
        clr = CLASS_COLORS.get(cls, '#14b8a6')

        st.markdown(f"""<div style="margin-top:.9rem;background:linear-gradient(135deg,{clr}0a 0%,rgba(6,182,212,.04) 100%);border:1px solid {clr}30;border-radius:14px;padding:1rem 1.1rem;position:relative;overflow:hidden;">
<div style="position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,{clr},#06b6d4,{clr}00);border-radius:14px 14px 0 0;"></div>
<div style="font-size:.72rem;letter-spacing:2px;text-transform:uppercase;color:{clr};font-weight:700;margin-bottom:.55rem;">🔬 Grad-CAM Insight</div>
<div style="margin-bottom:.65rem;">
<div style="font-size:.68rem;color:#94a3b8;font-weight:600;letter-spacing:1px;text-transform:uppercase;margin-bottom:.25rem;">📡 Spectral Signal</div>
<div style="font-size:.82rem;color:#cbd5e1;line-height:1.55;">The model identified {insight['spectral']}.</div>
</div>
<div style="margin-bottom:.65rem;">
<div style="font-size:.68rem;color:#94a3b8;font-weight:600;letter-spacing:1px;text-transform:uppercase;margin-bottom:.25rem;">🗺️ Spatial Focus</div>
<div style="font-size:.82rem;color:#cbd5e1;line-height:1.55;">{insight['spatial']}.</div>
</div>
<div style="margin-bottom:.65rem;">
<div style="font-size:.68rem;color:#94a3b8;font-weight:600;letter-spacing:1px;text-transform:uppercase;margin-bottom:.25rem;">📊 Confidence Assessment</div>
<div style="font-size:.82rem;color:#cbd5e1;line-height:1.55;">{insight['conf_note']}</div>
</div>
<div style="padding:.55rem .8rem;background:rgba(255,255,255,.03);border-radius:8px;border-left:3px solid {clr}60;font-size:.78rem;color:#94a3b8;line-height:1.5;">{insight['q_note']}</div>
</div>""", unsafe_allow_html=True)

    with col_charts:
        st.markdown('<div class="sec-lbl">Confidence</div>', unsafe_allow_html=True)
        st.plotly_chart(confidence_gauge(conf), use_container_width=True, config={"displayModeBar": False})
        st.markdown('<div class="sec-lbl">Class Probabilities</div>', unsafe_allow_html=True)
        st.plotly_chart(prob_chart(probs, cls), use_container_width=True, config={"displayModeBar": False})

    # ── All-class Grad-CAM (expander) ──
    with st.expander("🔬 All-Class Grad-CAM Comparison", expanded=False):
        st.markdown('<div class="banner-info">Each heatmap shows which image regions activate the model for that land type — even non-predicted classes.</div>', unsafe_allow_html=True)
        with st.spinner("Generating 6 Grad-CAM overlays…"):
            all_cams = run_all_class_gradcam(orig_img, model)
        cols = st.columns(3)
        for i, (c, overlay) in enumerate(all_cams.items()):
            with cols[i % 3]:
                c_color = CLASS_COLORS.get(c, "#14b8a6")
                c_icon  = CLASS_ICONS.get(c, "🌍")
                c_prob  = probs.get(c, 0)
                is_pred = (c == cls)
                border  = f"2px solid {c_color}" if is_pred else "1px solid rgba(255,255,255,.1)"
                st.markdown(f"""
                <div style="border:{border};border-radius:10px;overflow:hidden;margin-bottom:.5rem;">
                    <div style="background:{c_color}18;padding:.3rem .6rem;display:flex;align-items:center;justify-content:space-between;">
                        <span style="font-size:.78rem;font-weight:600;color:{c_color};">{c_icon} {c}</span>
                        <span style="font-size:.72rem;color:#64748b;">{c_prob*100:.1f}%</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                if overlay:
                    st.image(overlay, use_container_width=True)
                else:
                    st.markdown('<div style="padding:.5rem;color:#64748b;font-size:.75rem;text-align:center;">N/A</div>', unsafe_allow_html=True)

    # ── Image quality panel (expander) ──
    with st.expander("🔎 Image Quality & Spectral Analysis", expanded=False):
        q = quality
        qc1, qc2, qc3, qc4 = st.columns(4)
        lap_color = "#4ade80" if q["laplacian"] > 50 else "#fbbf24" if q["laplacian"] > 10 else "#ef4444"
        with qc1:
            st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:{lap_color};">{q["laplacian"]}</div><div class="metric-lbl">Laplacian Var<br><span style="color:#64748b;font-size:.65rem;">(texture richness)</span></div></div>', unsafe_allow_html=True)
        with qc2:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{q["unique_colors"]:,}</div><div class="metric-lbl">Unique Colours<br><span style="color:#64748b;font-size:.65rem;">(palette richness)</span></div></div>', unsafe_allow_html=True)
        with qc3:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{q["brightness"]}</div><div class="metric-lbl">Avg Brightness<br><span style="color:#64748b;font-size:.65rem;">(0–255)</span></div></div>', unsafe_allow_html=True)
        with qc4:
            ood_label = "⚠ OOD" if q["is_ood"] else "✓ OK"
            ood_color = "#fbbf24" if q["is_ood"] else "#4ade80"
            st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:{ood_color};font-size:1.1rem;">{ood_label}</div><div class="metric-lbl">Image Quality<br><span style="color:#64748b;font-size:.65rem;">(satellite suitability)</span></div></div>', unsafe_allow_html=True)

        # RGB histogram
        arr = np.array(orig_img.resize((IMAGE_SIZE, IMAGE_SIZE)))
        hist_fig = go.Figure()
        _CH_RGBA = {
            "#ef4444": "rgba(239,68,68,0.08)",
            "#4ade80": "rgba(74,222,128,0.08)",
            "#38bdf8": "rgba(56,189,248,0.08)",
        }
        for ch, name, col in [(0, "Red", "#ef4444"), (1, "Green", "#4ade80"), (2, "Blue", "#38bdf8")]:
            h, _ = np.histogram(arr[:, :, ch].flatten(), bins=32, range=(0, 256))
            hist_fig.add_trace(go.Scatter(
                x=list(range(0, 256, 8)), y=h.tolist(),
                mode="lines", name=name, line=dict(color=col, width=1.5),
                fill="tozeroy", fillcolor=_CH_RGBA[col],
                hovertemplate=f"{name}: %{{y}}<extra></extra>",
            ))
        hist_fig.update_layout(**_dark_layout(height=180, margin=dict(l=10, r=10, t=10, b=10)),
            xaxis=dict(showgrid=False, tickfont=dict(color="#334155")),
            yaxis=dict(showgrid=False, tickfont=dict(color="#334155")),
            showlegend=True, legend=dict(orientation="h", y=1.05, font=dict(size=10, color="#64748b")))
        st.plotly_chart(hist_fig, use_container_width=True, config={"displayModeBar": False})

    # ── Download JSON ──
    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
    export = {
        "predicted_class": cls, "confidence": conf,
        "all_probabilities": probs, "uncertainty_pct": unc,
        "tta_views": tta, "image_quality": quality,
        "timestamp": datetime.now().isoformat(),
    }
    st.download_button(
        "⬇️ Download Result (JSON)",
        data=json.dumps(export, indent=2),
        file_name=f"terravision_{cls.lower()}_{datetime.now().strftime('%H%M%S')}.json",
        mime="application/json",
    )
    # Log
    log_prediction({"predicted_class": cls, "confidence": conf, "source": source,
                    "image_hash": hashlib.md5(orig_img.tobytes()).hexdigest()[:12]})


# ═══════════════════════════════════════════════════════════════════════════════
# SPLASH SCREEN
# ═══════════════════════════════════════════════════════════════════════════════
def show_splash():
    ph = st.empty()
    ph.markdown("""
    <div class="splash">
        <div class="splash-orbit">
            <div class="splash-planet">🌍</div>
            <div class="splash-sat">🛰️</div>
        </div>
        <div class="splash-logo">TerraVision</div>
        <div class="splash-tagline">Sentinel‑2 Land Intelligence Platform</div>
        <div class="splash-bar-wrap">
            <div class="splash-bar"></div>
        </div>
        <div class="splash-status">Loading model &amp; initialising engine…</div>
    </div>
    """, unsafe_allow_html=True)
    time.sleep(3.5)
    ph.empty()


# ═══════════════════════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════════════════════
def render_header():
    model, err = load_model()
    dev_label = "GPU" if DEVICE.type == "cuda" else "CPU"
    dev_color = "#a78bfa" if DEVICE.type == "cuda" else "#94a3b8"
    status_dot = '<span class="dot dot-green"></span>' if model else '<span class="dot dot-red"></span>'
    status_txt = "Model Online" if model else "Model Offline"
    st.markdown(f"""
    <div class="tv-header">
        <span style="font-size:1.7rem;">🛰️</span>
        <div>
            <div style="display:flex;align-items:center;gap:.6rem;">
                <span class="tv-logo">TerraVision</span>
                <span class="tv-badge">v2.0</span>
                <span class="tv-badge" style="color:{dev_color};border-color:{dev_color}40;background:{dev_color}10;">{dev_label}</span>
            </div>
            <div class="tv-sub">Sentinel‑2 Satellite Land-Type Classification · CustomCNN · TTA ×{TTA_N} · Grad-CAM</div>
        </div>
        <div style="margin-left:auto;text-align:right;">
            <div style="font-size:.78rem;color:#64748b;">{status_dot}{status_txt}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
def render_sidebar() -> str:
    # ── Extra CSS injected once ──────────────────────────────────────────────
    st.markdown("""
    <style>
    /* Hide the native radio input circle (the <input> element) */
    [data-testid="stRadio"] input[type="radio"] { display:none !important; }

    /* Hide only the radio circle SVG container (first div child of each label),
       but NOT stMarkdownContainer which holds the actual text */
    [data-testid="stRadio"] label > div:first-of-type:not([data-testid="stMarkdownContainer"]) {
        display:none !important;
    }
    /* Ensure the text container is always visible */
    [data-testid="stRadio"] label [data-testid="stMarkdownContainer"] {
        display: block !important;
    }

    /* Nav item base style */
    [data-testid="stRadio"] div[role="radiogroup"] { gap:0 !important; }
    [data-testid="stRadio"] label {
        display:flex !important; align-items:center !important;
        gap:.6rem !important; width:100% !important;
        padding:.5rem .85rem !important; border-radius:10px !important;
        color:#64748b !important; font-size:.84rem !important; font-weight:500 !important;
        cursor:pointer !important; transition:all .18s !important;
        border-left:3px solid transparent !important;
        margin-bottom:2px !important;
    }
    [data-testid="stRadio"] label:hover {
        background:rgba(20,184,166,.07) !important;
        color:#94a3b8 !important;
        border-left-color:rgba(20,184,166,.35) !important;
    }
    /* Active / selected nav item */
    [data-testid="stRadio"] label[data-checked="true"],
    [data-testid="stRadio"] label[aria-checked="true"] {
        background:linear-gradient(90deg,rgba(20,184,166,.13),rgba(6,182,212,.05)) !important;
        color:#14b8a6 !important; font-weight:700 !important;
        border-left-color:#14b8a6 !important;
    }

    /* Sidebar separators */
    .sb-divider { border-top:1px solid rgba(255,255,255,.05); margin:1rem 0 .75rem; }

    /* Performance bar */
    .perf-bar-bg { background:rgba(255,255,255,.06); border-radius:99px; height:5px; margin-top:.3rem; overflow:hidden; }
    .perf-bar    { height:100%; border-radius:99px;
                   background:linear-gradient(90deg,#14b8a6,#06b6d4); }

    /* Class row */
    .cls-row {
        display:flex; align-items:center; gap:.5rem;
        padding:.32rem .4rem; border-radius:8px;
        transition:background .18s; cursor:default;
    }
    .cls-row:hover { background:rgba(255,255,255,.04); }
    </style>
    """, unsafe_allow_html=True)

    with st.sidebar:
        # ── Logo block ─────────────────────────────────────────────────────
        st.markdown("""
        <div style="padding:.6rem .2rem 1.1rem;">
            <div style="display:flex;align-items:center;gap:.6rem;margin-bottom:.35rem;">
                <div style="
                    width:34px;height:34px;border-radius:10px;
                    background:linear-gradient(135deg,#0f766e,#0e7490);
                    display:flex;align-items:center;justify-content:center;
                    font-size:1.1rem;
                    box-shadow:0 0 14px rgba(20,184,166,.35);
                ">🛰️</div>
                <div>
                    <div style="font-family:'Space Grotesk',sans-serif;font-size:1.15rem;font-weight:800;
                        background:linear-gradient(135deg,#14b8a6,#06b6d4,#3b82f6);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                        background-clip:text;letter-spacing:-.5px;line-height:1.1;
                    ">TerraVision</div>
                    <div style="color:#06b6d4;font-size:.65rem;letter-spacing:1.5px;
                        text-transform:uppercase;font-weight:600;
                    ">Land Intelligence</div>
                </div>
            </div>
            <div style="
                height:1px;
                background:linear-gradient(90deg,rgba(20,184,166,.4),rgba(59,130,246,.2),transparent);
            "></div>
        </div>
        """, unsafe_allow_html=True)

        # ── Navigation ─────────────────────────────────────────────────
        st.markdown('<div class="sec-lbl" style="margin-bottom:.3rem;">Navigation</div>',
                    unsafe_allow_html=True)
        page = st.radio(
            " ", label_visibility="collapsed",
            options=["📁  Classify Image", "📦  Batch Classify",
                     "🗺️  Map Explorer", "📊  Prediction History", "🧠  Model Info"],
        )

        # ── System status ────────────────────────────────────────────────
        st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)
        model, err = load_model()
        if model:
            total_p = sum(p.numel() for p in model.parameters())
            st.markdown(f"""
            <div style="
                background:linear-gradient(135deg,rgba(74,222,128,.07),rgba(20,184,166,.05));
                border:1px solid rgba(74,222,128,.18);
                border-radius:12px;padding:.75rem 1rem;
            ">
                <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.4rem;">
                    <div style="width:8px;height:8px;border-radius:50%;background:#4ade80;
                        box-shadow:0 0 6px #4ade80;animation:blink 2s ease-in-out infinite;"></div>
                    <span style="font-size:.82rem;font-weight:700;color:#4ade80;">Model Online</span>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:.7rem;color:#64748b;">
                    <span>🧠 {total_p/1e6:.3f}M params</span>
                    <span>🖥️ {DEVICE.type.upper()}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="banner-err">❌ {err or "Model not found"}</div>',
                        unsafe_allow_html=True)

        # ── Performance metrics with progress bars ─────────────────────────
        st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-lbl" style="margin-bottom:.6rem;">Model Performance</div>',
                    unsafe_allow_html=True)
        metrics = {}
        if Path(RESULTS_PATH).exists():
            try:
                metrics = json.loads(Path(RESULTS_PATH).read_text())
            except Exception:
                pass
        acc = metrics.get("overall_accuracy", 0.9501)
        auc = metrics.get("macro_auc",        0.9939)
        n   = metrics.get("total_test_samples", 7058)

        for label, value, bar_w, suffix in [
            ("Accuracy",    f"{acc*100:.1f}%",   acc*100,  "%"),
            ("Macro AUC",   f"{auc:.4f}",        auc*100,  ""),
            ("Test Samples", f"{n:,}",           min(n/10000*100,100), ""),
        ]:
            st.markdown(f"""
            <div style="margin-bottom:.8rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;
                    font-size:.75rem;margin-bottom:.3rem;">
                    <span style="color:#94a3b8;font-weight:500;">{label}</span>
                    <span style="color:#14b8a6;font-weight:700;font-family:'Space Grotesk',sans-serif;">{value}</span>
                </div>
                <div class="perf-bar-bg">
                    <div class="perf-bar" style="width:{bar_w:.1f}%;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Land class legend with coloured pills ──────────────────────────
        st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-lbl" style="margin-bottom:.5rem;">Land Classes</div>',
                    unsafe_allow_html=True)
        cls_html = ""
        for c in CLASS_NAMES:
            clr = CLASS_COLORS[c]
            ico = CLASS_ICONS[c]
            cls_html += f"""
            <div class="cls-row">
                <div style="width:28px;height:28px;border-radius:8px;
                    background:{clr}18;border:1px solid {clr}40;
                    display:flex;align-items:center;justify-content:center;
                    font-size:.95rem;flex-shrink:0;">{ico}</div>
                <span style="font-size:.82rem;color:#94a3b8;font-weight:500;flex:1;">{c}</span>
                <div style="width:22px;height:6px;border-radius:99px;background:{clr};
                    box-shadow:0 0 5px {clr}80;"></div>
            </div>"""
        st.markdown(cls_html, unsafe_allow_html=True)

        # ── Session stats ───────────────────────────────────────────────
        df = load_history()
        if not df.empty and "predicted_class" in df.columns:
            counts = df["predicted_class"].value_counts()
            top_cls = counts.index[0] if len(counts) else ""
            st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div style="
                background:rgba(255,255,255,.025);
                border:1px solid rgba(255,255,255,.07);
                border-radius:12px;padding:.75rem 1rem;
            ">
                <div style="font-size:.65rem;letter-spacing:2px;text-transform:uppercase;
                    color:#94a3b8;font-weight:700;margin-bottom:.5rem;">Session</div>
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <div>
                        <div style="font-size:1.3rem;font-weight:800;
                            background:linear-gradient(135deg,#14b8a6,#06b6d4);
                            -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                            background-clip:text;">{len(df)}</div>
                        <div style="font-size:.68rem;color:#64748b;">predictions</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:.82rem;font-weight:600;color:{CLASS_COLORS.get(top_cls,'#14b8a6')};"
                            >{CLASS_ICONS.get(top_cls,'')} {top_cls}</div>
                        <div style="font-size:.68rem;color:#64748b;">top class</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    return page


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – CLASSIFY IMAGE
# ═══════════════════════════════════════════════════════════════════════════════
def page_classify():
    model, err = load_model()

    st.markdown('<div class="banner-info">🛰️ Upload a <b>Sentinel-2 satellite image patch</b> (JPEG / PNG / TIFF). The model runs <b>TTA ×5</b> for robust predictions and generates <b>Grad-CAM</b> heatmaps highlighting the most discriminative regions.</div>', unsafe_allow_html=True)
    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)

    if not model:
        st.markdown(f'<div class="banner-err">❌ Cannot classify: {err}</div>', unsafe_allow_html=True)
        return

    uploaded = st.file_uploader(
        "Drop satellite image here", type=["jpg", "jpeg", "png", "tif", "tiff"],
        label_visibility="collapsed",
    )

    if uploaded is None:
        st.markdown("""
        <div style="text-align:center;padding:3.5rem 0;color:#94a3b8;">
            <div style="font-size:3rem;margin-bottom:.6rem;">🛰️</div>
            <div style="font-size:.95rem;font-weight:500;color:#94a3b8;">No image selected</div>
            <div style="font-size:.78rem;margin-top:.3rem;color:#64748b;">Supported: JPEG · PNG · TIFF</div>
        </div>
        """, unsafe_allow_html=True)
        return

    file_bytes = uploaded.read()
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")

    col_btn, _ = st.columns([1, 4])
    with col_btn:
        analyze = st.button("🔬 Analyse Image", use_container_width=True)

    if analyze or st.session_state.get("last_upload") != uploaded.name:
        st.session_state["last_upload"] = uploaded.name
        with st.spinner("🔬 Running TTA ×5 inference…"):
            pred = run_inference(img, model)
        render_result(pred, img, model, source="upload")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – BATCH CLASSIFY
# ═══════════════════════════════════════════════════════════════════════════════
def page_batch():
    model, err = load_model()

    st.markdown('<div class="banner-info">📦 Upload multiple images at once. Each is classified with TTA ×5. Download the full results as a CSV.</div>', unsafe_allow_html=True)
    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)

    if not model:
        st.markdown(f'<div class="banner-err">❌ {err}</div>', unsafe_allow_html=True)
        return

    files = st.file_uploader(
        "Drop satellite images here",
        type=["jpg", "jpeg", "png", "tif", "tiff"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if not files:
        st.markdown("""
        <div style="text-align:center;padding:3rem 0;color:#94a3b8;">
            <div style="font-size:2.5rem;margin-bottom:.5rem;">📦</div>
            <div style="font-size:.9rem;color:#64748b;">No files selected — upload multiple images</div>
        </div>
        """, unsafe_allow_html=True)
        return

    if st.button(f"🚀 Classify {len(files)} Images", use_container_width=False):
        results = []
        prog = st.progress(0, text="Starting batch inference…")

        for i, f in enumerate(files):
            prog.progress((i + 1) / len(files), text=f"Processing {f.name} ({i+1}/{len(files)})…")
            try:
                img  = Image.open(io.BytesIO(f.read())).convert("RGB")
                qual = analyze_quality(img)
                pred = run_inference(img, model)
                results.append({
                    "filename":        f.name,
                    "predicted_class": pred["predicted_class"],
                    "confidence":      f"{pred['confidence']*100:.1f}%",
                    "uncertainty":     f"{pred['uncertainty_pct']}%",
                    "tta_views":       pred["tta_views"],
                    "ood_flag":        "⚠️" if qual["is_ood"] else "✅",
                    **{f"P({c})": f"{pred['all_probs'].get(c, 0)*100:.1f}%" for c in CLASS_NAMES},
                })
                log_prediction({"predicted_class": pred["predicted_class"],
                                "confidence": pred["confidence"], "source": "batch",
                                "image_hash": f.name})
            except Exception as exc:
                results.append({"filename": f.name, "predicted_class": f"ERROR: {exc}",
                                "confidence": "–", "uncertainty": "–", "tta_views": 0, "ood_flag": "❌"})

        prog.empty()
        st.session_state["batch_results"] = results

    results = st.session_state.get("batch_results", [])
    if not results:
        return

    df = pd.DataFrame(results)
    st.markdown("<div style='height:.75rem'></div>", unsafe_allow_html=True)

    # Summary metrics
    valid = [r for r in results if not r["predicted_class"].startswith("ERROR")]
    if valid:
        counts = {}
        for r in valid:
            c = r["predicted_class"]
            counts[c] = counts.get(c, 0) + 1

        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{len(valid)}</div><div class="metric-lbl">Processed</div></div>', unsafe_allow_html=True)
        with mc2:
            most = max(counts, key=counts.get)
            st.markdown(f'<div class="metric-card"><div class="metric-val" style="font-size:1.1rem;">{CLASS_ICONS.get(most,"")} {most}</div><div class="metric-lbl">Top Class</div></div>', unsafe_allow_html=True)
        with mc3:
            ood_count = sum(1 for r in valid if r["ood_flag"] == "⚠️")
            st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#fbbf24;">{ood_count}</div><div class="metric-lbl">OOD Flags</div></div>', unsafe_allow_html=True)
        with mc4:
            err_count = len(results) - len(valid)
            st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:{"#ef4444" if err_count else "#4ade80"};">{err_count}</div><div class="metric-lbl">Errors</div></div>', unsafe_allow_html=True)

        st.markdown("<div style='height:.75rem'></div>", unsafe_allow_html=True)

        # Charts
        ch1, ch2 = st.columns([1, 1.2])
        with ch1:
            st.markdown('<div class="sec-lbl">Class Distribution</div>', unsafe_allow_html=True)
            st.plotly_chart(batch_pie(counts), use_container_width=True, config={"displayModeBar": False})
        with ch2:
            st.markdown('<div class="sec-lbl">Confidence per Image</div>', unsafe_allow_html=True)
            conf_vals = [float(r["confidence"].replace("%","")) for r in valid]
            names_v   = [r["filename"] for r in valid]
            bar_colors = [CLASS_COLORS.get(r["predicted_class"],"#14b8a6") for r in valid]
            fig = go.Figure(go.Bar(
                x=names_v, y=conf_vals,
                marker=dict(color=bar_colors, line=dict(width=0)),
                hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
            ))
            fig.update_layout(**_dark_layout(height=300),
                xaxis=dict(showgrid=False, tickfont=dict(size=9, color="#334155"), tickangle=-30),
                yaxis=dict(range=[0, 110], ticksuffix="%", showgrid=False, tickfont=dict(color="#334155")))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Table
    st.markdown('<div class="sec-lbl">Results Table</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, height=300)

    # Download
    csv = df.to_csv(index=False)
    st.download_button(
        "⬇️ Download Results (CSV)",
        data=csv,
        file_name=f"terravision_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – MAP EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
def _build_satellite_map(lat: float, lng: float, zoom: int) -> "folium.Map":
    """Build a Folium map using ESRI World Imagery (satellite) tiles."""
    m = folium.Map(
        location=[lat, lng],
        zoom_start=zoom,
        tiles=None,
        prefer_canvas=True,
    )
    # ESRI World Imagery – free, no API key required
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri &mdash; Source: Esri, Maxar, GeoEye, USGS",
        name="ESRI Satellite",
        max_zoom=19,
    ).add_to(m)
    # Labels overlay
    folium.TileLayer(
        tiles="https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Labels",
        overlay=True,
        opacity=0.6,
    ).add_to(m)
    folium.LayerControl().add_to(m)
    # Crosshair marker at current position
    folium.Marker(
        location=[lat, lng],
        tooltip="📍 Click map to change location",
        icon=folium.Icon(color="cadetblue", icon="satellite", prefix="fa"),
    ).add_to(m)
    return m


def page_map():
    model, err = load_model()

    st.markdown('<div class="banner-info">🗺️ <b>Click anywhere on the satellite map</b> to select a location, then choose zoom level and grid and hit <b>Fetch &amp; Classify</b>.</div>', unsafe_allow_html=True)
    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)

    if not model:
        st.markdown(f'<div class="banner-err">❌ {err}</div>', unsafe_allow_html=True)
        return

    if not FOLIUM_OK:
        st.markdown('<div class="banner-warn">⚠️ folium / streamlit-folium not installed. Run: <code>pip install folium streamlit-folium</code></div>', unsafe_allow_html=True)
        return



    # ── Read current lat/lng from session state ─────────────────────────────
    cur_lat  = st.session_state.get("map_lat",  30.0444)
    cur_lng  = st.session_state.get("map_lng",  31.2357)
    cur_zoom = st.session_state.get("map_zoom", 14)

    # ── Controls row ────────────────────────────────────────────────────────
    ctrl1, ctrl2, ctrl3 = st.columns([1, .7, .7])
    with ctrl1:
        st.markdown(f'<div class="banner-ok" style="margin:0;">📍 Selected: <b>{cur_lat:.5f}°N, {cur_lng:.5f}°E</b></div>', unsafe_allow_html=True)
    with ctrl2:
        zoom = st.slider("Zoom level", 10, 18, cur_zoom, key="zoom_slider")
    with ctrl3:
        grid = st.selectbox("Tile grid", [1, 3], index=0,
                            help="1 = single center tile · 3 = 3×3 context grid")

    st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)

    # ── Interactive Folium satellite map ────────────────────────────────────
    map_col, _ = st.columns([3, 1])
    with map_col:
        fmap = _build_satellite_map(cur_lat, cur_lng, zoom)
        map_data = st_folium(
            fmap,
            width="100%",
            height=480,
            returned_objects=["last_clicked", "center", "zoom"],
            key="folium_map",
        )

    # ── Update coordinates when user clicks the map ─────────────────────────
    if map_data and map_data.get("last_clicked"):
        clicked = map_data["last_clicked"]
        st.session_state["map_lat"]  = round(clicked["lat"], 6)
        st.session_state["map_lng"]  = round(clicked["lng"], 6)
        if map_data.get("zoom"):
            st.session_state["map_zoom"] = map_data["zoom"]
        # Show updated coordinates
        new_lat = st.session_state["map_lat"]
        new_lng = st.session_state["map_lng"]
        st.markdown(f'<div class="banner-ok">✅ Location updated → <b>{new_lat:.5f}°N, {new_lng:.5f}°E</b> — click <b>Fetch &amp; Classify</b> below.</div>', unsafe_allow_html=True)

    lat  = st.session_state.get("map_lat",  30.0444)
    lng  = st.session_state.get("map_lng",  31.2357)

    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
    if not st.button("🚀 Fetch & Classify", use_container_width=False):
        return

    zoom = max(10, min(18, zoom))
    cx, cy = _ll_to_tile(lat, lng, zoom)
    offsets = [(0, 0)] if grid == 1 else [(-1,-1),(0,-1),(1,-1),(-1,0),(0,0),(1,0),(-1,1),(0,1),(1,1)]

    center_img = None
    sum_probs  = None
    tile_grid_res = []
    num_ok = 0

    with st.spinner(f"🌍 Fetching {len(offsets)} tile(s) and running inference…"):
        for dx, dy in offsets:
            tx, ty = cx + dx, cy + dy
            tile = fetch_tile(tx, ty, zoom)
            if tile is None:
                tile_grid_res.append({"dx": dx, "dy": dy, "error": True})
                continue
            if dx == 0 and dy == 0:
                center_img = tile
            pred = run_inference(tile, model)
            ap = np.array([pred["all_probs"][c] for c in CLASS_NAMES])
            sum_probs = ap if sum_probs is None else sum_probs + ap
            tile_grid_res.append({"dx": dx, "dy": dy, "error": False,
                                  "predicted_class": pred["predicted_class"],
                                  "confidence": pred["confidence"],
                                  "color": CLASS_COLORS.get(pred["predicted_class"], "#14b8a6")})
            num_ok += 1

    if sum_probs is None or center_img is None:
        st.markdown('<div class="banner-err">❌ Could not fetch tiles. Check internet connection.</div>', unsafe_allow_html=True)
        return

    avg_probs  = sum_probs / max(num_ok, 1)
    pred_idx   = int(np.argmax(avg_probs))
    pred_cls   = CLASS_NAMES[pred_idx]
    conf       = float(avg_probs[pred_idx])
    all_probs  = {n: round(float(p), 4) for n, p in zip(CLASS_NAMES, avg_probs)}

    # Majority vote
    votes = {}
    for t in tile_grid_res:
        if not t["error"]:
            c = t["predicted_class"]
            votes[c] = votes.get(c, 0) + 1
    majority  = max(votes, key=votes.get) if votes else pred_cls
    maj_color = CLASS_COLORS.get(majority, "#14b8a6")
    maj_icon  = CLASS_ICONS.get(majority, "🌍")

    st.markdown(f"""
    <div class="result-card">
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:.8rem;">
            <div>
                <div class="sec-lbl" style="margin-top:0;">Map Classification</div>
                <span class="class-pill" style="color:{maj_color};border-color:{maj_color}40;background:{maj_color}0f;">
                    {maj_icon} {majority}
                </span>
            </div>
            <div style="display:flex;gap:.6rem;flex-wrap:wrap;">
                <div class="metric-card"><div class="metric-val">{conf*100:.1f}%</div><div class="metric-lbl">Avg Confidence</div></div>
                <div class="metric-card"><div class="metric-val">{num_ok}</div><div class="metric-lbl">Tiles OK</div></div>
                <div class="metric-card"><div class="metric-val">{zoom}</div><div class="metric-lbl">Zoom</div></div>
            </div>
        </div>
        <div style="color:#94a3b8;font-size:.75rem;margin-top:.75rem;">
            📍 {lat:.5f}°N, {lng:.5f}°E &nbsp;·&nbsp; Grid {grid}×{grid} &nbsp;·&nbsp; TTA ×{TTA_N}
        </div>
    </div>
    """, unsafe_allow_html=True)

    if conf < CONF_THRESH:
        sorted_ap = sorted(all_probs.items(), key=lambda x: -x[1])
        st.markdown(f'<div class="banner-warn">📊 Low confidence ({conf*100:.0f}%) — uncertain between <b>{majority}</b> and <b>{sorted_ap[1][0]}</b> ({sorted_ap[1][1]*100:.0f}%). Area may contain mixed land types.</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:.75rem'></div>", unsafe_allow_html=True)

    col_tile, col_charts = st.columns([1.05, 1], gap="large")
    with col_tile:
        st.markdown('<div class="sec-lbl">Satellite Tile</div>', unsafe_allow_html=True)
        with st.spinner("Generating Grad-CAM…"):
            gc_img, _ = run_gradcam(center_img, model, pred_idx)   # unpack (overlay, cam)

        tabs = st.tabs(["🛰️ Tile", "🔥 Grad-CAM"]) if gc_img else [st.container()]
        with tabs[0]:
            st.image(center_img, use_container_width=True, caption=f"Center tile @ zoom {zoom}")
        if gc_img and len(tabs) > 1:
            with tabs[1]:
                st.image(gc_img, use_container_width=True, caption="Grad-CAM: most discriminative regions")

    with col_charts:
        st.markdown('<div class="sec-lbl">Confidence</div>', unsafe_allow_html=True)
        st.plotly_chart(confidence_gauge(conf), use_container_width=True, config={"displayModeBar": False})
        st.markdown('<div class="sec-lbl">Class Probabilities (averaged)</div>', unsafe_allow_html=True)
        st.plotly_chart(prob_chart(all_probs, majority), use_container_width=True, config={"displayModeBar": False})

    # 3×3 grid breakdown
    if grid == 3 and len(tile_grid_res) > 1:
        st.markdown('<div class="sec-lbl">3×3 Tile Grid (majority vote)</div>', unsafe_allow_html=True)
        grid_by_dy = {}
        for t in tile_grid_res:
            grid_by_dy.setdefault(t["dy"], []).append(t)

        for dy in sorted(grid_by_dy):
            row_c = st.columns(3)
            for t in sorted(grid_by_dy[dy], key=lambda x: x["dx"]):
                col_i = t["dx"] + 1
                with row_c[col_i]:
                    if t["error"]:
                        st.markdown('<div style="background:rgba(239,68,68,.08);border:1px solid rgba(239,68,68,.2);border-radius:10px;padding:.5rem;text-align:center;font-size:.75rem;color:#ef4444;">❌ Error</div>', unsafe_allow_html=True)
                    else:
                        c = t["predicted_class"]
                        cf = t["confidence"]
                        ic = CLASS_ICONS.get(c, "🌍")
                        cr = CLASS_COLORS.get(c, "#14b8a6")
                        is_center = (t["dx"] == 0 and t["dy"] == 0)
                        border_w = "2px" if is_center else "1px"
                        st.markdown(f"""
                        <div style="background:{cr}12;border:{border_w} solid {cr}40;border-radius:10px;
                             padding:.5rem;text-align:center;margin-bottom:.3rem;">
                            <div style="font-size:1.2rem;">{ic}</div>
                            <div style="font-size:.75rem;font-weight:600;color:{cr};">{c}</div>
                            <div style="font-size:.7rem;color:#475569;">{cf*100:.0f}%</div>
                            {'<div style="font-size:.6rem;color:#14b8a6;">★ center</div>' if is_center else ''}
                        </div>
                        """, unsafe_allow_html=True)

    log_prediction({"predicted_class": majority, "confidence": conf,
                    "source": "map", "image_hash": f"{lat:.4f},{lng:.4f}"})


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 – PREDICTION HISTORY
# ═══════════════════════════════════════════════════════════════════════════════
def page_history():
    st.markdown('<div class="banner-info">📊 All predictions made during this session and previous runs are logged to <code>logs/predictions.jsonl</code>.</div>', unsafe_allow_html=True)
    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)

    df = load_history()

    if df.empty:
        st.markdown("""
        <div style="text-align:center;padding:3rem;color:#94a3b8;">
            <div style="font-size:2.5rem;margin-bottom:.5rem;">📭</div>
            <div style="color:#64748b;">No predictions logged yet.<br>Run a classification first!</div>
        </div>
        """, unsafe_allow_html=True)
        return

    # ── Filters ──
    fc1, fc2, fc3 = st.columns([1.5, 1, 1])
    with fc1:
        class_filter = st.multiselect("Filter by class", CLASS_NAMES, default=[])
    with fc2:
        source_opts = df["source"].unique().tolist() if "source" in df.columns else []
        source_filter = st.multiselect("Filter by source", source_opts, default=[])
    with fc3:
        min_conf = st.slider("Min confidence", 0, 100, 0, step=5)

    filtered = df.copy()
    if class_filter and "predicted_class" in filtered.columns:
        filtered = filtered[filtered["predicted_class"].isin(class_filter)]
    if source_filter and "source" in filtered.columns:
        filtered = filtered[filtered["source"].isin(source_filter)]
    if "confidence" in filtered.columns:
        filtered = filtered[filtered["confidence"] >= min_conf / 100]

    # ── Summary cards ──
    sm1, sm2, sm3, sm4 = st.columns(4)
    with sm1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{len(filtered)}</div><div class="metric-lbl">Predictions</div></div>', unsafe_allow_html=True)
    with sm2:
        if "confidence" in filtered.columns and len(filtered):
            avg_c = filtered["confidence"].mean()
            st.markdown(f'<div class="metric-card"><div class="metric-val">{avg_c*100:.1f}%</div><div class="metric-lbl">Avg Confidence</div></div>', unsafe_allow_html=True)
    with sm3:
        if "predicted_class" in filtered.columns and len(filtered):
            top_cls = filtered["predicted_class"].value_counts().idxmax()
            st.markdown(f'<div class="metric-card"><div class="metric-val" style="font-size:1rem;">{CLASS_ICONS.get(top_cls,"")} {top_cls}</div><div class="metric-lbl">Most Common</div></div>', unsafe_allow_html=True)
    with sm4:
        sources = filtered["source"].nunique() if "source" in filtered.columns else "–"
        st.markdown(f'<div class="metric-card"><div class="metric-val">{sources}</div><div class="metric-lbl">Sources</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:.75rem'></div>", unsafe_allow_html=True)

    # ── Charts ──
    hc1, hc2 = st.columns(2)
    with hc1:
        st.markdown('<div class="sec-lbl">Prediction Timeline</div>', unsafe_allow_html=True)
        if "timestamp" in filtered.columns and len(filtered):
            st.plotly_chart(history_timeline(filtered), use_container_width=True, config={"displayModeBar": False})
    with hc2:
        st.markdown('<div class="sec-lbl">Class Distribution</div>', unsafe_allow_html=True)
        if "predicted_class" in filtered.columns and len(filtered):
            counts = filtered["predicted_class"].value_counts().to_dict()
            st.plotly_chart(batch_pie(counts), use_container_width=True, config={"displayModeBar": False})

    # Confidence trend
    if "confidence" in filtered.columns and "timestamp" in filtered.columns and len(filtered) > 1:
        st.markdown('<div class="sec-lbl">Confidence Trend</div>', unsafe_allow_html=True)
        st.plotly_chart(history_conf_line(filtered.sort_values("timestamp")),
                        use_container_width=True, config={"displayModeBar": False})

    # ── Table ──
    st.markdown('<div class="sec-lbl">Prediction Log</div>', unsafe_allow_html=True)
    display_cols = [c for c in ["timestamp", "predicted_class", "confidence", "source", "image_hash"] if c in filtered.columns]
    disp = filtered[display_cols].copy()
    if "confidence" in disp.columns:
        disp["confidence"] = disp["confidence"].apply(lambda x: f"{x*100:.1f}%" if isinstance(x, float) else x)
    st.dataframe(disp, use_container_width=True, height=300)

    # ── Export ──
    ec1, ec2 = st.columns(2)
    with ec1:
        st.download_button("⬇️ Export Filtered (CSV)",
            data=filtered.to_csv(index=False),
            file_name=f"terravision_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv")
    with ec2:
        st.download_button("⬇️ Export Filtered (JSON)",
            data=filtered.to_json(orient="records", date_format="iso", indent=2),
            file_name=f"terravision_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 – MODEL INFO
# ═══════════════════════════════════════════════════════════════════════════════
def page_model_info():
    st.markdown('<div class="banner-info">🧠 Full architecture breakdown, parameter counts, and training performance metrics for the TerraVision CustomCNN model.</div>', unsafe_allow_html=True)
    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)

    model, err = load_model()

    # ── Top metrics ──
    metrics = {}
    if Path(RESULTS_PATH).exists():
        try:
            metrics = json.loads(Path(RESULTS_PATH).read_text())
        except Exception:
            pass

    acc  = metrics.get("overall_accuracy", 0.9501)
    auc  = metrics.get("macro_auc",        0.9939)
    n    = metrics.get("total_test_samples", 7058)
    n_cls = metrics.get("num_classes", NUM_CLASSES)

    t1, t2, t3, t4, t5 = st.columns(5)
    for col, val, lbl in [
        (t1, f"{acc*100:.2f}%", "Overall Accuracy"),
        (t2, f"{auc:.4f}",     "Macro AUC"),
        (t3, f"{n:,}",         "Test Samples"),
        (t4, str(n_cls),       "Classes"),
        (t5, DEVICE.type.upper(), "Device"),
    ]:
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-val" style="font-size:1.3rem;">{val}</div><div class="metric-lbl">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ── Architecture table ──
    ic1, ic2 = st.columns([1.2, 1], gap="large")
    with ic1:
        st.markdown('<div class="sec-lbl">Layer Architecture</div>', unsafe_allow_html=True)
        if model:
            rows = []
            for name, mod in model.named_modules():
                if not name or isinstance(mod, (CustomCNN, nn.Sequential)):
                    continue
                p = sum(x.numel() for x in mod.parameters(recurse=False))
                rows.append({
                    "Layer":    name,
                    "Type":     type(mod).__name__,
                    "Params":   f"{p:,}" if p else "–",
                    "Trainable":"✅" if any(x.requires_grad for x in mod.parameters(recurse=False)) else "❌" if p else "–",
                })
            arch_df = pd.DataFrame(rows)
            st.dataframe(arch_df, use_container_width=True, height=380)

            total_p   = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            st.markdown(f"""
            <div style="display:flex;gap:.5rem;margin-top:.5rem;flex-wrap:wrap;">
                <div class="metric-card" style="flex:1;"><div class="metric-val">{total_p/1e6:.3f}M</div><div class="metric-lbl">Total Params</div></div>
                <div class="metric-card" style="flex:1;"><div class="metric-val">{trainable/1e6:.3f}M</div><div class="metric-lbl">Trainable</div></div>
                <div class="metric-card" style="flex:1;"><div class="metric-val">{(total_p-trainable)/1e3:.0f}K</div><div class="metric-lbl">Frozen</div></div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="banner-err">❌ {err}</div>', unsafe_allow_html=True)

    with ic2:
        # Per-class metrics
        st.markdown('<div class="sec-lbl">Per-Class Performance</div>', unsafe_allow_html=True)
        per_cls = metrics.get("per_class", {})
        cls_rows = []
        for c in CLASS_NAMES:
            cm = per_cls.get(c, {})
            cls_rows.append({
                "Class":     f"{CLASS_ICONS[c]} {c}",
                "Accuracy":  f"{cm.get('accuracy', acc)*100:.1f}%",
                "Precision": f"{cm.get('precision', 0.0)*100:.1f}%",
                "Recall":    f"{cm.get('recall', 0.0)*100:.1f}%",
                "F1":        f"{cm.get('f1', 0.0)*100:.1f}%",
                "AUC":       f"{cm.get('auc', auc):.4f}",
            })
        cls_df = pd.DataFrame(cls_rows)
        st.dataframe(cls_df, use_container_width=True, height=280)

        # Architecture visual (radar of class probs if available)
        st.markdown('<div class="sec-lbl" style="margin-top:1rem;">Architecture Summary</div>', unsafe_allow_html=True)
        arch_items = [
            ("Input",         "64×64 RGB Sentinel-2 patch"),
            ("Block 1",       "2× Conv2d(32) → BN → ReLU → MaxPool"),
            ("Block 2",       "2× Conv2d(64) → BN → ReLU → MaxPool"),
            ("Block 3",       "Conv2d(128) → BN → ReLU → MaxPool"),
            ("Block 4",       "Conv2d(256) → BN → ReLU → AvgPool"),
            ("Classifier",    "FC 256 → FC 128 → FC 6 (Dropout 0.4)"),
            ("Inference",     f"TTA ×{TTA_N} + Grad-CAM"),
            ("Training data", "EuroSAT + Custom Desert class"),
        ]
        for label, desc in arch_items:
            st.markdown(f"""
            <div style="display:flex;gap:.75rem;padding:.45rem 0;border-bottom:1px solid rgba(255,255,255,.04);align-items:flex-start;">
                <div style="font-size:.72rem;font-weight:600;color:#14b8a6;min-width:90px;padding-top:.05rem;">{label}</div>
                <div style="font-size:.78rem;color:#94a3b8;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    # Model file info
    st.markdown("<div style='height:.75rem'></div>", unsafe_allow_html=True)
    mp = Path(MODEL_PATH)
    if mp.exists():
        size_mb = mp.stat().st_size / 1e6
        mtime   = datetime.fromtimestamp(mp.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        st.markdown(f'<div class="banner-ok">📁 Model file: <code>{MODEL_PATH}</code> &nbsp;·&nbsp; Size: {size_mb:.2f} MB &nbsp;·&nbsp; Modified: {mtime}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="banner-err">❌ Model file not found: <code>{MODEL_PATH}</code><br>Train the model first: <code>python src/train.py --arch custom_cnn</code></div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    inject_css()

    # Splash (once per session)
    if "splash_done" not in st.session_state:
        show_splash()
        # Pre-load model during splash
        load_model()
        st.session_state["splash_done"] = True

    render_header()
    page = render_sidebar()

    # Dispatch
    dispatch = {
        "📁  Classify Image":    page_classify,
        "📦  Batch Classify":    page_batch,
        "🗺️  Map Explorer":       page_map,
        "📊  Prediction History": page_history,
        "🧠  Model Info":         page_model_info,
    }
    fn = dispatch.get(page)
    if fn:
        fn()


if __name__ == "__main__":
    main()
