import base64
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.extract_frames import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    SEQUENCE_LENGTH,
    extract_uniform_frames,
)

LOW_CONFIDENCE_THRESHOLD = 0.70


@st.cache_data(show_spinner=False)
def _load_background_base64() -> Tuple[Optional[str], Optional[str]]:
    assets_dir = PROJECT_ROOT / "frontend" / "assets"
    candidates = [
        ("bcci_bg.png", "image/png"),
        ("bcci_bg.jpg", "image/jpeg"),
        ("bcci_bg.jpeg", "image/jpeg"),
        ("bcci_bg.webp", "image/webp"),
    ]
    for fname, mime in candidates:
        fpath = assets_dir / fname
        if fpath.exists():
            encoded = base64.b64encode(fpath.read_bytes()).decode("utf-8")
            return encoded, mime
    return None, None


def get_bcci_logo_data_uri() -> Optional[str]:
    b64_img, mime = _load_background_base64()
    if b64_img and mime:
        return f"data:{mime};base64,{b64_img}"
    return None


def apply_cricket_theme() -> None:
    data_uri = get_bcci_logo_data_uri()
    if data_uri:
        bg_rule = (
            f"background-image: radial-gradient(circle at center, "
            f"rgba(4, 18, 48, 0.14) 0%, rgba(6, 25, 68, 0.48) 55%, rgba(4, 14, 38, 0.80) 100%), "
            f"url('{data_uri}');"
            "background-size: cover;"
            "background-position: center center;"
            "background-attachment: fixed;"
            "background-repeat: no-repeat;"
        )
    else:
        bg_rule = (
            "background: radial-gradient(circle at 50% 45%, #0E3A91 0%, #071D4E 55%, #04112E 100%);"
            "background-attachment: fixed;"
        )

    css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Rajdhani:wght@600;700&display=swap');

html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
h1, h2, h3, .bcci-title {{
    font-family: 'Rajdhani', sans-serif !important;
    letter-spacing: 0.02em;
    text-transform: uppercase;
}}
[data-testid="stAppViewContainer"] {{ {bg_rule} }}
[data-testid="stHeader"] {{
    background: rgba(5, 19, 52, 0.55);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid rgba(245, 183, 0, 0.28);
}}
[data-testid="stDeployButton"], footer {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1320px; }}
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, rgba(5, 18, 50, 0.94) 0%, rgba(7, 25, 68, 0.94) 100%);
    border-right: 1px solid rgba(245, 183, 0, 0.30);
}}

.bcci-hero-center {{
    background: linear-gradient(180deg, rgba(6, 22, 62, 0.68) 0%, rgba(10, 38, 102, 0.56) 100%);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(245, 183, 0, 0.42);
    border-top: 4px solid #F5B700;
    border-radius: 16px;
    padding: 1.8rem 2rem;
    margin-bottom: 1.35rem;
    text-align: center;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.38);
}}
.bcci-center-emblem {{
    width: 156px;
    height: 156px;
    margin: 0 auto 1rem auto;
    border-radius: 50%;
    overflow: hidden;
    border: 3px solid #F5B700;
    box-shadow: 0 0 30px rgba(245, 183, 0, 0.48), 0 8px 20px rgba(0, 0, 0, 0.45);
    background: #06256C;
}}
.bcci-center-emblem img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center center;
    transform: scale(1.48);
}}
.bcci-hero-center h1 {{
    color: #FFFFFF !important;
    font-size: 2.45rem;
    margin: 0.2rem 0 0.35rem 0;
    line-height: 1.1;
}}
.bcci-hero-center p {{
    color: #DBEAFE;
    font-size: 0.98rem;
    margin: 0 auto;
    max-width: 780px;
}}

.bcci-hero {{
    background: linear-gradient(135deg, rgba(7, 26, 74, 0.72) 0%, rgba(12, 48, 128, 0.64) 60%, rgba(7, 22, 58, 0.76) 100%);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(245, 183, 0, 0.38);
    border-top: 4px solid #F5B700;
    border-radius: 14px;
    padding: 1.3rem 1.7rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.34);
}}
.bcci-hero h1 {{ color: #FFFFFF !important; font-size: 2rem; margin: 0.2rem 0 0.25rem 0; line-height: 1.1; }}
.bcci-hero p {{ color: #DBEAFE; font-size: 0.94rem; margin: 0; }}

.badge-row {{ display: flex; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 0.65rem; }}
.badge-row-center {{ justify-content: center; }}
.badge-gold {{
    background: linear-gradient(135deg, #F5B700, #FFD447);
    color: #06163A;
    font-size: 0.74rem;
    font-weight: 800;
    padding: 0.22rem 0.72rem;
    border-radius: 4px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}}
.badge-blue {{
    background: rgba(56, 189, 248, 0.16);
    border: 1px solid rgba(125, 211, 252, 0.45);
    color: #BAE6FD;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.22rem 0.7rem;
    border-radius: 4px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}}

.kpi-card {{
    background: rgba(6, 22, 60, 0.64);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(147, 197, 253, 0.26);
    border-bottom: 3px solid #F5B700;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    height: 100%;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
    transition: transform 0.18s ease, border-color 0.18s ease;
}}
.kpi-card:hover {{ transform: translateY(-2px); border-color: #F5B700; }}
.kpi-label {{ color: #93C5FD; font-size: 0.74rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.3rem; }}
.kpi-value {{ color: #FFFFFF; font-family: 'Rajdhani', sans-serif; font-size: 1.8rem; font-weight: 700; line-height: 1.15; word-break: break-word; }}
.kpi-sub {{ color: #FFD447; font-size: 0.8rem; margin-top: 0.25rem; font-weight: 500; }}
.kpi-sub-warn {{ color: #FB923C; }}

.glass-card {{
    background: rgba(6, 22, 58, 0.64);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(147, 197, 253, 0.24);
    border-left: 4px solid #F5B700;
    border-radius: 12px;
    padding: 1.25rem 1.45rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.25);
}}
.glass-card h4 {{ font-family: 'Rajdhani', sans-serif; color: #FFD447; text-transform: uppercase; letter-spacing: 0.04em; margin-top: 0; margin-bottom: 0.55rem; font-size: 1.2rem; }}
.glass-card p, .glass-card li {{ color: #E2E8F0; font-size: 0.92rem; line-height: 1.55; }}

.scoreboard-card {{
    background: linear-gradient(135deg, rgba(8, 30, 84, 0.82) 0%, rgba(15, 58, 148, 0.76) 65%, rgba(7, 24, 66, 0.82) 100%);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(245, 183, 0, 0.55);
    border-left: 6px solid #F5B700;
    border-radius: 14px;
    padding: 1.45rem 1.8rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.34);
}}
.scoreboard-tag {{ color: #FFD447; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; }}
.scoreboard-shot {{ font-family: 'Rajdhani', sans-serif; font-size: 2.6rem; font-weight: 700; color: #FFFFFF; text-transform: uppercase; margin: 0.15rem 0 0.35rem 0; line-height: 1.05; }}
.scoreboard-meta {{ color: #DBEAFE; font-size: 0.92rem; }}

.pipe-step {{
    background: rgba(6, 22, 60, 0.66);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(147, 197, 253, 0.24);
    border-top: 3px solid #F5B700;
    border-radius: 10px;
    padding: 0.9rem 0.75rem;
    text-align: center;
    min-height: 112px;
}}
.pipe-num {{ display: inline-block; background: rgba(245, 183, 0, 0.18); color: #FFD447; font-weight: 700; font-size: 0.72rem; padding: 0.14rem 0.52rem; border-radius: 4px; margin-bottom: 0.42rem; }}
.pipe-title {{ font-family: 'Rajdhani', sans-serif; color: #FFFFFF; font-weight: 700; font-size: 1.02rem; text-transform: uppercase; margin-bottom: 0.2rem; }}
.pipe-desc {{ color: #BFDBFE; font-size: 0.78rem; line-height: 1.35; }}

.check-row {{ padding: 0.65rem 0.95rem; border-radius: 8px; margin-bottom: 0.48rem; font-size: 0.9rem; backdrop-filter: blur(8px); border-left: 4px solid transparent; }}
.check-pass {{ background: rgba(7, 36, 62, 0.74); border-left-color: #22C55E; color: #DCFCE7; }}
.check-warn {{ background: rgba(45, 32, 12, 0.78); border-left-color: #F5B700; color: #FEF3C7; }}
.check-fail {{ background: rgba(58, 16, 28, 0.80); border-left-color: #EF4444; color: #FEE2E2; }}
.obs-item {{ background: rgba(6, 22, 60, 0.68); backdrop-filter: blur(8px); border-left: 3px solid #38BDF8; border-radius: 0 8px 8px 0; padding: 0.68rem 1rem; margin-bottom: 0.52rem; color: #E2E8F0; font-size: 0.9rem; line-height: 1.5; }}
.obs-scope {{ background: rgba(42, 30, 10, 0.76); border-left: 3px solid #F5B700; color: #FDE68A; }}

.step-item {{ display: flex; align-items: center; gap: 0.55rem; padding: 0.44rem 0.65rem; border-radius: 6px; margin-bottom: 0.34rem; font-size: 0.84rem; }}
.step-done {{ background: rgba(245, 183, 0, 0.16); color: #FFD447; border: 1px solid rgba(245, 183, 0, 0.40); font-weight: 600; }}
.step-todo {{ background: rgba(147, 197, 253, 0.07); color: #93C5FD; border: 1px solid rgba(147, 197, 253, 0.16); }}

.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, #F5B700 0%, #FFD447 100%);
    color: #06163A;
    font-family: 'Rajdhani', sans-serif;
    font-size: 1.02rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    border: none;
    border-radius: 8px;
    padding: 0.52rem 1.25rem;
    box-shadow: 0 6px 18px rgba(245, 183, 0, 0.30);
}}
.stButton > button[kind="primary"]:hover {{ filter: brightness(1.06); }}
[data-testid="stFileUploaderDropzone"] {{
    background: rgba(6, 22, 60, 0.68);
    backdrop-filter: blur(8px);
    border: 1.5px dashed rgba(245, 183, 0, 0.55);
    border-radius: 12px;
}}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


def init_session_state() -> None:
    defaults = {
        "current_video_path": None,
        "current_video_name": None,
        "current_video_meta": None,
        "current_video_id": None,
        "current_prediction": None,
        "current_prediction_id": None,
        "current_frames_rgb": None,
        "current_pose_result": None,
        "current_pose_id": None,
        "session_history": [],
        "current_report_path": None,
        "last_bg_file_sig": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def format_shot_name(label: str) -> str:
    return label.replace("_", " ").strip().title()


def render_page_header(title: str, subtitle: str, badge_text: str = "Match Analytics Center") -> None:
    html = (
        '<div class="bcci-hero">'
        f'<div class="badge-row"><span class="badge-gold">{badge_text}</span>'
        '<span class="badge-blue">AI Cricket Shot Analyzer</span></div>'
        f"<h1>{title}</h1><p>{subtitle}</p></div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtext: str = "", warn: bool = False) -> None:
    sub_cls = "kpi-sub kpi-sub-warn" if warn else "kpi-sub"
    sub_html = f'<div class="{sub_cls}">{subtext}</div>' if subtext else ""
    html = (
        '<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{sub_html}</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def style_plotly_chart(fig: go.Figure, height: int = 370) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(6, 22, 60, 0.72)",
        plot_bgcolor="rgba(5, 18, 48, 0.65)",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        title_font=dict(family="Rajdhani, sans-serif", size=18, color="#FFD447"),
        height=height,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(gridcolor="rgba(147, 197, 253, 0.14)", zerolinecolor="rgba(147, 197, 253, 0.25)"),
        yaxis=dict(gridcolor="rgba(147, 197, 253, 0.14)", zerolinecolor="rgba(147, 197, 253, 0.25)"),
    )
    return fig


def build_confidence_gauge(confidence_pct: float, uncertain: bool) -> go.Figure:
    bar_color = "#FB923C" if uncertain else "#F5B700"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence_pct,
            number={"suffix": "%", "font": {"size": 34, "color": "#FFFFFF", "family": "Rajdhani"}},
            title={"text": "MODEL CONFIDENCE", "font": {"size": 14, "color": "#93C5FD", "family": "Rajdhani"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#93C5FD"},
                "bar": {"color": bar_color},
                "bgcolor": "rgba(5, 18, 48, 0.85)",
                "borderwidth": 1,
                "bordercolor": "rgba(245, 183, 0, 0.4)",
                "steps": [
                    {"range": [0, 70], "color": "rgba(251, 146, 60, 0.16)"},
                    {"range": [70, 100], "color": "rgba(245, 183, 0, 0.20)"},
                ],
                "threshold": {
                    "line": {"color": "#38BDF8", "width": 3},
                    "thickness": 0.75,
                    "value": LOW_CONFIDENCE_THRESHOLD * 100,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(6, 22, 60, 0.72)",
        height=250,
        margin=dict(l=20, r=20, t=42, b=10),
    )
    return fig


@st.cache_resource(show_spinner="Loading MobileNetV2 & GRU deep learning models...")
def load_inference_models() -> Tuple[tf.keras.Model, tf.keras.Model, List[str], Dict]:
    models_dir = PROJECT_ROOT / "models"
    extractor_path = models_dir / "feature_extractor.keras"
    classifier_path = models_dir / "cricket_shot_model.keras"
    labels_path = models_dir / "class_labels.json"
    config_path = models_dir / "model_config.json"

    if not extractor_path.exists():
        raise FileNotFoundError(f"Missing feature extractor: {extractor_path}")
    if not classifier_path.exists():
        raise FileNotFoundError(f"Missing trained GRU model: {classifier_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing class labels: {labels_path}")

    extractor = tf.keras.models.load_model(str(extractor_path))
    classifier = tf.keras.models.load_model(str(classifier_path))
    label_info = json.loads(labels_path.read_text(encoding="utf-8"))
    class_names = label_info["classes"]
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    return extractor, classifier, class_names, config


def predict_cricket_shot(video_path: str) -> Tuple[Dict, np.ndarray]:
    extractor, classifier, class_names, _ = load_inference_models()

    processed_frames, rgb_frames = extract_uniform_frames(
        video_path=video_path,
        num_frames=SEQUENCE_LENGTH,
        img_size=(IMAGE_WIDTH, IMAGE_HEIGHT),
        apply_mobilenet_preprocess=True,
    )
    feature_seq = extractor.predict(processed_frames, batch_size=SEQUENCE_LENGTH, verbose=0)
    probs = classifier.predict(np.expand_dims(feature_seq, axis=0), verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    pred_label = class_names[pred_idx]
    confidence = float(probs[pred_idx])
    prob_map = {class_names[i]: round(float(probs[i]), 4) for i in range(len(class_names))}

    prediction = {
        "predicted_shot": pred_label,
        "display_shot": format_shot_name(pred_label),
        "confidence": round(confidence, 4),
        "is_uncertain": confidence < LOW_CONFIDENCE_THRESHOLD,
        "probabilities": prob_map,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return prediction, rgb_frames


def sample_preview_frames(video_path: str, num_frames: int = 4) -> List[Tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []

    indices = np.linspace(0, total - 1, num=min(num_frames, total), dtype=int)
    previews = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret and frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            previews.append((int(idx) + 1, rgb))
    cap.release()
    return previews


def load_evaluation_metrics() -> Optional[Dict]:
    metrics_path = PROJECT_ROOT / "results" / "evaluation_metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    return None


def render_sidebar_status() -> None:
    st.sidebar.markdown(
        '<div style="padding:0.4rem 0 0.85rem 0;border-bottom:1px solid rgba(245,183,0,0.3);margin-bottom:0.85rem;">'
        '<div style="color:#FFD447;font-family:\'Rajdhani\',sans-serif;font-size:1.3rem;font-weight:700;letter-spacing:0.04em;">🏏 CRICKET AI CENTER</div>'
        '<div style="color:#93C5FD;font-size:0.78rem;">MobileNetV2 + GRU • MediaPipe Pose</div></div>',
        unsafe_allow_html=True,
    )

    has_video = bool(
        st.session_state.get("current_video_path")
        and Path(st.session_state["current_video_path"]).exists()
    )
    has_pred = st.session_state.get("current_prediction") is not None
    has_pose = st.session_state.get("current_pose_result") is not None
    has_report = bool(st.session_state.get("current_report_path"))

    st.sidebar.markdown("**ANALYSIS WORKFLOW**")
    steps = [
        ("1. Video Uploaded", has_video),
        ("2. Shot Recognized", has_pred),
        ("3. Pose Analyzed", has_pose),
        ("4. Report Ready", has_report or (has_video and has_pred)),
    ]
    for label, done in steps:
        cls = "step-item step-done" if done else "step-item step-todo"
        icon = "★" if done else "○"
        st.sidebar.markdown(f'<div class="{cls}"><span>{icon}</span><span>{label}</span></div>', unsafe_allow_html=True)

    st.sidebar.markdown("---")
    if has_video:
        vname = st.session_state["current_video_name"]
        short_name = vname if len(vname) <= 28 else vname[:25] + "..."
        st.sidebar.caption(f"**Active Clip:** {short_name}")

    if has_pred:
        pred = st.session_state["current_prediction"]
        st.sidebar.markdown(
            '<div class="kpi-card" style="padding:0.75rem 0.9rem;margin-top:0.45rem;">'
            '<div class="kpi-label">Recognized Shot</div>'
            f'<div class="kpi-value" style="font-size:1.35rem;">{pred["display_shot"]}</div>'
            f'<div class="kpi-sub">{pred["confidence"] * 100:.1f}% confidence</div></div>',
            unsafe_allow_html=True,
        )

    if has_pose:
        rate = st.session_state["current_pose_result"]["pose_detection"]["detection_rate_pct"]
        st.sidebar.caption(f"Pose Coverage: **{rate:.1f}%**")

    has_logo = bool(get_bcci_logo_data_uri())
    with st.sidebar.expander("BCCI Background & Logo", expanded=not has_logo):
        bg_upload = st.file_uploader(
            "Upload BCCI image (saved automatically)",
            type=["png", "jpg", "jpeg", "webp"],
            key="bcci_bg_uploader",
        )
        if bg_upload is not None:
            sig = f"{bg_upload.name}_{bg_upload.size}"
            if st.session_state.get("last_bg_file_sig") != sig:
                assets_dir = PROJECT_ROOT / "frontend" / "assets"
                assets_dir.mkdir(parents=True, exist_ok=True)
                for old_ext in ("png", "jpg", "jpeg", "webp"):
                    old_file = assets_dir / f"bcci_bg.{old_ext}"
                    if old_file.exists():
                        old_file.unlink()
                ext = Path(bg_upload.name).suffix.lower() or ".png"
                (assets_dir / f"bcci_bg{ext}").write_bytes(bg_upload.getbuffer())
                st.session_state["last_bg_file_sig"] = sig
                _load_background_base64.clear()
                st.rerun()
