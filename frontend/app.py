import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.ui_helpers import (
    apply_cricket_theme,
    format_shot_name,
    get_bcci_logo_data_uri,
    init_session_state,
    load_evaluation_metrics,
    render_kpi_card,
    render_sidebar_status,
)

st.set_page_config(
    page_title="AI Cricket Shot Analyzer",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_cricket_theme()
init_session_state()
render_sidebar_status()

metrics = load_evaluation_metrics()
num_cls = metrics["num_classes"] if metrics else 5
logo_uri = get_bcci_logo_data_uri()

emblem_html = (
    f'<div class="bcci-center-emblem"><img src="{logo_uri}" alt="BCCI Emblem" /></div>'
    if logo_uri
    else ""
)

hero_html = (
    '<div class="bcci-hero-center">'
    f"{emblem_html}"
    '<div class="badge-row badge-row-center">'
    '<span class="badge-gold">B.Tech AIML Sports Analytics</span>'
    '<span class="badge-blue">MobileNetV2 + Stacked GRU</span>'
    '<span class="badge-blue">MediaPipe Pose 12-Joint</span>'
    f'<span class="badge-blue">{num_cls}-Class Active Model</span>'
    "</div>"
    "<h1>AI Cricket Shot Analyzer</h1>"
    "<p>Deep learning cricket batting shot recognition and computer-vision biomechanical pose analysis. "
    "Upload batting clips to classify strokes, inspect joint-angle dynamics, track history, and generate PDF reports.</p>"
    "</div>"
)
st.markdown(hero_html, unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Active Model", f"{num_cls} Shots", "MobileNetV2 + GRU")
with c2:
    acc_val = f"{metrics['test_accuracy'] * 100:.2f}%" if metrics else "Pending"
    top2_sub = f"Top-2 Acc: {metrics['top2_accuracy'] * 100:.2f}%" if metrics else "Evaluate in Phase 6"
    render_kpi_card("Test Accuracy", acc_val, top2_sub)
with c3:
    f1_val = f"{metrics['macro_f1'] * 100:.2f}%" if metrics else "Pending"
    prec_sub = f"Precision: {metrics['macro_precision'] * 100:.2f}%" if metrics else "Balanced F1"
    render_kpi_card("Macro F1-Score", f1_val, prec_sub)
with c4:
    render_kpi_card("Temporal Window", "16 Frames", "224x224 RGB • 1280-D")

st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

_, b1, b2, _ = st.columns([1.0, 1.2, 1.2, 1.0])
with b1:
    if st.button("Start: Upload Cricket Video →", type="primary", use_container_width=True):
        st.switch_page("pages/1_Video_Upload.py")
with b2:
    if st.button("Open Analytics Center →", use_container_width=True):
        st.switch_page("pages/4_Analytics_Dashboard.py")

st.divider()

left_col, right_col = st.columns(2)
with left_col:
    st.markdown(
        '<div class="glass-card">'
        "<h4>Project Objectives</h4>"
        "<p>Modular, 100% local AI sports analytics platform for cricket batting videos "
        "(<code>.mp4</code>, <code>.avi</code>, <code>.mov</code>):</p>"
        "<ul>"
        "<li>Extract 16 evenly spaced frames per clip and encode visual features via pretrained MobileNetV2.</li>"
        "<li>Classify temporal stroke movement through a stacked GRU network with Softmax probabilities.</li>"
        "<li>Detect 12 body landmarks using MediaPipe Pose to calculate elbow/knee angles, shoulder/hip tilt, balance, and follow-through indicators.</li>"
        "<li>Deliver interactive analytics, SQLite history tracking, and downloadable PDF performance reports.</li>"
        "</ul></div>",
        unsafe_allow_html=True,
    )

with right_col:
    classes_html = ""
    if metrics and "classes" in metrics:
        pills = "".join(
            f'<span class="badge-blue" style="margin:0.15rem;">{format_shot_name(c)}</span>'
            for c in metrics["classes"]
        )
        classes_html = f'<div style="margin-top:0.65rem;display:flex;flex-wrap:wrap;gap:0.2rem;">{pills}</div>'

    st.markdown(
        '<div class="glass-card">'
        "<h4>Platform Modules</h4>"
        "<ul>"
        "<li><strong>1. Video Upload:</strong> Automated format, frame count, duration, and resolution validation with filmstrip preview.</li>"
        "<li><strong>2. Shot Recognition:</strong> Confidence gauge, Softmax probability ranking, uncertainty alerts, and 16-frame strip.</li>"
        "<li><strong>3. Performance Analysis:</strong> Skeleton keyframe overlay, annotated video download, and interactive joint-angle plots.</li>"
        "<li><strong>4. Analytics & Reports:</strong> Recognition history, independent test confusion matrix, and PDF export.</li>"
        "</ul>"
        f'<div style="color:#FFD447;font-size:0.78rem;font-weight:700;margin-top:0.65rem;text-transform:uppercase;letter-spacing:0.05em;">Supported Shot Classes ({num_cls})</div>'
        f"{classes_html}</div>",
        unsafe_allow_html=True,
    )

st.subheader("System Processing Pipeline")
pipeline = [
    ("STEP 1", "Video Input", "OpenCV validates MP4, AVI, or MOV clips"),
    ("STEP 2", "Sampling", "16 evenly spaced frames at 224×224 RGB"),
    ("STEP 3", "MobileNetV2", "Extracts (16, 1280) spatial feature vectors"),
    ("STEP 4", "Stacked GRU", "Learns temporal stroke motion + Softmax"),
    ("STEP 5", "MediaPipe Pose", "Tracks 12 joints, angles, tilt & balance"),
    ("STEP 6", "Report Export", "Dashboard analytics & downloadable PDF"),
]
pcols = st.columns(len(pipeline))
for col, (num, title, desc) in zip(pcols, pipeline):
    with col:
        st.markdown(
            '<div class="pipe-step">'
            f'<div class="pipe-num">{num}</div>'
            f'<div class="pipe-title">{title}</div>'
            f'<div class="pipe-desc">{desc}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
