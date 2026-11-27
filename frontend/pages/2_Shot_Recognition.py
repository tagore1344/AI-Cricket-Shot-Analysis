"""
2_Shot_Recognition.py
PAGE 3: SHOT RECOGNITION - MobileNetV2 + GRU prediction, confidence gauge,
Softmax probability chart, uncertainty alert, and 16-frame preview grid.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.ui_helpers import (
    LOW_CONFIDENCE_THRESHOLD,
    apply_cricket_theme,
    build_confidence_gauge,
    format_shot_name,
    init_session_state,
    predict_cricket_shot,
    render_page_header,
    render_sidebar_status,
    style_plotly_chart,
)

st.set_page_config(page_title="Shot Recognition | AI Cricket Shot Analyzer", page_icon="🎯", layout="wide")
apply_cricket_theme()
init_session_state()
render_sidebar_status()

render_page_header(
    "Cricket Shot Recognition",
    "Extract 16 evenly spaced frames, encode spatial features via MobileNetV2, and classify temporal stroke motion with GRU.",
    badge_text="Step 2 of 4 • Deep Learning Inference",
)

video_path = st.session_state.get("current_video_path")
video_name = st.session_state.get("current_video_name")

if not video_path or not Path(video_path).exists():
    st.warning("No uploaded video found in the active session. Upload a video on **1 Video Upload** first.")
    if st.button("Go to Video Upload →", type="primary"):
        st.switch_page("pages/1_Video_Upload.py")
    st.stop()

top_l, top_r = st.columns([2.0, 1.2])
with top_l:
    st.markdown(f'<div class="check-row check-pass">Active Video: <strong>{video_name}</strong></div>', unsafe_allow_html=True)
with top_r:
    run_btn = st.button("Run Shot Recognition →", type="primary", use_container_width=True)

if run_btn:
    with st.spinner("Extracting 16 frames and running MobileNetV2 + GRU inference..."):
        try:
            prediction, rgb_frames = predict_cricket_shot(video_path)
            st.session_state["current_prediction"] = prediction
            st.session_state["current_frames_rgb"] = rgb_frames

            history_entry = {
                "timestamp": prediction["timestamp"],
                "video_name": video_name,
                "predicted_shot": prediction["display_shot"],
                "raw_shot": prediction["predicted_shot"],
                "confidence": prediction["confidence"],
                "uncertain": prediction["is_uncertain"],
            }
            st.session_state["session_history"].insert(0, history_entry)
        except Exception as exc:
            st.error(f"Shot recognition failed: {exc}")
            st.stop()

prediction = st.session_state.get("current_prediction")
rgb_frames = st.session_state.get("current_frames_rgb")

if prediction is not None:
    conf_pct = prediction["confidence"] * 100.0

    if prediction["is_uncertain"]:
        st.markdown(
            f"""
            <div class="check-row check-warn">
                <strong>Low Confidence Alert ({conf_pct:.1f}%):</strong> Confidence is below the
                {int(LOW_CONFIDENCE_THRESHOLD * 100)}% certainty threshold. The clip may contain multiple shots,
                an unseen stroke class, or heavy camera motion.
            </div>
            """,
            unsafe_allow_html=True,
        )

    score_col, gauge_col = st.columns([1.55, 1.0])
    with score_col:
        status_txt = "LOW CONFIDENCE — REVIEW RECOMMENDED" if prediction["is_uncertain"] else "HIGH CONFIDENCE MATCH"
        st.markdown(
            f"""
            <div class="scoreboard-card">
                <div class="scoreboard-tag">PREDICTED CRICKET SHOT • {status_txt}</div>
                <div class="scoreboard-shot">{prediction['display_shot']}</div>
                <div class="scoreboard-meta">
                    Confidence Score: <strong style="color:#FFD447;">{conf_pct:.2f}%</strong> &nbsp;|&nbsp;
                    Timestamp: {prediction['timestamp']} &nbsp;|&nbsp;
                    Pipeline: 16 Frames → MobileNetV2 → GRU
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        prob_df = pd.DataFrame(
            [
                {"Shot Class": format_shot_name(k), "Probability (%)": round(v * 100.0, 2)}
                for k, v in prediction["probabilities"].items()
            ]
        ).sort_values("Probability (%)", ascending=False)

        st.dataframe(prob_df.head(5), use_container_width=True, hide_index=True)

    with gauge_col:
        st.plotly_chart(
            build_confidence_gauge(conf_pct, prediction["is_uncertain"]),
            use_container_width=True,
        )

    fig = px.bar(
        prob_df,
        x="Probability (%)",
        y="Shot Class",
        orientation="h",
        text="Probability (%)",
        color="Probability (%)",
        color_continuous_scale=["#1D4ED8", "#38BDF8", "#F5B700"],
        title="SOFTMAX CLASS PROBABILITY DISTRIBUTION",
    )
    fig = style_plotly_chart(fig, height=340)
    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        xaxis_range=[0, 110],
        coloraxis_showscale=False,
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    st.plotly_chart(fig, use_container_width=True)

    if rgb_frames is not None:
        with st.expander("View 16 Extracted Uniform Input Frames (224×224)", expanded=False):
            for row_idx in range(4):
                cols = st.columns(4)
                for col_idx in range(4):
                    frame_i = row_idx * 4 + col_idx
                    if frame_i < len(rgb_frames):
                        cols[col_idx].image(
                            rgb_frames[frame_i],
                            caption=f"Frame {frame_i + 1}",
                            use_container_width=True,
                        )

    if st.button("Next Step: Run MediaPipe Pose Analysis →", type="primary"):
        st.switch_page("pages/3_Performance_Analysis.py")
