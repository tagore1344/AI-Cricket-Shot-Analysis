"""
5_Report_Generation.py
PAGE 6: REPORT GENERATION - Structured summary preview and Phase 10 PDF export hook.
"""

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.ui_helpers import (
    apply_cricket_theme,
    init_session_state,
    render_kpi_card,
    render_page_header,
    render_sidebar_status,
)

st.set_page_config(page_title="Report Generation | AI Cricket Shot Analyzer", page_icon="📄", layout="wide")
apply_cricket_theme()
init_session_state()
render_sidebar_status()

render_page_header(
    "Performance Analysis Report Generator",
    "Review video metadata, predicted shot, confidence score, MediaPipe Pose measurements, and export a PDF report.",
    badge_text="Step 4 of 4 • PDF Export",
)

video_name = st.session_state.get("current_video_name")
video_meta = st.session_state.get("current_video_meta")
prediction = st.session_state.get("current_prediction")
pose_res = st.session_state.get("current_pose_result")

if not video_name or not prediction:
    st.warning("Complete **1 Video Upload** and **2 Shot Recognition** first to assemble a performance report.")
    if st.button("Go to Video Upload →", type="primary"):
        st.switch_page("pages/1_Video_Upload.py")
    st.stop()

report_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
short_vname = video_name if len(video_name) <= 28 else video_name[:25] + "..."

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Video Clip", short_vname, "Analyzed input")
with c2:
    render_kpi_card("Predicted Shot", prediction["display_shot"], "MobileNetV2 + GRU")
with c3:
    render_kpi_card("Confidence", f"{prediction['confidence'] * 100:.2f}%", "Softmax top-1", warn=prediction["is_uncertain"])
with c4:
    render_kpi_card("Report Time", report_timestamp.split(" ")[1], report_timestamp.split(" ")[0])

st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

if video_meta:
    st.markdown(
        f"""
        <div class="glass-card">
            <h4>Video Technical Metadata</h4>
            <p>
                <strong>File:</strong> {video_name} &nbsp;|&nbsp;
                <strong>Duration:</strong> {video_meta['duration_sec']:.2f}s &nbsp;|&nbsp;
                <strong>Resolution:</strong> {video_meta['width']}×{video_meta['height']} &nbsp;|&nbsp;
                <strong>FPS:</strong> {video_meta['fps']} &nbsp;|&nbsp;
                <strong>Total Frames:</strong> {video_meta['total_frames']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

if pose_res:
    st.subheader("Included Pose Measurements")
    joints = pose_res["joint_angles"]
    pose_rows = [
        {"Measurement": "Pose Detection Rate (%)", "Value": pose_res["pose_detection"]["detection_rate_pct"]},
        {"Measurement": "Avg Left Elbow Angle (deg)", "Value": joints["left_elbow_angle"]["mean"]},
        {"Measurement": "Avg Right Elbow Angle (deg)", "Value": joints["right_elbow_angle"]["mean"]},
        {"Measurement": "Avg Left Knee Angle (deg)", "Value": joints["left_knee_angle"]["mean"]},
        {"Measurement": "Avg Right Knee Angle (deg)", "Value": joints["right_knee_angle"]["mean"]},
        {"Measurement": "Avg Abs Shoulder Tilt (deg)", "Value": pose_res["alignment_and_balance"]["avg_abs_shoulder_tilt_deg"]},
        {"Measurement": "Avg Abs Hip Tilt (deg)", "Value": pose_res["alignment_and_balance"]["avg_abs_hip_tilt_deg"]},
        {"Measurement": "Balance Offset Ratio", "Value": pose_res["alignment_and_balance"]["avg_balance_offset_ratio"]},
        {"Measurement": "Movement Smoothness (0-100)", "Value": pose_res["movement_indicators"]["movement_smoothness_index_0_100"]},
    ]
    st.dataframe(pd.DataFrame(pose_rows), use_container_width=True, hide_index=True)
else:
    st.markdown(
        '<div class="check-row check-warn">Tip: Run <strong>3 Performance Analysis</strong> before exporting so MediaPipe Pose metrics and charts are included.</div>',
        unsafe_allow_html=True,
    )

st.divider()

try:
    from reports.pdf_generator import generate_analysis_pdf

    if st.button("Generate Downloadable PDF Report →", type="primary"):
        with st.spinner("Building PDF report with metrics and charts..."):
            pdf_path = generate_analysis_pdf(
                video_name=video_name,
                video_meta=video_meta or {},
                prediction=prediction,
                pose_result=pose_res,
                output_dir=str(PROJECT_ROOT / "reports"),
            )
            st.session_state["current_report_path"] = str(pdf_path)
            st.success(f"PDF report generated: {Path(pdf_path).name}")

    if st.session_state.get("current_report_path") and Path(st.session_state["current_report_path"]).exists():
        rpath = Path(st.session_state["current_report_path"])
        with open(rpath, "rb") as f:
            st.download_button(
                label="Download PDF Performance Report",
                data=f.read(),
                file_name=rpath.name,
                mime="application/pdf",
            )
except ImportError:
    st.markdown(
        """
        <div class="glass-card">
            <h4>PDF Export Ready for Phase 10</h4>
            <p>Your report preview is wired and working. The downloadable PDF generator
            (<code>reports/pdf_generator.py</code>) will be added in <strong>Phase 10</strong> and will activate automatically here.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
