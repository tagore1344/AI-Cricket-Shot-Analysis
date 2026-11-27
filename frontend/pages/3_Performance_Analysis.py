"""
3_Performance_Analysis.py
PAGE 4: PERFORMANCE ANALYSIS - MediaPipe Pose 12-landmark visualization,
joint angles, alignment, balance, movement consistency, and descriptive feedback.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.pose_analysis import analyze_video_pose
from frontend.ui_helpers import (
    apply_cricket_theme,
    init_session_state,
    render_kpi_card,
    render_page_header,
    render_sidebar_status,
    style_plotly_chart,
)

st.set_page_config(page_title="Performance Analysis | AI Cricket Shot Analyzer", page_icon="🦴", layout="wide")
apply_cricket_theme()
init_session_state()
render_sidebar_status()

render_page_header(
    "Biomechanical Pose & Movement Analysis",
    "Track 12 body landmarks using MediaPipe Pose to inspect elbow/knee angles, shoulder/hip tilt, balance, and movement consistency.",
    badge_text="Step 3 of 4 • Computer Vision Pose",
)

video_path = st.session_state.get("current_video_path")
video_name = st.session_state.get("current_video_name")

if not video_path or not Path(video_path).exists():
    st.warning("No uploaded video found. Upload a video on **1 Video Upload** first.")
    if st.button("Go to Video Upload →", type="primary"):
        st.switch_page("pages/1_Video_Upload.py")
    st.stop()

top_l, top_r = st.columns([2.0, 1.2])
with top_l:
    st.markdown(f'<div class="check-row check-pass">Active Video: <strong>{video_name}</strong></div>', unsafe_allow_html=True)
with top_r:
    run_pose = st.button("Run MediaPipe Pose Analysis →", type="primary", use_container_width=True)

if run_pose:
    with st.spinner("Detecting 12 landmarks and rendering skeleton overlay..."):
        try:
            pose_res = analyze_video_pose(
                video_path=video_path,
                output_dir=str(PROJECT_ROOT / "results" / "pose_runs"),
                save_artifacts=True,
            )
            st.session_state["current_pose_result"] = pose_res
        except Exception as exc:
            st.error(f"Pose analysis failed: {exc}")
            st.stop()

pose_res = st.session_state.get("current_pose_result")

if pose_res is not None:
    pd_info = pose_res["pose_detection"]
    joints = pose_res["joint_angles"]
    ab = pose_res["alignment_and_balance"]
    mv = pose_res["movement_indicators"]
    artifacts = pose_res.get("artifacts", {})

    def fmt_val(val, suffix=""):
        return f"{val}{suffix}" if val is not None else "N/A"

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Pose Coverage", f"{pd_info['detection_rate_pct']:.1f}%", f"{pd_info['detected_frames']}/{pd_info['analyzed_frames']} frames", warn=pd_info["detection_rate_pct"] < 40)
    with k2:
        render_kpi_card("Avg Left Elbow", fmt_val(joints["left_elbow_angle"]["mean"], "°"), f"Range: {fmt_val(joints['left_elbow_angle']['min'])}–{fmt_val(joints['left_elbow_angle']['max'])}°")
    with k3:
        render_kpi_card("Avg Right Elbow", fmt_val(joints["right_elbow_angle"]["mean"], "°"), f"Range: {fmt_val(joints['right_elbow_angle']['min'])}–{fmt_val(joints['right_elbow_angle']['max'])}°")
    with k4:
        render_kpi_card("Avg Left Knee", fmt_val(joints["left_knee_angle"]["mean"], "°"), "Lower-body flexion")
    with k5:
        render_kpi_card("Avg Right Knee", fmt_val(joints["right_knee_angle"]["mean"], "°"), "Lower-body flexion")

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Shoulder Tilt", fmt_val(ab["avg_abs_shoulder_tilt_deg"], "°"), "Avg abs vs horizontal")
    with m2:
        render_kpi_card("Hip Tilt", fmt_val(ab["avg_abs_hip_tilt_deg"], "°"), "Avg abs vs horizontal")
    with m3:
        render_kpi_card("Balance Offset", fmt_val(ab["avg_balance_offset_ratio"]), "Torso vs ankle midpoint")
    with m4:
        render_kpi_card("Smoothness Index", fmt_val(mv["movement_smoothness_index_0_100"], "/100"), f"Δ {fmt_val(mv['mean_frame_angle_delta_deg'], '°/frame')}")

    st.divider()

    st.subheader("Skeleton Landmark Overlay")
    kf_path = artifacts.get("keyframes_image_path")
    if kf_path and Path(kf_path).exists():
        st.image(kf_path, caption="4-Stage MediaPipe Pose Skeleton Keyframes", use_container_width=True)

    overlay_path = artifacts.get("annotated_video_path")
    if overlay_path and Path(overlay_path).exists():
        with open(overlay_path, "rb") as vf:
            st.download_button(
                label="Download Annotated Skeleton Video (.mp4)",
                data=vf.read(),
                file_name=Path(overlay_path).name,
                mime="video/mp4",
            )

    st.divider()
    st.subheader("Frame-by-Frame Biomechanical Charts")
    frame_df = pd.DataFrame(pose_res["frame_by_frame"])

    tab_angles, tab_align, tab_raw = st.tabs(
        ["Elbow & Knee Angles", "Shoulder & Hip Alignment", "Frame-by-Frame Table"]
    )

    with tab_angles:
        fig_angles = go.Figure()
        fig_angles.add_trace(go.Scatter(x=frame_df["frame_index"], y=frame_df["left_elbow_angle"], mode="lines+markers", name="Left Elbow", line=dict(color="#F5B700", width=2.5)))
        fig_angles.add_trace(go.Scatter(x=frame_df["frame_index"], y=frame_df["right_elbow_angle"], mode="lines+markers", name="Right Elbow", line=dict(color="#FDE047", dash="dash", width=2)))
        fig_angles.add_trace(go.Scatter(x=frame_df["frame_index"], y=frame_df["left_knee_angle"], mode="lines+markers", name="Left Knee", line=dict(color="#38BDF8", width=2.5)))
        fig_angles.add_trace(go.Scatter(x=frame_df["frame_index"], y=frame_df["right_knee_angle"], mode="lines+markers", name="Right Knee", line=dict(color="#93C5FD", dash="dash", width=2)))
        fig_angles = style_plotly_chart(fig_angles, height=400)
        fig_angles.update_layout(title="JOINT ANGLES ACROSS FRAMES", xaxis_title="Frame Index", yaxis_title="Angle (deg)", yaxis_range=[0, 190])
        st.plotly_chart(fig_angles, use_container_width=True)

    with tab_align:
        fig_tilt = go.Figure()
        fig_tilt.add_trace(go.Scatter(x=frame_df["frame_index"], y=frame_df["shoulder_tilt_deg"], mode="lines+markers", name="Shoulder Tilt", line=dict(color="#F5B700", width=2.5)))
        fig_tilt.add_trace(go.Scatter(x=frame_df["frame_index"], y=frame_df["hip_tilt_deg"], mode="lines+markers", name="Hip Tilt", line=dict(color="#38BDF8", dash="dash", width=2.5)))
        fig_tilt.add_hline(y=0, line_dash="dot", line_color="#94A3B8")
        fig_tilt = style_plotly_chart(fig_tilt, height=380)
        fig_tilt.update_layout(title="SHOULDER & HIP HORIZONTAL TILT", xaxis_title="Frame Index", yaxis_title="Tilt (deg)")
        st.plotly_chart(fig_tilt, use_container_width=True)

    with tab_raw:
        st.dataframe(frame_df, use_container_width=True, hide_index=True)

    st.divider()
    col_tbl, col_obs = st.columns([1.0, 1.35])
    with col_tbl:
        st.subheader("Joint Angle Summary")
        rows = [
            {
                "Joint": jname.replace("_", " ").title(),
                "Mean (deg)": stats["mean"],
                "Min (deg)": stats["min"],
                "Max (deg)": stats["max"],
                "Std": stats["std"],
                "Samples": stats["samples"],
            }
            for jname, stats in joints.items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with col_obs:
        st.subheader("Descriptive Observations")
        for note in pose_res["descriptive_observations"]:
            cls = "obs-item obs-scope" if note.startswith("Scope note:") else "obs-item"
            st.markdown(f'<div class="{cls}">{note}</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    if st.button("Next Step: Generate Performance Report →", type="primary"):
        st.switch_page("pages/5_Report_Generation.py")
