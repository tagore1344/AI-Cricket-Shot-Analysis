"""
4_Analytics_Dashboard.py
PAGE 5: ANALYTICS DASHBOARD - Shot distribution, history, and independent test metrics.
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
    apply_cricket_theme,
    format_shot_name,
    init_session_state,
    load_evaluation_metrics,
    render_kpi_card,
    render_page_header,
    render_sidebar_status,
    style_plotly_chart,
)

st.set_page_config(page_title="Analytics Dashboard | AI Cricket Shot Analyzer", page_icon="📊", layout="wide")
apply_cricket_theme()
init_session_state()
render_sidebar_status()

render_page_header(
    "Sports Analytics & Model Performance Center",
    "Track recognized shot distributions, session history, and independent test-set evaluation metrics.",
    badge_text="Match Stats & Model Benchmarks",
)

history = st.session_state.get("session_history", [])
st.subheader("Session Recognition Analytics")

if history:
    hist_df = pd.DataFrame(history)
    total_videos = len(hist_df)
    avg_conf = hist_df["confidence"].mean() * 100.0
    most_common = hist_df["predicted_shot"].value_counts().idxmax()
    uncertain_count = int(hist_df["uncertain"].sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Videos Analyzed", f"{total_videos}", "Current session")
    with c2:
        render_kpi_card("Avg Confidence", f"{avg_conf:.1f}%", "Softmax top-1 mean")
    with c3:
        render_kpi_card("Most Frequent Shot", most_common, "Top recognized stroke")
    with c4:
        render_kpi_card("Uncertainty Flags", f"{uncertain_count}", "Below 70% threshold", warn=uncertain_count > 0)

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    col_dist, col_stats = st.columns([1.2, 1.0])
    shot_stats = (
        hist_df.groupby("predicted_shot", as_index=False)
        .agg(
            Videos=("video_name", "count"),
            Avg_Confidence=("confidence", lambda s: round(float(s.mean()) * 100.0, 2)),
            Max_Confidence=("confidence", lambda s: round(float(s.max()) * 100.0, 2)),
        )
        .rename(columns={"predicted_shot": "Shot Class", "Avg_Confidence": "Avg Confidence (%)", "Max_Confidence": "Max Confidence (%)"})
    )

    with col_dist:
        fig_dist = px.bar(
            shot_stats,
            x="Shot Class",
            y="Videos",
            text="Videos",
            color_discrete_sequence=["#F5B700"],
            title="RECOGNIZED SHOT DISTRIBUTION",
        )
        fig_dist = style_plotly_chart(fig_dist, height=340)
        fig_dist.update_traces(textposition="outside")
        st.plotly_chart(fig_dist, use_container_width=True)

    with col_stats:
        st.markdown("**Shot-Wise Statistics**")
        st.dataframe(shot_stats, use_container_width=True, hide_index=True)

    st.markdown("**Recognition History**")
    display_hist = hist_df[["timestamp", "video_name", "predicted_shot", "confidence", "uncertain"]].copy()
    display_hist["confidence"] = (display_hist["confidence"] * 100.0).round(2)
    display_hist.columns = ["Timestamp", "Video File", "Predicted Shot", "Confidence (%)", "Uncertain Flag"]
    st.dataframe(display_hist, use_container_width=True, hide_index=True)
else:
    st.markdown(
        """
        <div class="glass-card">
            <h4>No Session History Yet</h4>
            <p>Upload and classify a cricket clip on Pages 2 and 3 to populate live shot distribution and history tables.
            Permanent SQLite history across restarts connects in Phase 9.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()
st.subheader("Independent Test-Set Model Performance")
metrics = load_evaluation_metrics()

if metrics:
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_kpi_card("Test Samples", f"{metrics['test_samples']}", "Untouched test split")
    with m2:
        render_kpi_card("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%", "Top-1 accuracy")
    with m3:
        render_kpi_card("Top-2 Accuracy", f"{metrics['top2_accuracy'] * 100:.2f}%", "Top-2 match rate")
    with m4:
        render_kpi_card("Macro Precision", f"{metrics['macro_precision'] * 100:.2f}%", f"Recall: {metrics['macro_recall'] * 100:.2f}%")
    with m5:
        render_kpi_card("Macro F1-Score", f"{metrics['macro_f1'] * 100:.2f}%", f"Test Loss: {metrics['test_loss']:.4f}")

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    per_cls_rows = [
        {
            "Shot Class": format_shot_name(cname),
            "Precision (%)": round(vals["precision"] * 100.0, 2),
            "Recall (%)": round(vals["recall"] * 100.0, 2),
            "F1-Score (%)": round(vals["f1_score"] * 100.0, 2),
            "Support": vals["support"],
        }
        for cname, vals in metrics["per_class"].items()
    ]
    st.dataframe(pd.DataFrame(per_cls_rows), use_container_width=True, hide_index=True)

    results_dir = PROJECT_ROOT / "results"
    cm_img = results_dir / "confusion_matrix.png"
    hist_img = results_dir / "training_history_combined.png"

    ic1, ic2 = st.columns(2)
    with ic1:
        if cm_img.exists():
            st.image(str(cm_img), caption="Independent Test Set Confusion Matrix", use_container_width=True)
    with ic2:
        if hist_img.exists():
            st.image(str(hist_img), caption="Training & Validation Accuracy / Loss Curves", use_container_width=True)
else:
    st.warning("No evaluation metrics found at `results/evaluation_metrics.json`. Run Phase 6 evaluation first.")
