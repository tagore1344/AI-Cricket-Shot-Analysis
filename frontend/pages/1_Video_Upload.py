"""
1_Video_Upload.py
PAGE 2: VIDEO UPLOAD - Upload MP4, AVI, or MOV videos, validate quality, and preview.
"""

import sys
from datetime import datetime
from pathlib import Path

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
    sample_preview_frames,
)
from preprocessing.extract_frames import SEQUENCE_LENGTH, get_video_metadata

st.set_page_config(page_title="Video Upload | AI Cricket Shot Analyzer", page_icon="🎥", layout="wide")
apply_cricket_theme()
init_session_state()
render_sidebar_status()

render_page_header(
    "Video Upload & Validation",
    "Upload a single-shot cricket batting video (.mp4, .avi, or .mov). Best results come from 1–10 second clips.",
    badge_text="Step 1 of 4 • Video Input",
)

ALLOWED_TYPES = ["mp4", "avi", "mov"]
MIN_DURATION_SEC = 0.5
MAX_DURATION_SEC = 15.0
MIN_RESOLUTION = 160

uploads_dir = PROJECT_ROOT / "uploads"
uploads_dir.mkdir(parents=True, exist_ok=True)

uploaded_file = st.file_uploader(
    "Drop a cricket batting video here or click Browse files",
    type=ALLOWED_TYPES,
    help="Trim long match highlights down to a single batting shot (2–5 seconds) for highest accuracy.",
)

if uploaded_file is not None:
    ext = Path(uploaded_file.name).suffix.lower()
    if ext.lstrip(".") not in ALLOWED_TYPES:
        st.error(f"Unsupported format '{ext}'. Upload MP4, AVI, or MOV.")
        st.stop()

    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in Path(uploaded_file.name).stem)
    saved_path = uploads_dir / f"{safe_stem}_{timestamp_tag}{ext}"

    if (
        st.session_state.get("current_video_name") != uploaded_file.name
        or not st.session_state.get("current_video_path")
        or not Path(st.session_state["current_video_path"]).exists()
    ):
        with open(saved_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            meta = get_video_metadata(str(saved_path))
        except Exception as exc:
            saved_path.unlink(missing_ok=True)
            st.error(f"Video validation failed: {exc}")
            st.stop()

        meta["file_size_mb"] = round(saved_path.stat().st_size / (1024 * 1024), 2)

        st.session_state["current_video_path"] = str(saved_path)
        st.session_state["current_video_name"] = uploaded_file.name
        st.session_state["current_video_meta"] = meta
        st.session_state["current_video_id"] = None
        st.session_state["current_prediction"] = None
        st.session_state["current_prediction_id"] = None
        st.session_state["current_frames_rgb"] = None
        st.session_state["current_pose_result"] = None
        st.session_state["current_pose_id"] = None
        st.session_state["current_report_path"] = None

if st.session_state.get("current_video_path") and Path(st.session_state["current_video_path"]).exists():
    vpath = Path(st.session_state["current_video_path"])
    meta = st.session_state["current_video_meta"]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Duration", f"{meta['duration_sec']:.2f}s", "Clip length", warn=meta["duration_sec"] > MAX_DURATION_SEC)
    with c2:
        render_kpi_card("Frame Rate", f"{meta['fps']:.1f} FPS", "Playback speed")
    with c3:
        render_kpi_card("Total Frames", f"{meta['total_frames']}", f"Min required: {SEQUENCE_LENGTH}")
    with c4:
        render_kpi_card("Resolution", f"{meta['width']}×{meta['height']}", "Width × Height")
    with c5:
        render_kpi_card("File Size", f"{meta.get('file_size_mb', 0):.2f} MB", vpath.suffix.upper().lstrip("."))

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    checks = []
    has_blocking_error = False

    if meta["total_frames"] >= SEQUENCE_LENGTH:
        checks.append(("pass", f"PASS — Frame count ({meta['total_frames']}) satisfies minimum temporal window (>= {SEQUENCE_LENGTH} frames)."))
    else:
        checks.append(("fail", f"FAIL — Only {meta['total_frames']} readable frames; at least {SEQUENCE_LENGTH} frames are required."))
        has_blocking_error = True

    if MIN_DURATION_SEC <= meta["duration_sec"] <= MAX_DURATION_SEC:
        checks.append(("pass", f"PASS — Duration ({meta['duration_sec']:.2f}s) is optimal for single-shot recognition."))
    elif meta["duration_sec"] < MIN_DURATION_SEC:
        checks.append(("warn", f"WARN — Very short clip ({meta['duration_sec']:.2f}s); shot motion may be incomplete."))
    else:
        checks.append(("warn", f"WARN — Long clip ({meta['duration_sec']:.2f}s). Trim to a single 2–5s batting stroke for best accuracy."))

    if meta["width"] >= MIN_RESOLUTION and meta["height"] >= MIN_RESOLUTION:
        checks.append(("pass", f"PASS — Resolution ({meta['width']}×{meta['height']}) is sufficient for CNN and MediaPipe Pose."))
    else:
        checks.append(("warn", f"WARN — Low resolution ({meta['width']}×{meta['height']}); landmark tracking may be noisy."))

    st.subheader("Quality & Format Checks")
    for status, msg in checks:
        st.markdown(f'<div class="check-row check-{status}">{msg}</div>', unsafe_allow_html=True)

    st.divider()
    st.subheader("Video & Filmstrip Preview")
    col_vid, col_frames = st.columns([1.05, 1.35])

    with col_vid:
        if vpath.suffix.lower() in (".mp4", ".mov"):
            st.video(str(vpath))
        else:
            st.markdown(
                """
                <div class="glass-card">
                    <h4>AVI Playback Note</h4>
                    <p>Browsers rarely play raw <code>.avi</code> codecs natively, but OpenCV decoded this clip cleanly.
                    Inspect the sampled frames on the right and proceed to Shot Recognition.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_frames:
        previews = sample_preview_frames(str(vpath), num_frames=4)
        if previews:
            pcols = st.columns(len(previews))
            for col, (f_num, img_rgb) in zip(pcols, previews):
                col.image(img_rgb, caption=f"Frame {f_num}", use_container_width=True)

    if not has_blocking_error:
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        if st.button("Next Step: Recognize Cricket Shot →", type="primary"):
            st.switch_page("pages/2_Shot_Recognition.py")
else:
    st.markdown(
        """
        <div class="glass-card">
            <h4>Ready for Analysis</h4>
            <p>Upload any clip from your computer or test folder (e.g., <code>dataset/test/cover_drive/</code>) to validate
            and preview it before running deep learning classification.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
