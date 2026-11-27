"""
pose_analysis.py
Phase 7: MediaPipe Pose biomechanical analysis module for AI Cricket Shot Analysis.
Detects 12 body landmarks, computes elbow/knee joint angles, shoulder/hip alignment,
body balance indicators, movement consistency, and follow-through indicators,
renders a skeleton-overlay video and diagnostic charts, and generates strictly
descriptive (non-prescriptive) movement observations.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose

# Exact 12 required landmarks
TARGET_LANDMARKS = {
    "left_shoulder": mp_pose.PoseLandmark.LEFT_SHOULDER,
    "right_shoulder": mp_pose.PoseLandmark.RIGHT_SHOULDER,
    "left_elbow": mp_pose.PoseLandmark.LEFT_ELBOW,
    "right_elbow": mp_pose.PoseLandmark.RIGHT_ELBOW,
    "left_wrist": mp_pose.PoseLandmark.LEFT_WRIST,
    "right_wrist": mp_pose.PoseLandmark.RIGHT_WRIST,
    "left_hip": mp_pose.PoseLandmark.LEFT_HIP,
    "right_hip": mp_pose.PoseLandmark.RIGHT_HIP,
    "left_knee": mp_pose.PoseLandmark.LEFT_KNEE,
    "right_knee": mp_pose.PoseLandmark.RIGHT_KNEE,
    "left_ankle": mp_pose.PoseLandmark.LEFT_ANKLE,
    "right_ankle": mp_pose.PoseLandmark.RIGHT_ANKLE,
}

# Custom skeleton connections covering the 12 core landmarks
SKELETON_EDGES = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]

MIN_LANDMARK_VISIBILITY = 0.35


def calculate_joint_angle(
    point_a: Tuple[float, float],
    point_b: Tuple[float, float],
    point_c: Tuple[float, float],
) -> Optional[float]:
    """Calculate the interior angle (degrees, 0-180) at vertex point_b formed by A-B-C."""
    a = np.array(point_a, dtype=np.float64)
    b = np.array(point_b, dtype=np.float64)
    c = np.array(point_c, dtype=np.float64)

    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return None

    cos_angle = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return round(float(np.degrees(np.arccos(cos_angle))), 2)


def calculate_horizontal_tilt(
    left_pt: Tuple[float, float],
    right_pt: Tuple[float, float],
) -> float:
    """
    Calculate alignment angle (degrees) of the line joining left_pt and right_pt
    relative to the horizontal axis (0 deg = completely level).
    """
    dx = abs(right_pt[0] - left_pt[0])
    dy = right_pt[1] - left_pt[1]
    angle_deg = math.degrees(math.atan2(dy, max(dx, 1e-6)))
    return round(float(angle_deg), 2)


def _safe_stats(values: List[Optional[float]]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return {"mean": None, "min": None, "max": None, "std": None, "samples": 0}
    arr = np.array(clean, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
        "std": round(float(arr.std()), 2),
        "samples": int(len(clean)),
    }


def _draw_skeleton_and_hud(
    frame_bgr: np.ndarray,
    points_px: Dict[str, Tuple[int, int, float]],
    frame_metrics: Dict,
    frame_idx: int,
    total_frames: int,
) -> np.ndarray:
    """Draw the 12-landmark skeleton overlay and compact metric HUD onto a frame."""
    annotated = frame_bgr.copy()

    # Draw bones
    for p1_name, p2_name in SKELETON_EDGES:
        if p1_name in points_px and p2_name in points_px:
            x1, y1, v1 = points_px[p1_name]
            x2, y2, v2 = points_px[p2_name]
            if v1 >= MIN_LANDMARK_VISIBILITY and v2 >= MIN_LANDMARK_VISIBILITY:
                cv2.line(annotated, (x1, y1), (x2, y2), (0, 230, 118), 2, cv2.LINE_AA)

    # Draw joints
    for name, (x, y, vis) in points_px.items():
        if vis >= MIN_LANDMARK_VISIBILITY:
            color = (0, 165, 255) if "elbow" in name or "knee" in name else (255, 255, 255)
            cv2.circle(annotated, (x, y), 4, color, -1, cv2.LINE_AA)
            cv2.circle(annotated, (x, y), 5, (20, 20, 20), 1, cv2.LINE_AA)

    # Compact semi-transparent HUD bar at top-left
    h, w = annotated.shape[:2]
    hud_w = min(290, w - 10)
    hud_h = 92
    overlay = annotated.copy()
    cv2.rectangle(overlay, (6, 6), (6 + hud_w, 6 + hud_h), (18, 28, 22), -1)
    cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0, annotated)

    def fmt(val: Optional[float], unit: str = "deg") -> str:
        return f"{val:.1f}{unit}" if val is not None else "N/A"

    lines = [
        f"Frame: {frame_idx + 1}/{total_frames}",
        f"L/R Elbow: {fmt(frame_metrics.get('left_elbow_angle'), '')} / {fmt(frame_metrics.get('right_elbow_angle'), '')} deg",
        f"L/R Knee:  {fmt(frame_metrics.get('left_knee_angle'), '')} / {fmt(frame_metrics.get('right_knee_angle'), '')} deg",
        f"Shldr/Hip Tilt: {fmt(frame_metrics.get('shoulder_tilt_deg'), '')} / {fmt(frame_metrics.get('hip_tilt_deg'), '')} deg",
    ]
    for i, text in enumerate(lines):
        cv2.putText(
            annotated,
            text,
            (12, 24 + i * 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (235, 255, 240),
            1,
            cv2.LINE_AA,
        )

    return annotated


def _plot_pose_angles(frame_records: List[Dict], output_path: Path, video_name: str) -> None:
    """Save a 2-panel chart showing joint angles and shoulder/hip alignment over frames."""
    frames = [r["frame_index"] for r in frame_records]
    l_elbow = [r["left_elbow_angle"] if r["left_elbow_angle"] is not None else np.nan for r in frame_records]
    r_elbow = [r["right_elbow_angle"] if r["right_elbow_angle"] is not None else np.nan for r in frame_records]
    l_knee = [r["left_knee_angle"] if r["left_knee_angle"] is not None else np.nan for r in frame_records]
    r_knee = [r["right_knee_angle"] if r["right_knee_angle"] is not None else np.nan for r in frame_records]
    sh_tilt = [r["shoulder_tilt_deg"] if r["shoulder_tilt_deg"] is not None else np.nan for r in frame_records]
    hp_tilt = [r["hip_tilt_deg"] if r["hip_tilt_deg"] is not None else np.nan for r in frame_records]

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True)

    axes[0].plot(frames, l_elbow, label="Left Elbow", color="#1B5E20", linewidth=2)
    axes[0].plot(frames, r_elbow, label="Right Elbow", color="#66BB6A", linewidth=2, linestyle="--")
    axes[0].plot(frames, l_knee, label="Left Knee", color="#0D47A1", linewidth=2)
    axes[0].plot(frames, r_knee, label="Right Knee", color="#42A5F5", linewidth=2, linestyle="--")
    axes[0].set_title(f"Joint Angle Progression Across Frames ({video_name})", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Angle (degrees)")
    axes[0].set_ylim(0, 190)
    axes[0].legend(loc="upper right", ncol=2, fontsize=9)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(frames, sh_tilt, label="Shoulder Alignment Tilt", color="#E65100", linewidth=2)
    axes[1].plot(frames, hp_tilt, label="Hip Alignment Tilt", color="#6A1B9A", linewidth=2, linestyle="--")
    axes[1].axhline(0, color="#666666", linewidth=0.9, linestyle=":")
    axes[1].set_title("Shoulder & Hip Alignment Relative to Horizontal", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Frame Index")
    axes[1].set_ylabel("Tilt Angle (degrees)")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def _save_keyframes_strip(
    annotated_frames_rgb: List[Tuple[int, np.ndarray]],
    output_path: Path,
    video_name: str,
) -> None:
    """Save 4 evenly spaced skeleton-overlay keyframes for reports and Streamlit display."""
    if not annotated_frames_rgb:
        return
    indices = np.linspace(0, len(annotated_frames_rgb) - 1, num=min(4, len(annotated_frames_rgb)), dtype=int)
    phase_labels = ["Early Phase", "Mid-Early Phase", "Mid-Late Phase", "Follow-Through Phase"]

    fig, axes = plt.subplots(1, len(indices), figsize=(14, 3.8))
    if len(indices) == 1:
        axes = [axes]

    fig.suptitle(f"MediaPipe Pose Skeleton Keyframes: {video_name}", fontsize=13, fontweight="bold")
    for pos, idx in enumerate(indices):
        f_num, rgb_img = annotated_frames_rgb[int(idx)]
        axes[pos].imshow(rgb_img)
        label = phase_labels[pos] if pos < len(phase_labels) else f"Keyframe {pos + 1}"
        axes[pos].set_title(f"{label} (Frame {f_num + 1})", fontsize=9.5, fontweight="bold")
        axes[pos].axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def _generate_descriptive_observations(
    detection_rate_pct: float,
    joint_summary: Dict,
    alignment_balance: Dict,
    movement: Dict,
) -> List[str]:
    """
    Generate simple, objective, descriptive observations based strictly on measured
    2D pose landmarks. Never claims posture is technically correct/incorrect or
    measures ball speed, power, timing, or shot accuracy.
    """
    notes: List[str] = []

    if detection_rate_pct < 30.0:
        notes.append(
            f"Pose landmarks were detected in only {detection_rate_pct:.1f}% of frames, "
            "which may occur in distant broadcast camera angles or partial occlusion; "
            "treat geometric estimates with caution."
        )
    else:
        notes.append(
            f"MediaPipe Pose tracked body landmarks across {detection_rate_pct:.1f}% of video frames."
        )

    le = joint_summary["left_elbow_angle"]
    re = joint_summary["right_elbow_angle"]
    if le["mean"] is not None and re["mean"] is not None:
        notes.append(
            f"Observed elbow angles averaged {le['mean']:.1f} deg (left, range {le['min']:.1f}-{le['max']:.1f} deg) "
            f"and {re['mean']:.1f} deg (right, range {re['min']:.1f}-{re['max']:.1f} deg)."
        )

    lk = joint_summary["left_knee_angle"]
    rk = joint_summary["right_knee_angle"]
    if lk["mean"] is not None and rk["mean"] is not None:
        notes.append(
            f"Observed knee angles averaged {lk['mean']:.1f} deg (left) and {rk['mean']:.1f} deg (right), "
            "reflecting knee flexion across the stance and stride."
        )

    sh_abs = alignment_balance.get("avg_abs_shoulder_tilt_deg")
    hp_abs = alignment_balance.get("avg_abs_hip_tilt_deg")
    if sh_abs is not None and hp_abs is not None:
        notes.append(
            f"Mean absolute shoulder tilt was {sh_abs:.1f} deg and hip tilt was {hp_abs:.1f} deg "
            "relative to the horizontal frame axis."
        )

    bal_offset = alignment_balance.get("avg_balance_offset_ratio")
    if bal_offset is not None:
        if bal_offset <= 0.25:
            bal_desc = "stayed close to the midpoint between the ankles"
        elif bal_offset <= 0.55:
            bal_desc = "shifted moderately across the base of support during the shot"
        else:
            bal_desc = "showed a wide lateral shift relative to the ankle midpoint"
        notes.append(
            f"Body balance indicator: the projected torso center {bal_desc} "
            f"(mean normalized horizontal offset = {bal_offset:.2f})."
        )

    smoothness = movement.get("mean_frame_angle_delta_deg")
    if smoothness is not None:
        notes.append(
            f"Movement consistency indicator: mean frame-to-frame joint angle change was "
            f"{smoothness:.1f} deg/frame (lower values indicate smoother measured transitions)."
        )

    ft_rise = movement.get("follow_through_wrist_elevation_delta")
    if ft_rise is not None:
        if ft_rise > 0.03:
            ft_desc = "higher wrist elevation in the final 30% of frames compared to early frames"
        elif ft_rise < -0.03:
            ft_desc = "lower wrist position in the final 30% of frames compared to early frames"
        else:
            ft_desc = "similar wrist height between early frames and the final 30% of frames"
        notes.append(
            f"Follow-through indicator: observed {ft_desc} "
            f"(normalized vertical wrist shift = {ft_rise:+.3f})."
        )

    notes.append(
        "Scope note: These measurements are descriptive 2D geometric indicators extracted from video frames. "
        "They do not constitute an expert-validated coaching verdict and do not measure ball speed, "
        "shot power, timing, or shot accuracy."
    )
    return notes


def analyze_video_pose(
    video_path: str,
    output_dir: str = "results",
    save_artifacts: bool = True,
    max_frames: int = 180,
) -> Dict:
    """
    Run MediaPipe Pose analysis on a cricket batting video.

    Args:
        video_path: Path to input video (.mp4, .avi, .mov, .mkv).
        output_dir: Directory where overlay video, charts, and JSON summary are saved.
        save_artifacts: Whether to write overlay video, PNG charts, and JSON to disk.
        max_frames: Cap analyzed frames to keep long clips responsive on CPU.

    Returns:
        JSON-serializable dict with pose detection stats, joint angles, alignment,
        balance, movement consistency, follow-through, frame-by-frame series,
        descriptive observations, and artifact paths.
    """
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Video has no readable frames: {video_path}")

    # Sample evenly if a clip exceeds max_frames
    if total_frames > max_frames:
        sample_indices = set(np.linspace(0, total_frames - 1, num=max_frames, dtype=int).tolist())
    else:
        sample_indices = set(range(total_frames))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = vpath.stem

    overlay_video_path = out_dir / f"pose_overlay_{stem}.mp4"
    angles_chart_path = out_dir / f"pose_angles_{stem}.png"
    keyframes_path = out_dir / f"pose_keyframes_{stem}.png"
    json_summary_path = out_dir / f"pose_analysis_{stem}.json"

    writer = None
    if save_artifacts:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_fps = min(fps, 30.0) if fps > 0 else 25.0
        writer = cv2.VideoWriter(str(overlay_video_path), fourcc, out_fps, (width, height))

    frame_records: List[Dict] = []
    annotated_rgb_buffer: List[Tuple[int, np.ndarray]] = []
    detected_frames = 0
    analyzed_frames = 0

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    ) as pose:
        frame_idx = 0
        while True:
            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                break

            if frame_idx not in sample_indices:
                frame_idx += 1
                continue

            analyzed_frames += 1
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            record: Dict = {
                "frame_index": frame_idx,
                "pose_detected": False,
                "left_elbow_angle": None,
                "right_elbow_angle": None,
                "left_knee_angle": None,
                "right_knee_angle": None,
                "shoulder_tilt_deg": None,
                "hip_tilt_deg": None,
                "balance_offset_ratio": None,
                "wrist_elevation_norm": None,
            }

            points_px: Dict[str, Tuple[int, int, float]] = {}

            if results.pose_landmarks:
                detected_frames += 1
                record["pose_detected"] = True
                lms = results.pose_landmarks.landmark

                coords: Dict[str, Tuple[float, float, float]] = {}
                for name, enum_idx in TARGET_LANDMARKS.items():
                    lm = lms[enum_idx.value]
                    coords[name] = (float(lm.x), float(lm.y), float(lm.visibility))
                    points_px[name] = (int(lm.x * width), int(lm.y * height), float(lm.visibility))

                def visible(*names: str) -> bool:
                    return all(coords[n][2] >= MIN_LANDMARK_VISIBILITY for n in names)

                def pt_px(name: str) -> Tuple[float, float]:
                    return (coords[name][0] * width, coords[name][1] * height)

                # Joint angles (computed in pixel space to respect video aspect ratio)
                if visible("left_shoulder", "left_elbow", "left_wrist"):
                    record["left_elbow_angle"] = calculate_joint_angle(
                        pt_px("left_shoulder"), pt_px("left_elbow"), pt_px("left_wrist")
                    )
                if visible("right_shoulder", "right_elbow", "right_wrist"):
                    record["right_elbow_angle"] = calculate_joint_angle(
                        pt_px("right_shoulder"), pt_px("right_elbow"), pt_px("right_wrist")
                    )
                if visible("left_hip", "left_knee", "left_ankle"):
                    record["left_knee_angle"] = calculate_joint_angle(
                        pt_px("left_hip"), pt_px("left_knee"), pt_px("left_ankle")
                    )
                if visible("right_hip", "right_knee", "right_ankle"):
                    record["right_knee_angle"] = calculate_joint_angle(
                        pt_px("right_hip"), pt_px("right_knee"), pt_px("right_ankle")
                    )

                # Shoulder and hip alignment (horizontal tilt in degrees)
                if visible("left_shoulder", "right_shoulder"):
                    record["shoulder_tilt_deg"] = calculate_horizontal_tilt(
                        pt_px("left_shoulder"), pt_px("right_shoulder")
                    )
                if visible("left_hip", "right_hip"):
                    record["hip_tilt_deg"] = calculate_horizontal_tilt(
                        pt_px("left_hip"), pt_px("right_hip")
                    )

                # Body balance indicator: horizontal distance between torso center and ankle midpoint,
                # normalized by stance width (or shoulder width if ankles are close together)
                if visible("left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_ankle", "right_ankle"):
                    torso_x = (
                        coords["left_shoulder"][0]
                        + coords["right_shoulder"][0]
                        + coords["left_hip"][0]
                        + coords["right_hip"][0]
                    ) / 4.0
                    ankle_mid_x = (coords["left_ankle"][0] + coords["right_ankle"][0]) / 2.0
                    stance_width = abs(coords["right_ankle"][0] - coords["left_ankle"][0])
                    shoulder_width = abs(coords["right_shoulder"][0] - coords["left_shoulder"][0])
                    denom = max(stance_width, shoulder_width, 0.05)
                    record["balance_offset_ratio"] = round(abs(torso_x - ankle_mid_x) / denom, 3)

                # Wrist elevation relative to shoulder line (positive = wrists higher than shoulders)
                if visible("left_shoulder", "right_shoulder", "left_wrist", "right_wrist"):
                    shoulder_y = (coords["left_shoulder"][1] + coords["right_shoulder"][1]) / 2.0
                    wrist_y = (coords["left_wrist"][1] + coords["right_wrist"][1]) / 2.0
                    # Image y increases downward, so (shoulder_y - wrist_y) > 0 means wrists above shoulders
                    record["wrist_elevation_norm"] = round(float(shoulder_y - wrist_y), 4)

            frame_records.append(record)

            annotated_bgr = _draw_skeleton_and_hud(
                frame_bgr, points_px, record, frame_idx, total_frames
            )
            if writer is not None:
                writer.write(annotated_bgr)
            if save_artifacts:
                annotated_rgb_buffer.append((frame_idx, cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)))

            frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    detection_rate_pct = round((detected_frames / max(analyzed_frames, 1)) * 100.0, 2)

    joint_summary = {
        "left_elbow_angle": _safe_stats([r["left_elbow_angle"] for r in frame_records]),
        "right_elbow_angle": _safe_stats([r["right_elbow_angle"] for r in frame_records]),
        "left_knee_angle": _safe_stats([r["left_knee_angle"] for r in frame_records]),
        "right_knee_angle": _safe_stats([r["right_knee_angle"] for r in frame_records]),
    }

    sh_tilts = [abs(r["shoulder_tilt_deg"]) for r in frame_records if r["shoulder_tilt_deg"] is not None]
    hp_tilts = [abs(r["hip_tilt_deg"]) for r in frame_records if r["hip_tilt_deg"] is not None]
    bal_vals = [r["balance_offset_ratio"] for r in frame_records if r["balance_offset_ratio"] is not None]

    alignment_balance = {
        "shoulder_tilt_deg": _safe_stats([r["shoulder_tilt_deg"] for r in frame_records]),
        "hip_tilt_deg": _safe_stats([r["hip_tilt_deg"] for r in frame_records]),
        "avg_abs_shoulder_tilt_deg": round(float(np.mean(sh_tilts)), 2) if sh_tilts else None,
        "avg_abs_hip_tilt_deg": round(float(np.mean(hp_tilts)), 2) if hp_tilts else None,
        "avg_balance_offset_ratio": round(float(np.mean(bal_vals)), 3) if bal_vals else None,
        "balance_std": round(float(np.std(bal_vals)), 3) if bal_vals else None,
    }

    # Movement consistency: average frame-to-frame absolute angle delta across all 4 joints
    deltas: List[float] = []
    for key in ("left_elbow_angle", "right_elbow_angle", "left_knee_angle", "right_knee_angle"):
        series = [r[key] for r in frame_records if r[key] is not None]
        if len(series) >= 2:
            diffs = np.abs(np.diff(series))
            deltas.extend(diffs.tolist())

    mean_delta = round(float(np.mean(deltas)), 2) if deltas else None
    consistency_score = (
        round(max(0.0, min(100.0, 100.0 - mean_delta * 2.5)), 1)
        if mean_delta is not None
        else None
    )

    # Follow-through indicators: compare early 30% vs final 30% of frames
    n_rec = len(frame_records)
    cut = max(1, int(n_rec * 0.30))
    early_slice = frame_records[:cut]
    late_slice = frame_records[-cut:]

    early_wrist = [r["wrist_elevation_norm"] for r in early_slice if r["wrist_elevation_norm"] is not None]
    late_wrist = [r["wrist_elevation_norm"] for r in late_slice if r["wrist_elevation_norm"] is not None]
    wrist_delta = (
        round(float(np.mean(late_wrist) - np.mean(early_wrist)), 4)
        if early_wrist and late_wrist
        else None
    )

    late_elbows = [
        val
        for r in late_slice
        for val in (r["left_elbow_angle"], r["right_elbow_angle"])
        if val is not None
    ]
    ft_avg_elbow = round(float(np.mean(late_elbows)), 2) if late_elbows else None

    movement_indicators = {
        "mean_frame_angle_delta_deg": mean_delta,
        "movement_smoothness_index_0_100": consistency_score,
        "follow_through_wrist_elevation_delta": wrist_delta,
        "follow_through_avg_elbow_angle_deg": ft_avg_elbow,
    }

    observations = _generate_descriptive_observations(
        detection_rate_pct, joint_summary, alignment_balance, movement_indicators
    )

    artifacts = {}
    if save_artifacts:
        _plot_pose_angles(frame_records, angles_chart_path, vpath.name)
        _save_keyframes_strip(annotated_rgb_buffer, keyframes_path, vpath.name)
        artifacts = {
            "annotated_video_path": str(overlay_video_path),
            "angles_chart_path": str(angles_chart_path),
            "keyframes_image_path": str(keyframes_path),
            "json_summary_path": str(json_summary_path),
        }

    result = {
        "video_name": vpath.name,
        "video_path": str(vpath),
        "video_metadata": {
            "total_frames": total_frames,
            "analyzed_frames": analyzed_frames,
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "duration_sec": round(total_frames / fps, 2) if fps > 0 else 0.0,
        },
        "pose_detection": {
            "detected_frames": detected_frames,
            "analyzed_frames": analyzed_frames,
            "detection_rate_pct": detection_rate_pct,
            "landmarks_tracked": list(TARGET_LANDMARKS.keys()),
        },
        "joint_angles": joint_summary,
        "alignment_and_balance": alignment_balance,
        "movement_indicators": movement_indicators,
        "descriptive_observations": observations,
        "artifacts": artifacts,
        "frame_by_frame": frame_records,
    }

    if save_artifacts:
        json_summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 7: Run MediaPipe Pose biomechanical analysis on a cricket batting video."
    )
    parser.add_argument("--video", type=str, required=True, help="Path to cricket video file.")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory.")
    args = parser.parse_args()

    result = analyze_video_pose(args.video, output_dir=args.output_dir, save_artifacts=True)

    print("\n--- Phase 7: MediaPipe Pose Analysis Summary ---")
    print(f"Video:              {result['video_name']}")
    print(
        f"Pose Detection:     {result['pose_detection']['detected_frames']}/"
        f"{result['pose_detection']['analyzed_frames']} frames "
        f"({result['pose_detection']['detection_rate_pct']:.1f}%)"
    )

    print("\n--- Joint Angle Averages (deg) ---")
    for joint, stats in result["joint_angles"].items():
        print(
            f"  {joint:<18} | mean: {str(stats['mean']):>6} | "
            f"min: {str(stats['min']):>6} | max: {str(stats['max']):>6} | samples: {stats['samples']}"
        )

    ab = result["alignment_and_balance"]
    mv = result["movement_indicators"]
    print("\n--- Alignment, Balance & Movement Indicators ---")
    print(f"  Avg Abs Shoulder Tilt:        {ab['avg_abs_shoulder_tilt_deg']} deg")
    print(f"  Avg Abs Hip Tilt:             {ab['avg_abs_hip_tilt_deg']} deg")
    print(f"  Avg Balance Offset Ratio:     {ab['avg_balance_offset_ratio']}")
    print(f"  Mean Angle Delta / Frame:     {mv['mean_frame_angle_delta_deg']} deg")
    print(f"  Movement Smoothness (0-100):  {mv['movement_smoothness_index_0_100']}")
    print(f"  Follow-Through Wrist Delta:   {mv['follow_through_wrist_elevation_delta']}")
    print(f"  Follow-Through Elbow Avg:     {mv['follow_through_avg_elbow_angle_deg']} deg")

    print("\n--- Descriptive Observations ---")
    for obs in result["descriptive_observations"]:
        print(f"  * {obs}")

    print("\n--- Saved Artifacts ---")
    for key, path in result["artifacts"].items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
