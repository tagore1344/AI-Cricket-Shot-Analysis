import argparse
import os
from pathlib import Path
from typing import Dict, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

SEQUENCE_LENGTH = 16
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def get_video_metadata(video_path: str) -> Dict[str, float]:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported format '{path.suffix}'. Supported: {SUPPORTED_EXTENSIONS}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if total_frames <= 0:
        raise ValueError(f"Video contains no readable frames: {video_path}")

    duration_sec = (total_frames / fps) if fps > 0 else 0.0
    return {
        "file_name": path.name,
        "total_frames": total_frames,
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "duration_sec": round(duration_sec, 2),
    }


def extract_uniform_frames(
    video_path: str,
    num_frames: int = SEQUENCE_LENGTH,
    img_size: Tuple[int, int] = (IMAGE_WIDTH, IMAGE_HEIGHT),
    apply_mobilenet_preprocess: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    metadata = get_video_metadata(video_path)
    total_frames = metadata["total_frames"]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")

    frame_indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
    rgb_frames = []
    last_valid_frame = None

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret or frame is None:
            if last_valid_frame is not None:
                rgb_frames.append(last_valid_frame.copy())
                continue
            cap.release()
            raise RuntimeError(f"Could not read frame {idx} from {video_path}")

        resized = cv2.resize(frame, img_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        last_valid_frame = rgb
        rgb_frames.append(rgb)

    cap.release()
    rgb_array = np.array(rgb_frames, dtype=np.uint8)
    if apply_mobilenet_preprocess:
        processed_array = preprocess_input(rgb_array.astype(np.float32))
    else:
        processed_array = rgb_array.astype(np.float32) / 255.0

    return processed_array, rgb_array


def save_frame_grid(
    rgb_frames: np.ndarray,
    output_path: str = "results/sample_frames_preview.png",
    title: str = "Extracted 16 Uniform Frames (224x224)",
) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for i, ax in enumerate(axes.flat):
        if i < len(rgb_frames):
            ax.imshow(rgb_frames[i])
            ax.set_title(f"Frame {i + 1}", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def create_synthetic_test_video(output_path: str = "results/test_sample.mp4") -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, 30.0, (640, 360))
    for i in range(60):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        frame[:, :] = (34, 120, 34)
        cx = int(60 + (i / 59) * 520)
        cy = int(180 + 80 * np.sin(i * 0.15))
        cv2.circle(frame, (cx, cy), 25, (255, 255, 255), -1)
        cv2.putText(frame, f"Test Frame {i + 1}/60", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 16 uniform 224x224 frames from a cricket video.")
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--create-test-video", action="store_true")
    parser.add_argument("--output", type=str, default="results/sample_frames_preview.png")
    args = parser.parse_args()

    if args.create_test_video:
        video_path = create_synthetic_test_video()
        print(f"[INFO] Created synthetic test video at: {video_path}")
    elif args.video:
        video_path = args.video
    else:
        parser.error("Provide --video <path_to_video> or use --create-test-video.")

    metadata = get_video_metadata(video_path)
    print("\n--- Video Metadata ---")
    for key, value in metadata.items():
        print(f"{key}: {value}")

    processed_frames, rgb_frames = extract_uniform_frames(video_path)
    print("\n--- Extraction Result ---")
    print(f"RGB frames shape:       {rgb_frames.shape} | dtype: {rgb_frames.dtype}")
    print(f"Preprocessed shape:     {processed_frames.shape} | dtype: {processed_frames.dtype}")
    print(f"Preprocessed min / max: {processed_frames.min():.3f} / {processed_frames.max():.3f}")

    saved_path = save_frame_grid(
        rgb_frames,
        output_path=args.output,
        title=f"16 Uniform Frames: {metadata['file_name']}",
    )
    print(f"\n[SUCCESS] Saved 4x4 preview image to: {saved_path}")


if __name__ == "__main__":
    main()
