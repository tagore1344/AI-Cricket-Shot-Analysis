"""
extract_features.py
Phase 4: Build and save the pretrained MobileNetV2 CNN feature extractor,
extract (16, 1280) temporal feature sequences for train/val/test videos using
the exact Phase 1 preprocessing pipeline, and verify saved artifacts.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tqdm import tqdm

# Ensure project root is on sys.path so `preprocessing.extract_frames` imports cleanly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.extract_frames import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    SEQUENCE_LENGTH,
    SUPPORTED_EXTENSIONS,
    extract_uniform_frames,
)

FIVE_CLASS_LIST = [
    "cover_drive",
    "defensive_shot",
    "pull_shot",
    "straight_drive",
    "sweep_shot",
]

TEN_CLASS_LIST = [
    "cover_drive",
    "defensive_shot",
    "flick_shot",
    "hook_shot",
    "late_cut",
    "lofted_drive",
    "pull_shot",
    "square_cut",
    "straight_drive",
    "sweep_shot",
]


def build_and_save_feature_extractor(save_path: Path) -> tf.keras.Model:
    """
    Build frozen MobileNetV2 (ImageNet weights, no top layer, global average pooling)
    producing a 1280-dimensional feature vector per 224x224 frame.
    """
    feature_extractor = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3),
    )
    feature_extractor.trainable = False

    save_path.parent.mkdir(parents=True, exist_ok=True)
    feature_extractor.save(str(save_path))
    print(f"[INFO] Saved MobileNetV2 feature extractor to: {save_path}")

    # Verify reload and output shape immediately
    reloaded = tf.keras.models.load_model(str(save_path))
    dummy_batch = np.zeros((SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.float32)
    dummy_out = reloaded.predict(dummy_batch, batch_size=SEQUENCE_LENGTH, verbose=0)
    expected_shape = (SEQUENCE_LENGTH, 1280)
    if tuple(dummy_out.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected feature extractor output shape {dummy_out.shape}; expected {expected_shape}"
        )
    print(f"[INFO] Verified reloaded extractor output shape: {dummy_out.shape}")
    return reloaded


def extract_video_features(
    video_path: Path,
    feature_extractor: tf.keras.Model,
    horizontal_flip: bool = False,
) -> np.ndarray:
    """Extract 16 uniform preprocessed frames and convert to (16, 1280) CNN features."""
    processed_frames, _ = extract_uniform_frames(
        str(video_path),
        num_frames=SEQUENCE_LENGTH,
        img_size=(IMAGE_WIDTH, IMAGE_HEIGHT),
        apply_mobilenet_preprocess=True,
    )
    if horizontal_flip:
        # Flip width axis (axis=2) to mirror left/right-handed batting perspectives
        processed_frames = np.flip(processed_frames, axis=2).copy()

    features = feature_extractor.predict(
        processed_frames, batch_size=SEQUENCE_LENGTH, verbose=0
    )
    return features.astype(np.float32)


def process_split(
    split_dir: Path,
    class_names: List[str],
    feature_extractor: tf.keras.Model,
    augment_flip: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Extract feature sequences for all videos in one split (train, val, or test)."""
    video_jobs: List[Tuple[Path, int]] = []
    for class_idx, class_name in enumerate(class_names):
        class_dir = split_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        videos = sorted(
            [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
        )
        for vpath in videos:
            video_jobs.append((vpath, class_idx))

    features_list: List[np.ndarray] = []
    labels_list: List[int] = []
    video_names: List[str] = []
    failed_videos: List[str] = []

    desc = f"Extracting {split_dir.name:<5}"
    for vpath, class_idx in tqdm(video_jobs, desc=desc, unit="video"):
        try:
            seq_feat = extract_video_features(vpath, feature_extractor, horizontal_flip=False)
            features_list.append(seq_feat)
            labels_list.append(class_idx)
            video_names.append(vpath.name)

            if augment_flip:
                flipped_feat = extract_video_features(vpath, feature_extractor, horizontal_flip=True)
                features_list.append(flipped_feat)
                labels_list.append(class_idx)
                video_names.append(f"{vpath.stem}_hflip{vpath.suffix}")
        except Exception as exc:
            failed_videos.append(f"{vpath}: {exc}")

    X = np.stack(features_list, axis=0).astype(np.float32)
    y = np.array(labels_list, dtype=np.int32)
    return X, y, video_names, failed_videos


def create_preprocessing_notebook(notebook_path: Path, num_classes: int) -> None:
    """Generate notebooks/preprocessing.ipynb for inspecting extracted CNN features."""
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# Phase 4: MobileNetV2 Feature Extraction Verification ({num_classes}-Class)\n",
                    "Inspects the saved MobileNetV2 extractor, extracted `.npy` feature tensors, and class label ordering."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json\n",
                    "import numpy as np\n",
                    "from pathlib import Path\n",
                    "\n",
                    f"feat_dir = Path('../dataset/features_{num_classes}class')\n",
                    "labels = json.loads((feat_dir / 'class_labels.json').read_text(encoding='utf-8'))\n",
                    "print('Classes:', labels['classes'])\n",
                    "\n",
                    "for split in ['train', 'val', 'test']:\n",
                    "    X = np.load(feat_dir / f'X_{split}.npy')\n",
                    "    y = np.load(feat_dir / f'y_{split}.npy')\n",
                    "    print(f'{split:<5} | X: {X.shape} ({X.dtype}) | y: {y.shape} | NaNs: {np.isnan(X).sum()}')"
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    notebook_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4: Extract MobileNetV2 (16, 1280) feature sequences for cricket shot videos."
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        choices=[5, 10],
        default=5,
        help="5 for initial 5-class baseline, or 10 for full dataset (default: 5).",
    )
    parser.add_argument(
        "--augment-train-flip",
        action="store_true",
        help="Optionally add horizontally flipped copies of training videos only (never val/test).",
    )
    args = parser.parse_args()

    class_names = sorted(FIVE_CLASS_LIST if args.num_classes == 5 else TEN_CLASS_LIST)
    dataset_root = PROJECT_ROOT / "dataset"
    output_dir = dataset_root / f"features_{args.num_classes}class"
    output_dir.mkdir(parents=True, exist_ok=True)

    models_dir = PROJECT_ROOT / "models"
    extractor_path = models_dir / "feature_extractor.keras"

    start_time = time.time()
    feature_extractor = build_and_save_feature_extractor(extractor_path)

    split_stats: Dict[str, Dict] = {}
    all_failures: List[str] = []

    for split_name in ("train", "val", "test"):
        use_flip = args.augment_train_flip and (split_name == "train")
        X, y, video_names, failed = process_split(
            split_dir=dataset_root / split_name,
            class_names=class_names,
            feature_extractor=feature_extractor,
            augment_flip=use_flip,
        )
        all_failures.extend(failed)

        # Sanity check: ensure no NaN or Inf values exist
        if not np.isfinite(X).all():
            raise RuntimeError(f"Non-finite values detected in {split_name} features!")

        np.save(output_dir / f"X_{split_name}.npy", X)
        np.save(output_dir / f"y_{split_name}.npy", y)

        unique, counts = np.unique(y, return_counts=True)
        class_counts = {class_names[int(k)]: int(v) for k, v in zip(unique, counts)}

        split_stats[split_name] = {
            "X_shape": list(X.shape),
            "y_shape": list(y.shape),
            "dtype": str(X.dtype),
            "mean": round(float(X.mean()), 4),
            "std": round(float(X.std()), 4),
            "augmented_flip": use_flip,
            "class_counts": class_counts,
            "failed_count": len(failed),
        }

    # Save identical class ordering in both feature dir and models/
    label_payload = {
        "num_classes": len(class_names),
        "classes": class_names,
        "class_to_index": {name: idx for idx, name in enumerate(class_names)},
        "index_to_class": {str(idx): name for idx, name in enumerate(class_names)},
        "sequence_length": SEQUENCE_LENGTH,
        "image_size": [IMAGE_WIDTH, IMAGE_HEIGHT],
        "feature_dim": 1280,
        "backbone": "MobileNetV2 (imagenet, include_top=False, pooling=avg)",
    }

    (output_dir / "class_labels.json").write_text(json.dumps(label_payload, indent=2), encoding="utf-8")
    (models_dir / "class_labels.json").write_text(json.dumps(label_payload, indent=2), encoding="utf-8")

    elapsed_sec = round(time.time() - start_time, 1)
    summary = {
        "num_classes": len(class_names),
        "classes": class_names,
        "output_dir": str(output_dir),
        "feature_extractor_path": str(extractor_path),
        "elapsed_sec": elapsed_sec,
        "splits": split_stats,
        "failed_videos": all_failures,
    }

    summary_path = PROJECT_ROOT / "results" / f"feature_extraction_summary_{args.num_classes}class.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    create_preprocessing_notebook(PROJECT_ROOT / "notebooks" / "preprocessing.ipynb", args.num_classes)

    print("\n--- Phase 4 Complete ---")
    print(f"Elapsed Time: {elapsed_sec}s")
    for split_name, info in split_stats.items():
        print(
            f"  {split_name:<5} | X: {tuple(info['X_shape'])} | y: {tuple(info['y_shape'])} "
            f"| mean: {info['mean']:.4f} | std: {info['std']:.4f} | failed: {info['failed_count']}"
        )
    print(f"Saved extractor: {extractor_path}")
    print(f"Saved features:  {output_dir}")
    print(f"Saved summary:   {summary_path}")


if __name__ == "__main__":
    main()
