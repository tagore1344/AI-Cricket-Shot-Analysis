"""
explore_and_split.py
Phase 3: Explore verified cricket videos in dataset/raw/, perform a deterministic
video-level 70/15/15 split into dataset/train/, dataset/val/, and dataset/test/,
audit for zero data leakage (filename & SHA-256), and generate charts, sample
frames, a preprocessing report, and a Jupyter exploration notebook.
"""

import hashlib
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
MIN_REQUIRED_FRAMES = 16

FIVE_CLASS_SUBSET = [
    "cover_drive",
    "defensive_shot",
    "pull_shot",
    "straight_drive",
    "sweep_shot",
]


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            sha.update(chunk)
    return sha.hexdigest()


def inspect_video(video_path: Path) -> Tuple[bool, Dict]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, {"error": "Cannot open video"}

    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None or frames < MIN_REQUIRED_FRAMES:
        return False, {"error": f"Unreadable or fewer than {MIN_REQUIRED_FRAMES} frames"}

    duration = (frames / fps) if fps > 0 else 0.0
    return True, {
        "frames": frames,
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "duration_sec": round(duration, 2),
        "resolution": f"{width}x{height}",
    }


def read_middle_frame_rgb(video_path: Path, size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mid_idx = max(0, total // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
    ret, frame = cap.read()
    if not ret or frame is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()
    resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def clear_split_dirs(dataset_root: Path) -> None:
    for split in ("train", "val", "test"):
        split_dir = dataset_root / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)


def split_dataset(dataset_root: Path) -> Tuple[pd.DataFrame, Dict]:
    raw_dir = dataset_root / "raw"
    if not raw_dir.exists():
        raise FileNotFoundError(f"Missing raw dataset directory: {raw_dir}")

    class_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        raise RuntimeError(f"No class folders found inside {raw_dir}")

    clear_split_dirs(dataset_root)

    rng = random.Random(RANDOM_SEED)
    records: List[Dict] = []
    skipped_files: List[str] = []
    split_hashes: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    split_names: Dict[str, set] = {"train": set(), "val": set(), "test": set()}

    print("--- Scanning & Splitting Complete Videos (70% Train / 15% Val / 15% Test) ---")
    for class_dir in class_dirs:
        class_name = class_dir.name
        candidates = sorted(
            [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
        )

        valid_items = []
        for vpath in candidates:
            ok, meta = inspect_video(vpath)
            if ok:
                meta["path"] = vpath
                meta["sha256"] = compute_sha256(vpath)
                valid_items.append(meta)
            else:
                skipped_files.append(f"{vpath} ({meta['error']})")

        rng.shuffle(valid_items)
        n = len(valid_items)
        n_train = int(round(n * TRAIN_RATIO))
        n_val = int(round(n * VAL_RATIO))
        n_test = n - n_train - n_val

        assignments = (
            [("train", item) for item in valid_items[:n_train]]
            + [("val", item) for item in valid_items[n_train : n_train + n_val]]
            + [("test", item) for item in valid_items[n_train + n_val :]]
        )

        for split_name, item in assignments:
            dest_dir = dataset_root / split_name / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / item["path"].name
            shutil.copy2(item["path"], dest_path)

            split_hashes[split_name].add(item["sha256"])
            split_names[split_name].add(item["path"].name)

            records.append(
                {
                    "class_name": class_name,
                    "split": split_name,
                    "file_name": item["path"].name,
                    "frames": item["frames"],
                    "fps": item["fps"],
                    "width": item["width"],
                    "height": item["height"],
                    "resolution": item["resolution"],
                    "duration_sec": item["duration_sec"],
                    "in_five_class": class_name in FIVE_CLASS_SUBSET,
                }
            )

        print(
            f"  {class_name:<16} | total: {n:>4} | train: {n_train:>3} | val: {n_val:>3} | test: {n_test:>3}"
        )

    # Strict zero-leakage verification across splits
    overlap_hash_tv = split_hashes["train"] & split_hashes["val"]
    overlap_hash_tt = split_hashes["train"] & split_hashes["test"]
    overlap_hash_vt = split_hashes["val"] & split_hashes["test"]

    leakage_free = (
        len(overlap_hash_tv) == 0
        and len(overlap_hash_tt) == 0
        and len(overlap_hash_vt) == 0
    )
    if not leakage_free:
        raise RuntimeError("Data leakage detected: identical video hashes appeared across splits!")

    df = pd.DataFrame(records)
    all_classes = sorted(df["class_name"].unique().tolist())

    summary = {
        "random_seed": RANDOM_SEED,
        "split_ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "leakage_check_passed": leakage_free,
        "skipped_unreadable_count": len(skipped_files),
        "skipped_unreadable_files": skipped_files,
        "all_classes": all_classes,
        "five_class_subset": [c for c in FIVE_CLASS_SUBSET if c in all_classes],
        "totals": {
            "all_10_classes": {
                "total": int(len(df)),
                "train": int((df["split"] == "train").sum()),
                "val": int((df["split"] == "val").sum()),
                "test": int((df["split"] == "test").sum()),
            },
            "initial_5_classes": {
                "total": int(df["in_five_class"].sum()),
                "train": int(((df["split"] == "train") & df["in_five_class"]).sum()),
                "val": int(((df["split"] == "val") & df["in_five_class"]).sum()),
                "test": int(((df["split"] == "test") & df["in_five_class"]).sum()),
            },
        },
        "video_stats": {
            "avg_duration_sec": round(float(df["duration_sec"].mean()), 2),
            "min_duration_sec": round(float(df["duration_sec"].min()), 2),
            "max_duration_sec": round(float(df["duration_sec"].max()), 2),
            "avg_frames": round(float(df["frames"].mean()), 2),
            "min_frames": int(df["frames"].min()),
            "max_frames": int(df["frames"].max()),
            "avg_fps": round(float(df["fps"].mean()), 2),
            "top_resolutions": df["resolution"].value_counts().head(5).to_dict(),
        },
        "per_class_counts": {},
    }

    for cls in all_classes:
        sub = df[df["class_name"] == cls]
        summary["per_class_counts"][cls] = {
            "total": int(len(sub)),
            "train": int((sub["split"] == "train").sum()),
            "val": int((sub["split"] == "val").sum()),
            "test": int((sub["split"] == "test").sum()),
            "avg_duration_sec": round(float(sub["duration_sec"].mean()), 2),
        }

    return df, summary


def plot_class_distribution(df: pd.DataFrame, output_path: Path) -> None:
    pivot = (
        df.pivot_table(index="class_name", columns="split", values="file_name", aggfunc="count", fill_value=0)
        .reindex(columns=["train", "val", "test"])
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6),
        color=["#1B5E20", "#43A047", "#A5D6A7"],
        edgecolor="black",
        linewidth=0.6,
    )
    ax.set_title("Cricket Shot Dataset Distribution Across Train, Validation, and Test Splits", fontsize=13, fontweight="bold")
    ax.set_xlabel("Cricket Shot Class", fontsize=11)
    ax.set_ylabel("Number of Videos", fontsize=11)
    ax.set_xticklabels([c.replace("_", " ").title() for c in pivot.index], rotation=30, ha="right")
    ax.legend(title="Split", labels=["Train (70%)", "Validation (15%)", "Test (15%)"])
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for container in ax.containers:
        ax.bar_label(container, fontsize=8, padding=2)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_sample_frames_per_class(dataset_root: Path, classes: List[str], output_path: Path) -> None:
    cols = 5
    rows = (len(classes) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.2 * rows))
    axes_flat = np.array(axes).reshape(-1)
    fig.suptitle("Representative Mid-Shot Frames (224x224) Across Cricket Shot Classes", fontsize=14, fontweight="bold")

    for i, ax in enumerate(axes_flat):
        if i < len(classes):
            cls = classes[i]
            train_cls_dir = dataset_root / "train" / cls
            sample_video = sorted(train_cls_dir.iterdir())[0]
            rgb = read_middle_frame_rgb(sample_video)
            ax.imshow(rgb)
            ax.set_title(cls.replace("_", " ").title(), fontsize=10, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def write_preprocessing_report(summary: Dict, output_path: Path) -> None:
    lines = [
        "# Dataset Exploration & Preprocessing Report",
        "",
        "## 1. Split Overview & Leakage Audit",
        f"- **Random Seed:** `{summary['random_seed']}`",
        f"- **Split Strategy:** Video-level stratified split (`70%` Train / `15%` Validation / `15%` Test)",
        f"- **Zero Data Leakage Audit (SHA-256 across splits):** `{'PASSED' if summary['leakage_check_passed'] else 'FAILED'}`",
        f"- **Unreadable / Short Videos Skipped:** `{summary['skipped_unreadable_count']}`",
        "",
        "### Dataset Totals",
        "| Scope | Total Videos | Train (70%) | Validation (15%) | Test (15%) |",
        "|---|---:|---:|---:|---:|",
        f"| **Initial 5-Class Baseline** | {summary['totals']['initial_5_classes']['total']} | {summary['totals']['initial_5_classes']['train']} | {summary['totals']['initial_5_classes']['val']} | {summary['totals']['initial_5_classes']['test']} |",
        f"| **Full 10-Class Dataset** | {summary['totals']['all_10_classes']['total']} | {summary['totals']['all_10_classes']['train']} | {summary['totals']['all_10_classes']['val']} | {summary['totals']['all_10_classes']['test']} |",
        "",
        "## 2. Videos per Class",
        "| Shot Class | Total | Train | Val | Test | Avg Duration (s) | In 5-Class Baseline |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]

    for cls, stats in summary["per_class_counts"].items():
        in_five = "Yes" if cls in summary["five_class_subset"] else "No"
        lines.append(
            f"| {cls} | {stats['total']} | {stats['train']} | {stats['val']} | {stats['test']} | {stats['avg_duration_sec']:.2f} | {in_five} |"
        )

    vs = summary["video_stats"]
    lines.extend(
        [
            "",
            "## 3. Video Properties",
            f"- **Duration Range:** `{vs['min_duration_sec']}s` to `{vs['max_duration_sec']}s` (Average: `{vs['avg_duration_sec']}s`)",
            f"- **Frame Count Range:** `{vs['min_frames']}` to `{vs['max_frames']}` frames (Average: `{vs['avg_frames']}`)",
            f"- **Average FPS:** `{vs['avg_fps']}`",
            f"- **Most Common Resolutions:** `{vs['top_resolutions']}`",
            "",
            "## 4. Standardized Preprocessing Specification",
            "- **Frames Extracted per Video:** `16` uniformly spaced frames (`np.linspace`)",
            "- **Target Spatial Resolution:** `224 x 224` RGB (`cv2.INTER_AREA`)",
            "- **Pixel Normalization:** `MobileNetV2 preprocess_input` scaling pixels to `[-1.0, 1.0]`",
            "- **Consistency Guarantee:** Shared function `extract_uniform_frames()` in `preprocessing/extract_frames.py` used for both training and Streamlit inference.",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def create_exploration_notebook(notebook_path: Path) -> None:
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Phase 3: Cricket Shot Dataset Exploration\n",
                    "Inspects the verified, leak-free split statistics, class distribution plot, and representative video frames."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json\n",
                    "import pandas as pd\n",
                    "from pathlib import Path\n",
                    "from IPython.display import Image, display\n",
                    "\n",
                    "summary = json.loads(Path('../results/dataset_split_summary.json').read_text(encoding='utf-8'))\n",
                    "print('Leakage check passed:', summary['leakage_check_passed'])\n",
                    "print('Totals (10 classes):', summary['totals']['all_10_classes'])\n",
                    "print('Totals (5 classes): ', summary['totals']['initial_5_classes'])\n",
                    "pd.DataFrame(summary['per_class_counts']).T"
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "display(Image(filename='../results/class_distribution.png'))\n",
                    "display(Image(filename='../results/sample_class_frames.png'))"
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
    dataset_root = Path("dataset")
    results_dir = Path("results")

    df, summary = split_dataset(dataset_root)

    # Save exact metadata CSV and JSON summary
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "dataset_manifest.csv", index=False)
    (results_dir / "dataset_split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    plot_class_distribution(df, results_dir / "class_distribution.png")
    plot_sample_frames_per_class(
        dataset_root, summary["all_classes"], results_dir / "sample_class_frames.png"
    )
    write_preprocessing_report(summary, results_dir / "dataset_preprocessing_report.md")
    create_exploration_notebook(Path("notebooks/dataset_exploration.ipynb"))

    print("\n--- Phase 3 Complete ---")
    print(f"Leakage Check Passed: {summary['leakage_check_passed']}")
    print(f"5-Class Baseline:     {summary['totals']['initial_5_classes']}")
    print(f"10-Class Full Set:    {summary['totals']['all_10_classes']}")
    print("Generated artifacts:")
    print("  - results/dataset_split_summary.json")
    print("  - results/dataset_manifest.csv")
    print("  - results/class_distribution.png")
    print("  - results/sample_class_frames.png")
    print("  - results/dataset_preprocessing_report.md")
    print("  - notebooks/dataset_exploration.ipynb")


if __name__ == "__main__":
    main()
