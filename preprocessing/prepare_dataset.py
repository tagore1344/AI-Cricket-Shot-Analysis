import argparse
import hashlib
import json
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

CLASS_ALIASES = {
    "cover": "cover_drive",
    "cover_drive": "cover_drive",
    "coverdrive": "cover_drive",
    "defense": "defensive_shot",
    "defence": "defensive_shot",
    "defensive": "defensive_shot",
    "defensive_shot": "defensive_shot",
    "flick": "flick_shot",
    "flick_shot": "flick_shot",
    "hook": "hook_shot",
    "hook_shot": "hook_shot",
    "late_cut": "late_cut",
    "latecut": "late_cut",
    "lofted": "lofted_drive",
    "lofted_drive": "lofted_drive",
    "pull": "pull_shot",
    "pull_shot": "pull_shot",
    "square_cut": "square_cut",
    "squarecut": "square_cut",
    "straight": "straight_drive",
    "straight_drive": "straight_drive",
    "sweep": "sweep_shot",
    "sweep_shot": "sweep_shot",
}


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            sha.update(chunk)
    return sha.hexdigest()


def check_video_readable(video_path: Path) -> Tuple[bool, Dict[str, float]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, {"error": "Cannot open video"}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None or total_frames <= 0:
        return False, {"error": "Unreadable or empty frames"}

    duration = (total_frames / fps) if fps > 0 else 0.0
    return True, {
        "frames": total_frames,
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "duration_sec": round(duration, 2),
    }


def download_hf_dataset(download_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    download_dir.mkdir(parents=True, exist_ok=True)
    print("[INFO] Downloading cricketshot.tar.gz (~2.89 GB) from rokmr/cricket-shot...")
    archive_path = hf_hub_download(
        repo_id="rokmr/cricket-shot",
        filename="cricketshot.tar.gz",
        repo_type="dataset",
        local_dir=str(download_dir),
    )
    print(f"[INFO] Archive ready at: {archive_path}")
    return Path(archive_path)


def extract_archive(archive_path: Path, extract_dir: Path) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Extracting {archive_path.name} to {extract_dir} ...")
    with tarfile.open(archive_path, "r:gz") as tar:
        base = extract_dir.resolve()
        safe_members = [
            m for m in tar.getmembers()
            if str((extract_dir / m.name).resolve()).startswith(str(base))
        ]
        tar.extractall(path=extract_dir, members=safe_members)
    print("[INFO] Extraction complete.")
    return extract_dir


def organize_into_raw(source_dir: Path, raw_dir: Path) -> Dict[str, int]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes = set()
    stats = {"copied": 0, "duplicates_skipped": 0, "unmapped_skipped": 0}

    video_files = [
        p for p in source_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    print(f"[INFO] Found {len(video_files)} video files in {source_dir}")

    class_counters: Dict[str, int] = defaultdict(int)
    for video_path in sorted(video_files):
        parent_name = video_path.parent.name.strip().lower().replace(" ", "_")
        std_class = CLASS_ALIASES.get(parent_name)
        if std_class is None:
            stats["unmapped_skipped"] += 1
            continue

        file_hash = compute_sha256(video_path)
        if file_hash in seen_hashes:
            stats["duplicates_skipped"] += 1
            continue
        seen_hashes.add(file_hash)

        class_dir = raw_dir / std_class
        class_dir.mkdir(parents=True, exist_ok=True)

        class_counters[std_class] += 1
        dest_name = f"{std_class}_{class_counters[std_class]:04d}{video_path.suffix.lower()}"
        shutil.copy2(video_path, class_dir / dest_name)
        stats["copied"] += 1

    print(
        f"[INFO] Organized {stats['copied']} unique videos into {raw_dir} "
        f"(duplicates skipped: {stats['duplicates_skipped']}, "
        f"unmapped skipped: {stats['unmapped_skipped']})."
    )
    return stats


def verify_raw_dataset(raw_dir: Path, report_path: Path) -> Dict:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    class_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        raise RuntimeError(f"No class folders found in {raw_dir}.")

    seen_hashes: Dict[str, str] = {}
    summary: Dict[str, Dict] = {}
    corrupted_files: List[str] = []
    duplicate_files: List[Tuple[str, str]] = []
    total_valid = 0

    print("\n--- Verifying Videos with OpenCV ---")
    for class_dir in class_dirs:
        class_name = class_dir.name
        videos = sorted(
            [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
        )
        valid_count = 0
        durations = []
        frame_counts = []

        for vpath in videos:
            vhash = compute_sha256(vpath)
            if vhash in seen_hashes:
                duplicate_files.append((str(vpath), seen_hashes[vhash]))
            else:
                seen_hashes[vhash] = str(vpath)

            ok, meta = check_video_readable(vpath)
            if ok:
                valid_count += 1
                total_valid += 1
                durations.append(meta["duration_sec"])
                frame_counts.append(meta["frames"])
            else:
                corrupted_files.append(f"{vpath} ({meta.get('error', 'unknown')})")

        summary[class_name] = {
            "total_files": len(videos),
            "valid_videos": valid_count,
            "avg_duration_sec": round(sum(durations) / len(durations), 2) if durations else 0.0,
            "min_frames": min(frame_counts) if frame_counts else 0,
            "max_frames": max(frame_counts) if frame_counts else 0,
        }
        print(
            f"  {class_name:<16} | valid: {valid_count:>4}/{len(videos):<4} "
            f"| avg dur: {summary[class_name]['avg_duration_sec']:>5.2f}s "
            f"| frames: {summary[class_name]['min_frames']}-{summary[class_name]['max_frames']}"
        )

    report = {
        "raw_directory": str(raw_dir.resolve()),
        "num_classes": len(summary),
        "total_valid_videos": total_valid,
        "corrupted_count": len(corrupted_files),
        "duplicate_count": len(duplicate_files),
        "classes": summary,
        "corrupted_files": corrupted_files,
        "duplicate_files": duplicate_files,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n--- Verification Summary ---")
    print(f"Classes detected:    {report['num_classes']}")
    print(f"Total valid videos:  {report['total_valid_videos']}")
    print(f"Corrupted videos:    {report['corrupted_count']}")
    print(f"Exact duplicates:    {report['duplicate_count']}")
    print(f"Saved report to:     {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Download, organize, and verify the cricket shot dataset.")
    parser.add_argument("--download-hf", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--cleanup-downloads", action="store_true")
    args = parser.parse_args()

    raw_dir = Path("dataset/raw")
    download_dir = Path("dataset/downloads")
    extract_dir = download_dir / "extracted"
    report_path = Path("results/dataset_verification.json")

    if args.download_hf:
        archive_path = download_hf_dataset(download_dir)
        extract_archive(archive_path, extract_dir)
        organize_into_raw(extract_dir, raw_dir)
        if args.cleanup_downloads:
            shutil.rmtree(download_dir, ignore_errors=True)
            print("[INFO] Cleaned up temporary download files.")
    elif not args.verify_only:
        parser.error("Choose either --download-hf or --verify-only.")

    verify_raw_dataset(raw_dir, report_path)


if __name__ == "__main__":
    main()
