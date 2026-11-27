"""
evaluate_model.py
Phase 6 (Part B): Evaluate the trained GRU cricket shot model on the untouched
independent test dataset. Computes Accuracy, Top-2 Accuracy, Macro/Weighted
Precision, Recall, F1-score, per-class metrics, and Confusion Matrix.
Also runs a real single-video end-to-end inference check (OpenCV -> MobileNetV2 -> GRU).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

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


def plot_confusion_matrix(
    cm: np.ndarray, class_names: List[str], output_path: Path, tag: str
) -> None:
    """Plot confusion matrix heatmap with raw counts and row percentages."""
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    display_labels = [c.replace("_", " ").title() for c in class_names]
    fig_size = (8.5, 7) if len(class_names) <= 5 else (11.5, 9.5)
    fig, ax = plt.subplots(figsize=fig_size)

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Greens",
        xticklabels=display_labels,
        yticklabels=display_labels,
        linewidths=0.6,
        linecolor="#CCCCCC",
        cbar_kws={"label": "Number of Test Videos"},
        ax=ax,
    )
    ax.set_title(f"Independent Test Set Confusion Matrix ({tag})", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Shot", fontsize=11, fontweight="bold")
    ax.set_ylabel("Actual Shot", fontsize=11, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_per_class_metrics(
    per_class: Dict[str, Dict], output_path: Path, tag: str
) -> None:
    """Plot grouped bar chart for per-class Precision, Recall, and F1-score."""
    classes = list(per_class.keys())
    display_labels = [c.replace("_", " ").title() for c in classes]
    precision_vals = [per_class[c]["precision"] * 100.0 for c in classes]
    recall_vals = [per_class[c]["recall"] * 100.0 for c in classes]
    f1_vals = [per_class[c]["f1_score"] * 100.0 for c in classes]

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5 if len(classes) <= 5 else 13.5, 5.5))
    b1 = ax.bar(x - width, precision_vals, width, label="Precision", color="#1B5E20")
    b2 = ax.bar(x, recall_vals, width, label="Recall", color="#43A047")
    b3 = ax.bar(x + width, f1_vals, width, label="F1-Score", color="#FF8F00")

    ax.set_title(f"Per-Class Test Performance ({tag})", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(display_labels, rotation=25, ha="right")
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def run_end_to_end_video_smoke_test(
    class_names: List[str],
    extractor_path: Path,
    classifier_model: tf.keras.Model,
) -> Dict:
    """Verify full raw-video inference pipeline matches training preprocessing."""
    sample_class = class_names[0]
    test_class_dir = PROJECT_ROOT / "dataset" / "test" / sample_class
    candidates = sorted(
        [p for p in test_class_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    )
    if not candidates:
        return {"status": "skipped", "reason": f"No test videos found in {test_class_dir}"}

    sample_video = candidates[0]
    extractor = tf.keras.models.load_model(str(extractor_path))

    processed_frames, _ = extract_uniform_frames(
        str(sample_video),
        num_frames=SEQUENCE_LENGTH,
        img_size=(IMAGE_WIDTH, IMAGE_HEIGHT),
        apply_mobilenet_preprocess=True,
    )
    seq_features = extractor.predict(processed_frames, batch_size=SEQUENCE_LENGTH, verbose=0)
    probs = classifier_model.predict(np.expand_dims(seq_features, axis=0), verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    return {
        "status": "passed",
        "video": sample_video.name,
        "true_label": sample_class,
        "predicted_label": pred_class,
        "confidence": round(confidence, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6: Evaluate trained GRU model on test set.")
    parser.add_argument("--num-classes", type=int, choices=[5, 10], default=5)
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/cricket_shot_model.keras",
        help="Path to the trained .keras classifier model.",
    )
    args = parser.parse_args()

    tag = f"{args.num_classes}class"
    feat_dir = PROJECT_ROOT / "dataset" / f"features_{tag}"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    model_path = PROJECT_ROOT / args.model_path
    extractor_path = PROJECT_ROOT / "models" / "feature_extractor.keras"
    labels_path = feat_dir / "class_labels.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run train_model.py first.")

    label_info = json.loads(labels_path.read_text(encoding="utf-8"))
    class_names = label_info["classes"]

    X_test = np.load(feat_dir / "X_test.npy")
    y_test = np.load(feat_dir / "y_test.npy")

    print(f"--- Evaluating {model_path.name} on Independent Test Set ({len(y_test)} videos) ---")
    model = tf.keras.models.load_model(str(model_path))

    test_loss, _ = model.evaluate(X_test, y_test, verbose=0)
    y_probs = model.predict(X_test, batch_size=16, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    # Top-1 and Top-2 accuracy
    test_acc = float(accuracy_score(y_test, y_pred))
    top2_preds = np.argsort(y_probs, axis=1)[:, -2:]
    top2_acc = float(np.mean([y_test[i] in top2_preds[i] for i in range(len(y_test))]))

    # Macro & Weighted Precision, Recall, F1
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    # Per-class metrics
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_test, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0
    )
    per_class = {}
    for idx, cname in enumerate(class_names):
        per_class[cname] = {
            "precision": round(float(p_cls[idx]), 4),
            "recall": round(float(r_cls[idx]), 4),
            "f1_score": round(float(f1_cls[idx]), 4),
            "support": int(sup_cls[idx]),
        }

    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
    report_text = classification_report(
        y_test, y_pred, target_names=class_names, digits=4, zero_division=0
    )

    # Confidence calibration summary
    max_confs = np.max(y_probs, axis=1)
    correct_mask = y_pred == y_test
    avg_conf_correct = float(max_confs[correct_mask].mean()) if correct_mask.any() else 0.0
    avg_conf_wrong = float(max_confs[~correct_mask].mean()) if (~correct_mask).any() else 0.0

    # End-to-end raw video inference verification
    smoke_test = run_end_to_end_video_smoke_test(class_names, extractor_path, model)

    metrics_payload = {
        "tag": tag,
        "num_classes": len(class_names),
        "classes": class_names,
        "test_samples": int(len(y_test)),
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(test_acc, 4),
        "top2_accuracy": round(top2_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "avg_confidence_correct": round(avg_conf_correct, 4),
        "avg_confidence_incorrect": round(avg_conf_wrong, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "end_to_end_smoke_test": smoke_test,
    }

    (results_dir / "evaluation_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (results_dir / f"evaluation_metrics_{tag}.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (results_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    (results_dir / f"classification_report_{tag}.txt").write_text(report_text, encoding="utf-8")

    plot_confusion_matrix(cm, class_names, results_dir / "confusion_matrix.png", tag)
    plot_confusion_matrix(cm, class_names, results_dir / f"confusion_matrix_{tag}.png", tag)
    plot_per_class_metrics(per_class, results_dir / "per_class_metrics.png", tag)
    plot_per_class_metrics(per_class, results_dir / f"per_class_metrics_{tag}.png", tag)

    print("\n--- Independent Test Set Results ---")
    print(f"Test Samples:       {len(y_test)}")
    print(f"Test Loss:          {test_loss:.4f}")
    print(f"Test Accuracy:      {test_acc * 100:.2f}%")
    print(f"Top-2 Accuracy:     {top2_acc * 100:.2f}%")
    print(f"Macro Precision:    {macro_p * 100:.2f}%")
    print(f"Macro Recall:       {macro_r * 100:.2f}%")
    print(f"Macro F1-Score:     {macro_f1 * 100:.2f}%")
    print(f"Avg Conf (Correct): {avg_conf_correct * 100:.2f}%")
    print(f"Avg Conf (Wrong):   {avg_conf_wrong * 100:.2f}%")
    print("\n--- Classification Report ---")
    print(report_text)
    print("--- End-to-End Raw Video Inference Check ---")
    print(json.dumps(smoke_test, indent=2))
    print("\nSaved evaluation artifacts:")
    print("  - results/evaluation_metrics.json")
    print("  - results/classification_report.txt")
    print("  - results/confusion_matrix.png")
    print("  - results/per_class_metrics.png")


if __name__ == "__main__":
    main()
