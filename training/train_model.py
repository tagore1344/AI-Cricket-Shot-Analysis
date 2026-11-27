"""
train_model.py
Phase 6 (Part A): Train the stacked GRU cricket shot classifier on MobileNetV2
feature sequences with Adam, Sparse Categorical Cross-Entropy, EarlyStopping,
ReduceLROnPlateau, and ModelCheckpoint. Saves the best model, configuration,
class labels, training history JSON, accuracy/loss graphs, and model_training.ipynb.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.gru_model import (
    build_gru_classifier,
    get_default_model_config,
    save_model_config,
)


def plot_training_curves(history_dict: Dict, results_dir: Path, tag: str) -> None:
    """Save separate accuracy, loss, and combined training/validation curves."""
    results_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history_dict["loss"]) + 1))

    # 1. Accuracy Graph
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history_dict["accuracy"], label="Training Accuracy", color="#1B5E20", linewidth=2)
    ax.plot(epochs, history_dict["val_accuracy"], label="Validation Accuracy", color="#E65100", linewidth=2, linestyle="--")
    ax.set_title(f"Training vs Validation Accuracy ({tag})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(results_dir / "accuracy_curves.png", dpi=200)
    plt.savefig(results_dir / f"accuracy_curves_{tag}.png", dpi=200)
    plt.close(fig)

    # 2. Loss Graph
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history_dict["loss"], label="Training Loss", color="#0D47A1", linewidth=2)
    ax.plot(epochs, history_dict["val_loss"], label="Validation Loss", color="#C62828", linewidth=2, linestyle="--")
    ax.set_title(f"Training vs Validation Loss ({tag})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Sparse Categorical Cross-Entropy Loss", fontsize=11)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(results_dir / "loss_curves.png", dpi=200)
    plt.savefig(results_dir / f"loss_curves_{tag}.png", dpi=200)
    plt.close(fig)

    # 3. Combined 2-Panel Graph
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(epochs, history_dict["accuracy"], label="Train Acc", color="#1B5E20", linewidth=2)
    axes[0].plot(epochs, history_dict["val_accuracy"], label="Val Acc", color="#E65100", linewidth=2, linestyle="--")
    axes[0].set_title(f"Accuracy ({tag})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(epochs, history_dict["loss"], label="Train Loss", color="#0D47A1", linewidth=2)
    axes[1].plot(epochs, history_dict["val_loss"], label="Val Loss", color="#C62828", linewidth=2, linestyle="--")
    axes[1].set_title(f"Loss ({tag})", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(f"CNN-GRU Cricket Shot Model Training History ({tag})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(results_dir / "training_history_combined.png", dpi=200)
    plt.savefig(results_dir / f"training_history_combined_{tag}.png", dpi=200)
    plt.close(fig)


def create_training_notebook(notebook_path: Path, num_classes: int) -> None:
    """Create notebooks/model_training.ipynb for inspection or Google Colab GPU reruns."""
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# Phase 6: CNN-GRU Cricket Shot Model Training & Evaluation ({num_classes}-Class)\n",
                    "Run locally in VS Code or upload `dataset/features_*class/` to Google Colab GPU for fast retraining."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json\n",
                    "from pathlib import Path\n",
                    "from IPython.display import Image, display\n",
                    "\n",
                    "history = json.loads(Path('../results/training_history.json').read_text(encoding='utf-8'))\n",
                    "metrics = json.loads(Path('../results/evaluation_metrics.json').read_text(encoding='utf-8'))\n",
                    "print('Best Val Accuracy:', round(max(history['val_accuracy']) * 100, 2), '%')\n",
                    "print('Test Accuracy:    ', round(metrics['test_accuracy'] * 100, 2), '%')\n",
                    "print('Macro F1-Score:   ', round(metrics['macro_f1'] * 100, 2), '%')"
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "display(Image(filename='../results/training_history_combined.png'))\n",
                    "display(Image(filename='../results/confusion_matrix.png'))\n",
                    "display(Image(filename='../results/per_class_metrics.png'))"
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
    parser = argparse.ArgumentParser(description="Phase 6: Train the GRU cricket shot classifier.")
    parser.add_argument("--num-classes", type=int, choices=[5, 10], default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)

    tag = f"{args.num_classes}class"
    feat_dir = PROJECT_ROOT / "dataset" / f"features_{tag}"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    labels_path = feat_dir / "class_labels.json"
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Missing {labels_path}. Run `python preprocessing/extract_features.py --num-classes {args.num_classes}` first."
        )

    label_info = json.loads(labels_path.read_text(encoding="utf-8"))
    class_names = label_info["classes"]
    num_classes = len(class_names)

    # Load extracted feature sequences (train & val ONLY — test remains untouched!)
    X_train = np.load(feat_dir / "X_train.npy")
    y_train = np.load(feat_dir / "y_train.npy")
    X_val = np.load(feat_dir / "X_val.npy")
    y_val = np.load(feat_dir / "y_val.npy")

    print(f"--- Loaded {num_classes}-Class Features ---")
    print(f"Classes: {class_names}")
    print(f"Train:   X={X_train.shape}, y={y_train.shape}")
    print(f"Val:     X={X_val.shape}, y={y_val.shape}")

    # Compute balanced class weights to guard against minor class count differences
    classes_arr = np.arange(num_classes)
    weights = compute_class_weight(class_weight="balanced", classes=classes_arr, y=y_train)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes_arr, weights)}

    # Build model from shared Phase 5 definition
    config = get_default_model_config(
        num_classes=num_classes,
        sequence_length=int(X_train.shape[1]),
        feature_dim=int(X_train.shape[2]),
    )
    config["learning_rate"] = args.learning_rate
    config["batch_size"] = args.batch_size
    config["max_epochs"] = args.epochs
    config["seed"] = args.seed
    config["classes"] = class_names
    config["feature_dir"] = str(feat_dir.relative_to(PROJECT_ROOT))

    model = build_gru_classifier(config)

    active_model_path = models_dir / "cricket_shot_model.keras"
    tagged_model_path = models_dir / f"cricket_shot_model_{tag}.keras"

    callbacks = [
        ModelCheckpoint(
            filepath=str(active_model_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=12,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    print("\n--- Starting GRU Training ---")
    start_time = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )
    elapsed_sec = round(time.time() - start_time, 2)

    # Keep a tagged archive copy alongside the active model
    shutil.copy2(active_model_path, tagged_model_path)

    # Sync active class labels and model config
    (models_dir / "class_labels.json").write_text(json.dumps(label_info, indent=2), encoding="utf-8")

    history_dict = {
        k: [float(v) for v in vals] for k, vals in history.history.items()
    }
    best_epoch = int(np.argmin(history_dict["val_loss"])) + 1
    config["epochs_ran"] = len(history_dict["loss"])
    config["best_epoch"] = best_epoch
    config["best_val_loss"] = round(min(history_dict["val_loss"]), 4)
    config["best_val_accuracy"] = round(history_dict["val_accuracy"][best_epoch - 1], 4)
    config["training_time_sec"] = elapsed_sec

    save_model_config(config, models_dir / "model_config.json")
    save_model_config(config, models_dir / f"model_config_{tag}.json")

    (results_dir / "training_history.json").write_text(json.dumps(history_dict, indent=2), encoding="utf-8")
    (results_dir / f"training_history_{tag}.json").write_text(json.dumps(history_dict, indent=2), encoding="utf-8")

    plot_training_curves(history_dict, results_dir, tag)
    create_training_notebook(PROJECT_ROOT / "notebooks" / "model_training.ipynb", num_classes)

    print("\n--- Training Complete ---")
    print(f"Training Time:         {elapsed_sec}s")
    print(f"Epochs Completed:      {config['epochs_ran']} / {args.epochs}")
    print(f"Best Epoch (val_loss): {best_epoch}")
    print(f"Best Val Loss:         {config['best_val_loss']:.4f}")
    print(f"Best Val Accuracy:     {config['best_val_accuracy'] * 100:.2f}%")
    print(f"Saved Active Model:    {active_model_path}")
    print(f"Saved Tagged Model:    {tagged_model_path}")
    print("Saved Curves:          results/accuracy_curves.png, results/loss_curves.png, results/training_history_combined.png")


if __name__ == "__main__":
    main()
