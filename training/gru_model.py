"""
gru_model.py
Phase 5: Modular GRU temporal classifier definition, configuration management,
and architecture dry-run verification for AI Cricket Shot Analysis.
"""

import argparse
import json
import tempfile
from pathlib import Path
from typing import Dict

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers, optimizers, regularizers

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_default_model_config(
    num_classes: int,
    sequence_length: int = 16,
    feature_dim: int = 1280,
) -> Dict:
    """Return the exact architecture and training hyperparameters for reproducibility."""
    return {
        "architecture": "MobileNetV2-CNN + Stacked-GRU",
        "num_classes": int(num_classes),
        "sequence_length": int(sequence_length),
        "feature_dim": int(feature_dim),
        "gru_units_1": 128,
        "gru_units_2": 64,
        "dense_units": 64,
        "input_dropout": 0.30,
        "gru_dropout": 0.30,
        "dense_dropout": 0.40,
        "l2_regularization": 1e-4,
        "learning_rate": 1e-3,
        "optimizer": "adam",
        "loss": "sparse_categorical_crossentropy",
    }


def build_gru_classifier(config: Dict) -> Model:
    """
    Build and compile the stacked GRU classifier for (sequence_length, feature_dim)
    CNN feature sequences.
    """
    l2_reg = regularizers.l2(config["l2_regularization"])

    inputs = layers.Input(
        shape=(config["sequence_length"], config["feature_dim"]),
        name="cnn_feature_sequence",
    )

    x = layers.LayerNormalization(name="sequence_layer_norm")(inputs)
    x = layers.Dropout(config["input_dropout"], name="input_dropout")(x)

    x = layers.GRU(
        units=config["gru_units_1"],
        return_sequences=True,
        dropout=0.20,
        kernel_regularizer=l2_reg,
        name="gru_temporal_1",
    )(x)
    x = layers.Dropout(config["gru_dropout"], name="gru_dropout_1")(x)

    x = layers.GRU(
        units=config["gru_units_2"],
        return_sequences=False,
        dropout=0.20,
        kernel_regularizer=l2_reg,
        name="gru_temporal_2",
    )(x)

    x = layers.Dense(
        units=config["dense_units"],
        activation="relu",
        kernel_regularizer=l2_reg,
        name="dense_representation",
    )(x)
    x = layers.Dropout(config["dense_dropout"], name="dense_dropout")(x)

    outputs = layers.Dense(
        units=config["num_classes"],
        activation="softmax",
        name="shot_probabilities",
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="CricketShot_GRU_Classifier")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=config["learning_rate"]),
        loss=config["loss"],
        metrics=["accuracy"],
    )
    return model


def save_model_config(config: Dict, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def verify_model_pipeline(num_classes: int = 5) -> None:
    """
    Verify GRU architecture on a real batch of extracted Phase 4 features:
    1. Build and print model summary.
    2. Save models/model_config.json.
    3. Verify forward pass output shape and Softmax sum == 1.0.
    4. Verify one backpropagation step (loss and gradient update).
    5. Verify .keras serialization save and reload round-trip.
    """
    feat_dir = PROJECT_ROOT / "dataset" / f"features_{num_classes}class"
    labels_path = feat_dir / "class_labels.json"
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Missing {labels_path}. Run Phase 4 feature extraction for {num_classes} classes first."
        )

    label_info = json.loads(labels_path.read_text(encoding="utf-8"))
    seq_len = int(label_info["sequence_length"])
    feat_dim = int(label_info["feature_dim"])
    actual_num_classes = int(label_info["num_classes"])

    config = get_default_model_config(
        num_classes=actual_num_classes,
        sequence_length=seq_len,
        feature_dim=feat_dim,
    )
    config["classes"] = label_info["classes"]

    model = build_gru_classifier(config)

    print("\n--- GRU Model Architecture Summary ---")
    model.summary()

    config_path = PROJECT_ROOT / "models" / "model_config.json"
    save_model_config(config, config_path)
    print(f"\n[INFO] Saved model configuration to: {config_path}")

    # Load a small real batch from Phase 4 features
    X_train = np.load(feat_dir / "X_train.npy")
    y_train = np.load(feat_dir / "y_train.npy")
    batch_x = X_train[:8]
    batch_y = y_train[:8]

    # 1. Forward pass check
    probs = model.predict(batch_x, verbose=0)
    expected_shape = (len(batch_x), actual_num_classes)
    if tuple(probs.shape) != expected_shape:
        raise RuntimeError(f"Expected output shape {expected_shape}, got {probs.shape}")

    row_sums = probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-5):
        raise RuntimeError(f"Softmax probabilities do not sum to 1.0: {row_sums}")

    # 2. Single backpropagation step check
    loss_val, acc_val = model.train_on_batch(batch_x, batch_y)
    if not np.isfinite(loss_val):
        raise RuntimeError(f"Non-finite training loss encountered: {loss_val}")

    # 3. Save & reload .keras round-trip check using a temporary file
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_model_path = Path(tmpdir) / "gru_roundtrip_test.keras"
        model.save(str(tmp_model_path))
        reloaded = tf.keras.models.load_model(str(tmp_model_path))
        reloaded_probs = reloaded.predict(batch_x, verbose=0)
        if not np.allclose(
            model.predict(batch_x, verbose=0), reloaded_probs, atol=1e-5
        ):
            raise RuntimeError("Reloaded model predictions diverged from original model!")

    print("\n--- Phase 5 Verification Passed ---")
    print(f"Input batch shape:          {batch_x.shape}")
    print(f"Output probabilities shape: {probs.shape}")
    print(f"Softmax sum check (min/max): {row_sums.min():.6f} / {row_sums.max():.6f}")
    print(f"1-step dry-run loss:        {float(loss_val):.4f}")
    print(f"Total parameters:           {model.count_params():,}")
    print("Keras save/reload check:    PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 5: Build and verify the GRU cricket shot classifier."
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        choices=[5, 10],
        default=5,
        help="Number of shot classes (default: 5).",
    )
    args = parser.parse_args()
    verify_model_pipeline(num_classes=args.num_classes)


if __name__ == "__main__":
    main()
