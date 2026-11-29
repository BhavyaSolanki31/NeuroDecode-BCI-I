
"""
Om's EEG Preprocessing Pipeline

The dataset is already processed at 4-40 Hz.
This module performs training-only normalization
and prepares consistent model inputs.
"""

import json
import numpy as np

from pathlib import Path

from .config import (
    NUM_CHANNELS,
    NUM_SAMPLES,
    MODEL_DIR,
    NORMALIZATION_EPSILON,
)


# --------------------------------------------------
# 1. INPUT VALIDATION
# --------------------------------------------------

def validate_eeg(X, name="EEG data"):

    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 3:
        raise ValueError(
            f"{name}: Expected (trials, channels, samples), "
            f"received {X.shape}"
        )

    if X.shape[1:] != (NUM_CHANNELS, NUM_SAMPLES):
        raise ValueError(
            f"{name}: Incorrect input shape {X.shape}"
        )

    if X.shape[0] == 0:
        raise ValueError(f"{name} is empty.")

    if not np.isfinite(X).all():
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )

    return X


# --------------------------------------------------
# 2. FIT NORMALIZATION ON TRAINING DATA ONLY
# --------------------------------------------------

def fit_normalization(X_train):

    X_train = validate_eeg(
        X_train,
        "Training data"
    )

    # Calculate one mean and standard deviation
    # for each EEG channel.
    #
    # Axes:
    # 0 = trials
    # 2 = time samples

    mean = np.mean(
        X_train,
        axis=(0, 2),
        dtype=np.float64
    )

    std = np.std(
        X_train,
        axis=(0, 2),
        dtype=np.float64
    )

    std = np.maximum(
        std,
        NORMALIZATION_EPSILON
    )

    stats = {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "channels": NUM_CHANNELS,
        "samples": NUM_SAMPLES,
        "method": "training_only_channelwise_zscore"
    }

    print("Normalization fitted using training data.")
    print("Mean shape:", stats["mean"].shape)
    print("Std shape:", stats["std"].shape)

    return stats


# --------------------------------------------------
# 3. APPLY NORMALIZATION
# --------------------------------------------------

def apply_normalization(X, stats, name="EEG data"):

    X = validate_eeg(X, name)

    mean = np.asarray(
        stats["mean"],
        dtype=np.float32
    )

    std = np.asarray(
        stats["std"],
        dtype=np.float32
    )

    if mean.shape != (NUM_CHANNELS,):
        raise ValueError("Invalid normalization mean.")

    if std.shape != (NUM_CHANNELS,):
        raise ValueError("Invalid normalization std.")

    if np.any(std <= 0):
        raise ValueError("Invalid normalization std values.")

    # Broadcast channel statistics over trials and time.
    X_normalized = (
        X - mean.reshape(1, NUM_CHANNELS, 1)
    ) / std.reshape(1, NUM_CHANNELS, 1)

    X_normalized = X_normalized.astype(np.float32)

    if not np.isfinite(X_normalized).all():
        raise ValueError(
            "Non-finite values after normalization."
        )

    return X_normalized


# --------------------------------------------------
# 4. SAVE NORMALIZATION PARAMETERS
# --------------------------------------------------

def save_normalization(stats):

    output_path = (
        MODEL_DIR / "normalization_stats.json"
    )

    serializable_stats = {
        "mean": stats["mean"].tolist(),
        "std": stats["std"].tolist(),
        "channels": stats["channels"],
        "samples": stats["samples"],
        "method": stats["method"]
    }

    with open(output_path, "w") as file:
        json.dump(
            serializable_stats,
            file,
            indent=4
        )

    print("Normalization parameters saved:")
    print(output_path)

    return output_path


# --------------------------------------------------
# 5. LOAD NORMALIZATION PARAMETERS
# --------------------------------------------------

def load_normalization(path=None):

    if path is None:
        path = MODEL_DIR / "normalization_stats.json"

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Normalization file not found: {path}"
        )

    with open(path, "r") as file:
        stats = json.load(file)

    stats["mean"] = np.asarray(
        stats["mean"],
        dtype=np.float32
    )

    stats["std"] = np.asarray(
        stats["std"],
        dtype=np.float32
    )

    return stats


# --------------------------------------------------
# 6. PREPARE TRAIN, VALIDATION AND TEST DATA
# --------------------------------------------------

def preprocess_splits(
    X_train,
    X_validation,
    X_test
):

    print("\nStarting EEG preprocessing...")

    # Fit statistics ONLY on training data.
    stats = fit_normalization(X_train)

    # Apply identical statistics to all splits.
    X_train_processed = apply_normalization(
        X_train,
        stats,
        "Training data"
    )

    X_validation_processed = apply_normalization(
        X_validation,
        stats,
        "Validation data"
    )

    X_test_processed = apply_normalization(
        X_test,
        stats,
        "Test data"
    )

    # Save parameters for future inference.
    save_normalization(stats)

    print("\nPREPROCESSING COMPLETED")

    print("Training:", X_train_processed.shape)
    print("Validation:", X_validation_processed.shape)
    print("Testing:", X_test_processed.shape)

    return (
        X_train_processed,
        X_validation_processed,
        X_test_processed,
        stats
    )


# --------------------------------------------------
# 7. BASIC TEST
# --------------------------------------------------

if __name__ == "__main__":

    # Small synthetic input for testing only.
    rng = np.random.default_rng(42)

    X_demo = rng.normal(
        size=(8, NUM_CHANNELS, NUM_SAMPLES)
    ).astype(np.float32)

    stats = fit_normalization(X_demo)

    X_result = apply_normalization(
        X_demo,
        stats,
        "Demo data"
    )

    print("\nPREPROCESSING MODULE TEST PASSED")
    print("Original shape:", X_demo.shape)
    print("Processed shape:", X_result.shape)
    print("Output dtype:", X_result.dtype)
    print("All values finite:", np.isfinite(X_result).all())
