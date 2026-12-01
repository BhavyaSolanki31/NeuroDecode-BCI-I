
from pathlib import Path
import numpy as np
import pandas as pd

from src.om_implementation.config import (
    DATA_DIR,
    SPLIT_FILE,
    CLASS_NAMES,
    NUM_CHANNELS,
    NUM_SAMPLES,
    SAMPLE_RATE,
)

LABEL_MAP = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def validate_paths():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR}")

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"Split file not found: {SPLIT_FILE}")

    files = list(DATA_DIR.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No NPZ files found in: {DATA_DIR}")

    print(f"Dataset found: {len(files)} subject files")
    print("Paths validated successfully.")


def load_subject_split():
    df = pd.read_csv(SPLIT_FILE)

    required_columns = ["subject", "split"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing column in split CSV: {col}")

    df["subject"] = df["subject"].astype(str).str.strip()
    df["split"] = df["split"].astype(str).str.strip().str.lower()

    if df["subject"].duplicated().any():
        raise ValueError("Duplicate subjects found in split file.")

    valid_splits = {"train", "validation", "test"}
    invalid = set(df["split"]) - valid_splits

    if invalid:
        raise ValueError(f"Invalid split names: {invalid}")

    print("Subject splits loaded:")
    print(df["split"].value_counts())

    return df


def load_subject(subject):
    file_path = DATA_DIR / f"{subject}.npz"

    if not file_path.exists():
        raise FileNotFoundError(f"Subject file not found: {file_path}")

    data = np.load(file_path, allow_pickle=True)

    required_keys = ["X", "y", "sampling_rate", "channel_names"]
    for key in required_keys:
        if key not in data:
            raise ValueError(f"{subject}: missing key '{key}'")

    X = np.asarray(data["X"], dtype=np.float32)
    y_raw = np.asarray(data["y"])

    if X.ndim != 3:
        raise ValueError(f"{subject}: invalid X dimensions {X.shape}")

    if X.shape[1:] != (NUM_CHANNELS, NUM_SAMPLES):
        raise ValueError(
            f"{subject}: expected (*, {NUM_CHANNELS}, {NUM_SAMPLES}), "
            f"got {X.shape}"
        )

    if len(X) != len(y_raw):
        raise ValueError(f"{subject}: X and y length mismatch")

    if not np.isclose(float(data["sampling_rate"]), SAMPLE_RATE):
        raise ValueError(f"{subject}: incorrect sampling rate")

    if len(data["channel_names"]) != NUM_CHANNELS:
        raise ValueError(f"{subject}: incorrect channel count")

    if not np.isfinite(X).all():
        raise ValueError(f"{subject}: EEG contains NaN or Inf")

    y = []
    for label in y_raw:
        label = str(label).strip()
        if label not in LABEL_MAP:
            raise ValueError(f"{subject}: unknown label '{label}'")
        y.append(LABEL_MAP[label])

    y = np.asarray(y, dtype=np.int64)

    return X, y


def load_split(split_name):
    split_name = split_name.lower()

    if split_name not in {"train", "validation", "test"}:
        raise ValueError(f"Invalid split: {split_name}")

    df = load_subject_split()
    subjects = df.loc[df["split"] == split_name, "subject"].tolist()

    if not subjects:
        raise ValueError(f"No subjects found for split: {split_name}")

    X_list = []
    y_list = []

    for subject in subjects:
        X_subject, y_subject = load_subject(subject)
        X_list.append(X_subject)
        y_list.append(y_subject)

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    print(f"\n{split_name.upper()} loaded")
    print(f"Subjects: {len(subjects)}")
    print(f"Trials: {len(X)}")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    return X, y


def validate_subject_separation():
    df = load_subject_split()

    train_subjects = set(df.loc[df["split"] == "train", "subject"])
    val_subjects = set(df.loc[df["split"] == "validation", "subject"])
    test_subjects = set(df.loc[df["split"] == "test", "subject"])

    if train_subjects & val_subjects:
        raise ValueError("Train and validation subjects overlap.")

    if train_subjects & test_subjects:
        raise ValueError("Train and test subjects overlap.")

    if val_subjects & test_subjects:
        raise ValueError("Validation and test subjects overlap.")

    print("Subject separation verified.")
    print(f"Train subjects: {len(train_subjects)}")
    print(f"Validation subjects: {len(val_subjects)}")
    print(f"Test subjects: {len(test_subjects)}")


if __name__ == "__main__":
    validate_paths()
    validate_subject_separation()
    X_train, y_train = load_split("train")
    print("\nData loader test PASSED.")
