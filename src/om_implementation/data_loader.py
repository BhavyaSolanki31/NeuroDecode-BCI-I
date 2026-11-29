
"""
Om's EEG Data Loader

Loads processed subject-wise NPZ files and uses
the existing training, validation and test split.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    DATA_DIR,
    SPLIT_FILE,
    CLASS_NAMES,
    NUM_CHANNELS,
    NUM_SAMPLES,
    SAMPLE_RATE,
)


# --------------------------------------------------
# 1. LABEL MAPPING
# --------------------------------------------------

LABEL_MAP = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}


# --------------------------------------------------
# 2. VALIDATE DATASET PATHS
# --------------------------------------------------

def validate_paths():

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR}"
        )

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Split file not found: {SPLIT_FILE}"
        )

    files = list(DATA_DIR.glob("*.npz"))

    if not files:
        raise FileNotFoundError(
            "No NPZ subject files found."
        )

    print("Dataset directory verified.")
    print("Subject files found:", len(files))


# --------------------------------------------------
# 3. LOAD SUBJECT SPLIT
# --------------------------------------------------

def load_subject_split():

    df = pd.read_csv(SPLIT_FILE)

    required_columns = {"subject", "split"}

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing split columns: {missing}"
        )

    df["subject"] = df["subject"].astype(str).str.strip()
    df["split"] = df["split"].astype(str).str.strip().str.lower()

    if df["subject"].duplicated().any():
        raise ValueError(
            "Duplicate subjects found in split file."
        )

    allowed_splits = {"train", "validation", "test"}

    if not set(df["split"]).issubset(allowed_splits):
        raise ValueError(
            "Unexpected split names found."
        )

    return df


# --------------------------------------------------
# 4. LOAD ONE SUBJECT
# --------------------------------------------------

def load_subject(subject):

    file_path = DATA_DIR / f"{subject}.npz"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing subject file: {file_path}"
        )

    with np.load(file_path, allow_pickle=False) as data:

        required_keys = {
            "X",
            "y",
            "sampling_rate",
            "channel_names"
        }

        missing = required_keys - set(data.files)

        if missing:
            raise ValueError(
                f"{subject}: Missing keys {missing}"
            )

        X = np.asarray(data["X"], dtype=np.float32)
        raw_y = data["y"].astype(str)

        sampling_rate = int(data["sampling_rate"].item())

        channel_names = data["channel_names"].astype(str)

    # Validate EEG dimensions
    if X.ndim != 3:
        raise ValueError(
            f"{subject}: Expected 3D EEG data, got {X.shape}"
        )

    if X.shape[1:] != (NUM_CHANNELS, NUM_SAMPLES):
        raise ValueError(
            f"{subject}: Unexpected shape {X.shape}"
        )

    if len(X) != len(raw_y):
        raise ValueError(
            f"{subject}: EEG and label count mismatch."
        )

    if sampling_rate != SAMPLE_RATE:
        raise ValueError(
            f"{subject}: Expected {SAMPLE_RATE} Hz, "
            f"got {sampling_rate} Hz."
        )

    if len(channel_names) != NUM_CHANNELS:
        raise ValueError(
            f"{subject}: Incorrect channel count."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            f"{subject}: NaN or infinite EEG values detected."
        )

    # Convert string labels into integer classes
    unknown_labels = set(np.unique(raw_y)) - set(LABEL_MAP)

    if unknown_labels:
        raise ValueError(
            f"{subject}: Unknown labels {unknown_labels}"
        )

    y = np.array(
        [LABEL_MAP[label] for label in raw_y],
        dtype=np.int64
    )

    return X, y


# --------------------------------------------------
# 5. LOAD ONE DATA SPLIT
# --------------------------------------------------

def load_split(split_name):

    split_name = split_name.lower()

    if split_name not in {"train", "validation", "test"}:
        raise ValueError("Invalid split name.")

    split_df = load_subject_split()

    subjects = split_df.loc[
        split_df["split"] == split_name,
        "subject"
    ].tolist()

    if not subjects:
        raise ValueError(
            f"No subjects found for {split_name}."
        )

    X_parts = []
    y_parts = []

    print(f"\nLoading {split_name} data...")
    print("Subjects:", len(subjects))

    for subject in subjects:

        X_subject, y_subject = load_subject(subject)

        X_parts.append(X_subject)
        y_parts.append(y_subject)

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)

    print(f"\n{split_name.upper()} DATA LOADED")
    print("EEG shape:", X.shape)
    print("Labels shape:", y.shape)

    print(
        "Class distribution:",
        dict(zip(*np.unique(y, return_counts=True)))
    )

    return X, y


# --------------------------------------------------
# 6. CHECK SUBJECT LEAKAGE
# --------------------------------------------------

def validate_subject_separation():

    df = load_subject_split()

    train = set(df[df["split"] == "train"]["subject"])
    validation = set(df[df["split"] == "validation"]["subject"])
    test = set(df[df["split"] == "test"]["subject"])

    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)

    print("\nSUBJECT SEPARATION VERIFIED")
    print("Training subjects:", len(train))
    print("Validation subjects:", len(validation))
    print("Test subjects:", len(test))


# --------------------------------------------------
# 7. MAIN TEST
# --------------------------------------------------

if __name__ == "__main__":

    validate_paths()

    validate_subject_separation()

    split_df = load_subject_split()

    print("\nSUBJECT SPLIT SUMMARY:")
    print(split_df["split"].value_counts())

    # Load training data only for initial testing.
    X_train, y_train = load_split("train")

    print("\nDATA LOADER TEST SUCCESSFUL")
