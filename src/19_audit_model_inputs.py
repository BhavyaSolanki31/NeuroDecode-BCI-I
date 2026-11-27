
"""
NeuroDecode-BCI
File 19: Audit Model Inputs

Purpose:
- Verify processed EEG files and their structure.
- Verify participant-wise train/validation/test splits.
- Inspect class labels and class distributions.
- Check run-wise label consistency.
- Check channel names, sampling rate and epoch dimensions.
- Compare input structure across processed subject files.

This script does NOT modify or retrain anything.
"""

from pathlib import Path
from collections import Counter, defaultdict
import json
import re
import warnings

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SPLIT_FILE = ROOT / "reports" / "subject_splits.csv"

DATA_ROOT_CANDIDATES = [
    ROOT / "data" / "processed" / "subjects",
    ROOT / "data" / "processed" / "preprocessed_test",
    ROOT / "data" / "processed" / "experiments"
    / "EXP1_1_40Hz_0_4s" / "subjects",
]

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = REPORT_DIR / "model_input_audit.csv"
OUTPUT_SUMMARY = REPORT_DIR / "model_input_audit_summary.txt"

EXPECTED_CHANNELS = 64
EXPECTED_SAMPLING_RATE = 128
EXPECTED_EPOCH_SAMPLES = 513

EXPECTED_CLASSES = {
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet",
}

# IMPORTANT:
# Do not fill this mapping until the actual numeric encoding
# has been confirmed from your preprocessing code.
#
# Example only (NOT an assumed mapping):
# LABEL_MAP = {0: "left_hand", 1: "right_hand"}
#
LABEL_MAP = {}

# PhysioNet EEGMMIDB run-specific event structure.
EXPECTED_RUN_CLASSES = {
    4: {"left_hand", "right_hand"},
    8: {"left_hand", "right_hand"},
    12: {"left_hand", "right_hand"},
    6: {"both_hands", "both_feet"},
    10: {"both_hands", "both_feet"},
    14: {"both_hands", "both_feet"},
}


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalize_subject(value):
    """Normalize participant identifiers such as S001 and 1."""

    if value is None:
        return None

    value = str(value).strip().upper()

    if value.startswith("S"):
        digits = value[1:]
    else:
        digits = value

    if digits.isdigit():
        return f"S{int(digits):03d}"

    return value


def normalize_class(value):
    """Convert recognized labels into standard class names."""

    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")

    text = str(value).strip().lower()
    text = text.replace(" ", "_").replace("-", "_")

    aliases = {
        "left": "left_hand",
        "left_hand": "left_hand",
        "right": "right_hand",
        "right_hand": "right_hand",
        "both_hand": "both_hands",
        "both_hands": "both_hands",
        "feet": "both_feet",
        "both_feet": "both_feet",
    }

    if text in aliases:
        return aliases[text]

    return text


def decode_labels(labels):
    """Decode labels without assuming an unknown numeric encoding."""

    decoded = []

    for value in np.asarray(labels).reshape(-1):

        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")

        if isinstance(value, (int, np.integer)):
            if int(value) in LABEL_MAP:
                decoded.append(LABEL_MAP[int(value)])
            else:
                decoded.append(str(int(value)))
        elif isinstance(value, (float, np.floating)):
            if float(value).is_integer():
                numeric_value = int(value)
                decoded.append(
                    LABEL_MAP.get(numeric_value, str(numeric_value))
                )
            else:
                decoded.append(str(value))
        else:
            decoded.append(normalize_class(value))

    return decoded


def get_scalar(data, key):
    """Safely extract a scalar from an NPZ file."""

    if key not in data:
        return None

    value = np.asarray(data[key])

    if value.size == 0:
        return None

    return value.reshape(-1)[0].item()


def find_subject_from_path(path):
    """Extract subject ID from a filename or parent folder."""

    candidates = [path.stem] + [
        parent.name for parent in path.parents
    ]

    for candidate in candidates:
        match = re.search(r"S\d{1,3}", candidate, re.IGNORECASE)

        if match:
            return normalize_subject(match.group(0))

    return None


def find_data_root():
    """Find the first configured directory containing NPZ files."""

    for directory in DATA_ROOT_CANDIDATES:

        if directory.exists():
            files = list(directory.rglob("*.npz"))

            if files:
                return directory, files

    raise FileNotFoundError(
        "No processed NPZ files found.\n"
        "Checked:\n"
        + "\n".join(str(p) for p in DATA_ROOT_CANDIDATES)
    )


def load_split_manifest():
    """Load the participant split manifest."""

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Split manifest not found: {SPLIT_FILE}"
        )

    df = pd.read_csv(SPLIT_FILE)

    subject_column = next(
        (
            c for c in df.columns
            if c.lower() in {"subject", "subject_id", "participant"}
        ),
        None,
    )

    split_column = next(
        (
            c for c in df.columns
            if c.lower() in {"split", "dataset_split", "partition"}
        ),
        None,
    )

    if subject_column is None or split_column is None:
        raise ValueError(
            "Could not identify subject and split columns.\n"
            f"Available columns: {list(df.columns)}"
        )

    df["normalized_subject"] = df[subject_column].apply(
        normalize_subject
    )

    df["normalized_split"] = (
        df[split_column].astype(str).str.strip().str.lower()
    )

    valid_splits = {"train", "validation", "test"}

    invalid = set(df["normalized_split"]) - valid_splits

    if invalid:
        raise ValueError(
            f"Unexpected split names: {sorted(invalid)}"
        )

    if df["normalized_subject"].duplicated().any():
        duplicates = df.loc[
            df["normalized_subject"].duplicated(keep=False),
            "normalized_subject",
        ].tolist()

        raise ValueError(
            f"Duplicate subjects in split manifest: {duplicates}"
        )

    return df


# ============================================================
# 3. AUDIT ONE SUBJECT FILE
# ============================================================

def audit_subject_file(file_path, split_lookup):

    record = {
        "file": str(file_path.relative_to(ROOT)),
        "subject": None,
        "split": None,
        "epochs": 0,
        "channels": None,
        "samples_per_epoch": None,
        "sampling_rate": None,
        "run_count": None,
        "finite_values": None,
        "duplicate_epoch_count": None,
        "class_counts": {},
        "run_class_counts": {},
        "status": "FAILED",
        "issues": [],
    }

    try:

        with np.load(file_path, allow_pickle=True) as data:

            available_keys = set(data.files)

            required_keys = {"X", "y"}

            missing_keys = required_keys - available_keys

            if missing_keys:
                raise ValueError(
                    f"Missing NPZ keys: {sorted(missing_keys)}"
                )

            X = np.asarray(data["X"])
            y = np.asarray(data["y"]).reshape(-1)

            # ------------------------------------------------
            # Subject identification
            # ------------------------------------------------

            subject = None

            if "subject_ids" in available_keys:
                ids = np.asarray(data["subject_ids"]).reshape(-1)

                if ids.size:
                    unique_ids = np.unique(ids.astype(str))

                    if len(unique_ids) == 1:
                        subject = normalize_subject(unique_ids[0])
                    elif len(unique_ids) > 1:
                        record["issues"].append(
                            "Multiple subject IDs in one file"
                        )

            if subject is None:
                subject = find_subject_from_path(file_path)

            record["subject"] = subject

            if subject is None:
                record["issues"].append(
                    "Could not identify participant ID"
                )

            # ------------------------------------------------
            # Split identification
            # ------------------------------------------------

            if subject in split_lookup:
                record["split"] = split_lookup[subject]
            else:
                record["issues"].append(
                    "Subject missing from split manifest"
                )

            # ------------------------------------------------
            # Epoch structure
            # ------------------------------------------------

            if X.ndim != 3:
                record["issues"].append(
                    f"Expected 3D X array, found shape {X.shape}"
                )
            else:
                record["epochs"] = int(X.shape[0])
                record["channels"] = int(X.shape[1])
                record["samples_per_epoch"] = int(X.shape[2])

                if X.shape[1] != EXPECTED_CHANNELS:
                    record["issues"].append(
                        f"Expected {EXPECTED_CHANNELS} channels, "
                        f"found {X.shape[1]}"
                    )

                if X.shape[2] != EXPECTED_EPOCH_SAMPLES:
                    record["issues"].append(
                        f"Expected {EXPECTED_EPOCH_SAMPLES} samples, "
                        f"found {X.shape[2]}"
                    )

                record["finite_values"] = bool(
                    np.isfinite(X).all()
                )

                if not record["finite_values"]:
                    record["issues"].append(
                        "NaN or infinite EEG values found"
                    )

            if len(y) != record["epochs"]:
                record["issues"].append(
                    f"X/y count mismatch: {record['epochs']} vs {len(y)}"
                )

            # ------------------------------------------------
            # Sampling rate
            # ------------------------------------------------

            sampling_rate = get_scalar(data, "sampling_rate")

            if sampling_rate is not None:
                record["sampling_rate"] = float(sampling_rate)

                if not np.isclose(
                    float(sampling_rate),
                    EXPECTED_SAMPLING_RATE,
                ):
                    record["issues"].append(
                        f"Expected {EXPECTED_SAMPLING_RATE} Hz, "
                        f"found {sampling_rate} Hz"
                    )
            else:
                record["issues"].append(
                    "Sampling rate metadata missing"
                )

            # ------------------------------------------------
            # Channel names and order
            # ------------------------------------------------

            if "channel_names" in available_keys:

                channel_names = [
                    str(v) for v in
                    np.asarray(data["channel_names"]).reshape(-1)
                ]

                if len(channel_names) != EXPECTED_CHANNELS:
                    record["issues"].append(
                        "Channel-name count does not match "
                        "expected channel count"
                    )

                if len(channel_names) != len(set(channel_names)):
                    record["issues"].append(
                        "Duplicate channel names found"
                    )

                record["_channel_names"] = channel_names

            else:
                record["issues"].append(
                    "Channel names metadata missing"
                )

            # ------------------------------------------------
            # Class labels
            # ------------------------------------------------

            decoded_labels = decode_labels(y)

            class_counts = Counter(decoded_labels)

            record["class_counts"] = dict(class_counts)

            recognized_classes = {
                label for label in decoded_labels
                if label in EXPECTED_CLASSES
            }

            if len(recognized_classes) < 4:
                record["issues"].append(
                    "Not all four expected classes identified "
                    "in this subject file"
                )

            # ------------------------------------------------
            # Run IDs
            # ------------------------------------------------

            run_ids = None

            if "run_ids" in available_keys:

                run_ids = np.asarray(data["run_ids"]).reshape(-1)

                if len(run_ids) != len(y):
                    record["issues"].append(
                        "Run ID count does not match label count"
                    )

                else:

                    unique_runs = np.unique(run_ids)

                    record["run_count"] = int(len(unique_runs))

                    run_class_counts = {}

                    for run in unique_runs:

                        run_number = int(run)

                        mask = run_ids == run

                        labels_in_run = [
                            decoded_labels[i]
                            for i in np.where(mask)[0]
                        ]

                        run_counts = Counter(labels_in_run)

                        run_class_counts[str(run_number)] = dict(
                            run_counts
                        )

                        expected = EXPECTED_RUN_CLASSES.get(
                            run_number
                        )

                        if expected is not None:

                            found = {
                                label for label in labels_in_run
                                if label in EXPECTED_CLASSES
                            }

                            unexpected = found - expected

                            if unexpected:
                                record["issues"].append(
                                    f"Run {run_number}: unexpected "
                                    f"class labels {sorted(unexpected)}"
                                )

                    record["run_class_counts"] = run_class_counts

            else:
                record["issues"].append(
                    "Run IDs metadata missing"
                )

            # ------------------------------------------------
            # Duplicate epoch check
            # ------------------------------------------------

            if X.ndim == 3 and len(X) > 1:

                # Hashing all epochs is expensive. Check exact
                # duplicates within each subject file only.
                flattened = X.reshape(len(X), -1)

                _, unique_indices = np.unique(
                    flattened,
                    axis=0,
                    return_index=True,
                )

                duplicate_count = len(X) - len(unique_indices)

                record["duplicate_epoch_count"] = int(
                    duplicate_count
                )

                if duplicate_count:
                    record["issues"].append(
                        f"{duplicate_count} exact duplicate epochs"
                    )

            # ------------------------------------------------
            # Final status
            # ------------------------------------------------

            record["status"] = (
                "PASS" if len(record["issues"]) == 0
                else "WARNING"
            )

    except Exception as exc:

        record["issues"].append(
            f"{type(exc).__name__}: {exc}"
        )

    return record


# ============================================================
# 4. MAIN AUDIT
# ============================================================

def main():

    print("=" * 75)
    print("NEURODECODE-BCI: MODEL INPUT AUDIT")
    print("=" * 75)

    # --------------------------------------------------------
    # Load manifest
    # --------------------------------------------------------

    print("\nSTEP 1: Loading participant split manifest")

    split_df = load_split_manifest()

    split_lookup = dict(
        zip(
            split_df["normalized_subject"],
            split_df["normalized_split"],
        )
    )

    print("Manifest loaded:", SPLIT_FILE)
    print("Participants in manifest:", len(split_lookup))

    for split_name in ["train", "validation", "test"]:

        count = sum(
            value == split_name
            for value in split_lookup.values()
        )

        print(f"{split_name.capitalize()} participants: {count}")

    # --------------------------------------------------------
    # Find processed files
    # --------------------------------------------------------

    print("\nSTEP 2: Locating processed EEG files")

    data_root, npz_files = find_data_root()

    print("Selected data directory:", data_root)
    print("NPZ files discovered:", len(npz_files))

    # --------------------------------------------------------
    # Audit every file
    # --------------------------------------------------------

    print("\nSTEP 3: Auditing subject files")

    records = []

    for index, file_path in enumerate(
        sorted(npz_files), start=1
    ):

        record = audit_subject_file(
            file_path,
            split_lookup,
        )

        records.append(record)

        print(
            f"[{index:03d}/{len(npz_files):03d}] "
            f"{record['subject']} | "
            f"{record['split']} | "
            f"{record['status']}"
        )

        for issue in record["issues"]:
            print("    WARNING:", issue)

    # --------------------------------------------------------
    # Aggregate results
    # --------------------------------------------------------

    print("\nSTEP 4: Aggregating audit results")

    successful = [
        r for r in records
        if r["status"] == "PASS"
    ]

    failed = [
        r for r in records
        if r["status"] == "FAILED"
    ]

    warning_records = [
        r for r in records
        if r["status"] == "WARNING"
    ]

    processed_subjects = {
        r["subject"]
        for r in records
        if r["subject"] is not None
    }

    manifest_subjects = set(split_lookup)

    missing_subjects = manifest_subjects - processed_subjects
    unexpected_subjects = processed_subjects - manifest_subjects

    print("\nFILE SUMMARY")
    print("Files discovered:", len(records))
    print("Passed:", len(successful))
    print("Warnings:", len(warning_records))
    print("Failed:", len(failed))

    print("\nPARTICIPANT SUMMARY")
    print("Subjects in manifest:", len(manifest_subjects))
    print("Subjects with files:", len(processed_subjects))
    print("Missing processed subjects:", len(missing_subjects))
    print("Unexpected subjects:", len(unexpected_subjects))

    if missing_subjects:
        print("Missing IDs:", sorted(missing_subjects))

    if unexpected_subjects:
        print("Unexpected IDs:", sorted(unexpected_subjects))

    # --------------------------------------------------------
    # Check subject overlap
    # --------------------------------------------------------

    print("\nSTEP 5: Checking participant split integrity")

    split_subjects = {
        split: {
            subject
            for subject, assigned_split in split_lookup.items()
            if assigned_split == split
        }
        for split in ["train", "validation", "test"]
    }

    overlap_found = False

    split_pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    for first, second in split_pairs:

        overlap = (
            split_subjects[first]
            & split_subjects[second]
        )

        print(
            f"{first} vs {second} overlap:",
            len(overlap),
        )

        if overlap:
            overlap_found = True
            print("Overlapping IDs:", sorted(overlap))

    # --------------------------------------------------------
    # Class distributions
    # --------------------------------------------------------

    print("\nSTEP 6: Class distribution by split")

    class_distribution = defaultdict(Counter)

    for record in records:

        split = record["split"]

        if split not in {
            "train", "validation", "test"
        }:
            continue

        for label, count in record["class_counts"].items():
            class_distribution[split][label] += count

    for split in ["train", "validation", "test"]:

        print(f"\n{split.upper()}")

        counts = class_distribution[split]

        if not counts:
            print("No class counts available.")
            continue

        for label, count in sorted(counts.items()):
            print(f"{label}: {count}")

        total = sum(counts.values())
        print("Total epochs:", total)

    # --------------------------------------------------------
    # Channel consistency
    # --------------------------------------------------------

    print("\nSTEP 7: Checking channel consistency")

    channel_signatures = Counter()

    for record in records:

        names = record.get("_channel_names")

        if names:
            channel_signatures[tuple(names)] += 1

    print(
        "Distinct channel orders:",
        len(channel_signatures),
    )

    for index, (signature, count) in enumerate(
        channel_signatures.items(), start=1
    ):

        print(
            f"Channel order {index}: "
            f"{count} files, {len(signature)} channels"
        )

    if len(channel_signatures) > 1:
        print(
            "WARNING: Channel order differs between files."
        )

    # --------------------------------------------------------
    # Numeric label warning
    # --------------------------------------------------------

    numeric_labels_found = any(
        str(label).isdigit()
        for record in records
        for label in record["class_counts"]
    )

    if numeric_labels_found and not LABEL_MAP:

        print("\nLABEL ENCODING WARNING")
        print(
            "Numeric labels were found, but LABEL_MAP is empty."
        )
        print(
            "Do not infer class meanings from numeric values."
        )
        print(
            "Verify the encoding in the preprocessing script."
        )

    # --------------------------------------------------------
    # Save detailed CSV
    # --------------------------------------------------------

    export_records = []

    for record in records:

        row = {
            key: value
            for key, value in record.items()
            if not key.startswith("_")
        }

        row["class_counts"] = json.dumps(
            row["class_counts"]
        )

        row["run_class_counts"] = json.dumps(
            row["run_class_counts"]
        )

        row["issues"] = " | ".join(row["issues"])

        export_records.append(row)

    audit_df = pd.DataFrame(export_records)

    audit_df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Save summary report
    # --------------------------------------------------------

    summary_lines = [
        "NEURODECODE-BCI MODEL INPUT AUDIT",
        "=" * 60,
        f"Data directory: {data_root}",
        f"Split manifest: {SPLIT_FILE}",
        "",
        f"Files discovered: {len(records)}",
        f"Passed: {len(successful)}",
        f"Warnings: {len(warning_records)}",
        f"Failed: {len(failed)}",
        "",
        f"Manifest subjects: {len(manifest_subjects)}",
        f"Processed subjects: {len(processed_subjects)}",
        f"Missing subjects: {len(missing_subjects)}",
        f"Unexpected subjects: {len(unexpected_subjects)}",
        "",
        f"Missing IDs: {sorted(missing_subjects)}",
        f"Unexpected IDs: {sorted(unexpected_subjects)}",
        "",
        f"Channel orders found: {len(channel_signatures)}",
        f"Numeric labels found: {numeric_labels_found}",
        f"Label map configured: {bool(LABEL_MAP)}",
        f"Split overlap found: {overlap_found}",
        "",
        "CLASS DISTRIBUTION",
    ]

    for split in ["train", "validation", "test"]:

        summary_lines.append(f"\n{split.upper()}")

        for label, count in sorted(
            class_distribution[split].items()
        ):
            summary_lines.append(
                f"{label}: {count}"
            )

    summary_lines.extend([
        "",
        "AUDIT FILES",
        str(OUTPUT_CSV),
        str(OUTPUT_SUMMARY),
    ])

    OUTPUT_SUMMARY.write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("MODEL INPUT AUDIT COMPLETED")
    print("=" * 75)

    print("Detailed CSV:", OUTPUT_CSV)
    print("Summary:", OUTPUT_SUMMARY)

    if failed or missing_subjects or unexpected_subjects:
        print("\nAUDIT RESULT: REVIEW REQUIRED")

    elif overlap_found:
        print("\nAUDIT RESULT: SPLIT OVERLAP DETECTED")

    elif warning_records:
        print("\nAUDIT RESULT: WARNINGS REQUIRE REVIEW")

    else:
        print("\nAUDIT RESULT: STRUCTURAL CHECKS PASSED")

    print(
        "\nNote: Passing this audit does not prove "
        "that event labels are scientifically correct."
    )

    print(
        "Confirm numeric label encoding and raw event "
        "mapping before making model-selection decisions."
    )

    print("=" * 75)


if __name__ == "__main__":
    main()
