
from pathlib import Path
from collections import Counter
import csv
import re

import numpy as np


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "subjects"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_REPORT = REPORT_DIR / "dataset_validation.csv"
SUMMARY_REPORT = REPORT_DIR / "dataset_validation_summary.txt"

SUBJECT_PATTERN = re.compile(r"^S\d{3}_preprocessed\.npz$")

CLASSES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]

RUN_MAPPING = {
    4: {"T1": "left_hand", "T2": "right_hand"},
    6: {"T1": "both_hands", "T2": "both_feet"},
    8: {"T1": "left_hand", "T2": "right_hand"},
    10: {"T1": "both_hands", "T2": "both_feet"},
    12: {"T1": "left_hand", "T2": "right_hand"},
    14: {"T1": "both_hands", "T2": "both_feet"}
}

EXPECTED_RUNS = set(RUN_MAPPING.keys())
EXPECTED_SFREQ = 128
EXPECTED_TIME_POINTS = 513
EXPECTED_CHANNELS = 64


# ============================================================
# 2. INITIALISE VALIDATION
# ============================================================

print("=" * 70)
print("NEURODECODE-BCI PROCESSED DATASET VALIDATION")
print("=" * 70)

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Processed dataset directory not found: {DATA_DIR}"
    )

files = sorted(
    file for file in DATA_DIR.iterdir()
    if SUBJECT_PATTERN.fullmatch(file.name)
)

if not files:
    raise FileNotFoundError(
        "No preprocessed subject files found."
    )

print("Subject files discovered:", len(files))

detail_rows = []

global_class_counts = Counter()

successful_files = 0
failed_files = 0
total_epochs = 0

reference_channels = None
seen_subjects = set()


# ============================================================
# 3. VALIDATE EACH SUBJECT FILE
# ============================================================

for index, file_path in enumerate(files, start=1):

    subject = file_path.stem.replace(
        "_preprocessed", ""
    )

    print(
        f"\nChecking {index}/{len(files)}: {subject}"
    )

    row = {
        "subject": subject,
        "status": "",
        "epochs": 0,
        "channels": 0,
        "time_points": 0,
        "sampling_rate": "",
        "runs_present": "",
        "left_hand": 0,
        "right_hand": 0,
        "both_hands": 0,
        "both_feet": 0,
        "non_finite_values": 0,
        "label_mapping_errors": 0,
        "error": ""
    }

    try:

        if subject in seen_subjects:
            raise ValueError("Duplicate subject file.")

        seen_subjects.add(subject)

        # ----------------------------------------------------
        # LOAD DATA
        # ----------------------------------------------------

        with np.load(
            file_path,
            allow_pickle=False
        ) as data:

            required_keys = {
                "X",
                "y",
                "subject_ids",
                "run_ids",
                "channel_names",
                "sampling_rate"
            }

            missing_keys = required_keys - set(data.files)

            if missing_keys:
                raise ValueError(
                    f"Missing arrays: {missing_keys}"
                )

            X = data["X"]
            y = data["y"]
            subject_ids = data["subject_ids"]
            run_ids = data["run_ids"]
            channel_names = data["channel_names"]
            sampling_rate = float(data["sampling_rate"])

        # ----------------------------------------------------
        # CHECK ARRAY SHAPES
        # ----------------------------------------------------

        if X.ndim != 3:
            raise ValueError(
                f"X must be 3-dimensional, got {X.shape}"
            )

        epochs, channels, time_points = X.shape

        row["epochs"] = epochs
        row["channels"] = channels
        row["time_points"] = time_points
        row["sampling_rate"] = sampling_rate

        if epochs == 0:
            raise ValueError("No epochs found.")

        if len(y) != epochs:
            raise ValueError("X and y lengths do not match.")

        if len(subject_ids) != epochs:
            raise ValueError("Subject ID count mismatch.")

        if len(run_ids) != epochs:
            raise ValueError("Run ID count mismatch.")

        if len(channel_names) != channels:
            raise ValueError("Channel name count mismatch.")

        if channels != EXPECTED_CHANNELS:
            raise ValueError(
                f"Expected {EXPECTED_CHANNELS} channels, "
                f"found {channels}."
            )

        if time_points != EXPECTED_TIME_POINTS:
            raise ValueError(
                f"Expected {EXPECTED_TIME_POINTS} time points, "
                f"found {time_points}."
            )

        if sampling_rate != EXPECTED_SFREQ:
            raise ValueError(
                f"Expected {EXPECTED_SFREQ} Hz, "
                f"found {sampling_rate} Hz."
            )

        # ----------------------------------------------------
        # CHECK CHANNEL CONSISTENCY
        # ----------------------------------------------------

        channel_list = channel_names.tolist()

        if reference_channels is None:
            reference_channels = channel_list

        elif channel_list != reference_channels:
            raise ValueError(
                "Channel names or order differ between subjects."
            )

        # ----------------------------------------------------
        # CHECK SUBJECT IDs
        # ----------------------------------------------------

        if not np.all(subject_ids == subject):
            raise ValueError(
                "Incorrect subject IDs inside file."
            )

        # ----------------------------------------------------
        # CHECK LABELS
        # ----------------------------------------------------

        observed_classes = set(y.tolist())

        invalid_classes = observed_classes - set(CLASSES)

        if invalid_classes:
            raise ValueError(
                f"Invalid class labels: {invalid_classes}"
            )

        class_counts = Counter(y.tolist())

        for class_name in CLASSES:
            row[class_name] = class_counts.get(
                class_name, 0
            )

        global_class_counts.update(class_counts)

        # ----------------------------------------------------
        # CHECK RUN IDS
        # ----------------------------------------------------

        observed_runs = set(
            int(run) for run in np.unique(run_ids)
        )

        if not observed_runs.issubset(EXPECTED_RUNS):
            raise ValueError(
                f"Unexpected run IDs: {observed_runs}"
            )

        row["runs_present"] = "|".join(
            str(run) for run in sorted(observed_runs)
        )

        if observed_runs != EXPECTED_RUNS:
            raise ValueError(
                f"Expected all six runs, found {observed_runs}"
            )

        # ----------------------------------------------------
        # VERIFY RUN-SPECIFIC LABEL MAPPING
        # ----------------------------------------------------

        mapping_errors = 0

        for run in EXPECTED_RUNS:

            mask = run_ids == run

            allowed_classes = set(
                RUN_MAPPING[run].values()
            )

            run_labels = set(y[mask].tolist())

            if not run_labels.issubset(allowed_classes):
                mapping_errors += int(
                    np.sum([
                        label not in allowed_classes
                        for label in y[mask]
                    ])
                )

        row["label_mapping_errors"] = mapping_errors

        if mapping_errors > 0:
            raise ValueError(
                "Run-specific class mapping is incorrect."
            )

        # ----------------------------------------------------
        # CHECK FINITE VALUES
        # ----------------------------------------------------

        non_finite = int(
            np.size(X) - np.isfinite(X).sum()
        )

        row["non_finite_values"] = non_finite

        if non_finite > 0:
            raise ValueError(
                f"Found {non_finite} NaN or infinite values."
            )

        # ----------------------------------------------------
        # FINAL SUBJECT STATUS
        # ----------------------------------------------------

        row["status"] = "SUCCESS"

        successful_files += 1
        total_epochs += epochs

        print("Status: SUCCESS")
        print("Epochs:", epochs)
        print("Shape:", X.shape)

    except Exception as error:

        row["status"] = "FAILED"
        row["error"] = repr(error)

        failed_files += 1

        print("Status: FAILED")
        print("Error:", repr(error))

    detail_rows.append(row)


# ============================================================
# 4. SAVE DETAILED VALIDATION CSV
# ============================================================

fieldnames = [
    "subject",
    "status",
    "epochs",
    "channels",
    "time_points",
    "sampling_rate",
    "runs_present",
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet",
    "non_finite_values",
    "label_mapping_errors",
    "error"
]

with open(
    DETAIL_REPORT,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(detail_rows)


# ============================================================
# 5. SAVE SUMMARY REPORT
# ============================================================

with open(
    SUMMARY_REPORT,
    "w",
    encoding="utf-8"
) as file:

    file.write("NEURODECODE-BCI DATASET VALIDATION\n")
    file.write("=" * 55 + "\n")

    file.write(f"Files discovered: {len(files)}\n")
    file.write(f"Successful files: {successful_files}\n")
    file.write(f"Failed files: {failed_files}\n")
    file.write(f"Total epochs in successful files: {total_epochs}\n")

    file.write("\nGLOBAL CLASS DISTRIBUTION\n")

    for class_name in CLASSES:
        file.write(
            f"{class_name}: "
            f"{global_class_counts.get(class_name, 0)}\n"
        )

    file.write("\nCHANNELS\n")

    if reference_channels is not None:
        file.write(
            f"Number of channels: {len(reference_channels)}\n"
        )
        file.write(
            "Channel names: "
            + ", ".join(reference_channels)
            + "\n"
        )

    file.write("\nVALIDATION STATUS\n")

    if failed_files == 0 and successful_files == len(files):
        file.write("ALL SUBJECT FILES PASSED VALIDATION.\n")
    else:
        file.write("SOME SUBJECT FILES NEED INSPECTION.\n")


# ============================================================
# 6. PRINT FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("DATASET VALIDATION SUMMARY")
print("=" * 70)

print("Files discovered:", len(files))
print("Successful files:", successful_files)
print("Failed files:", failed_files)

print("Total validated epochs:", total_epochs)

print("\nGLOBAL CLASS DISTRIBUTION")

for class_name in CLASSES:
    print(
        f"{class_name}: "
        f"{global_class_counts.get(class_name, 0)}"
    )

print("\nDetailed report:", DETAIL_REPORT)
print("Summary report:", SUMMARY_REPORT)

if failed_files == 0:
    print("\nSUCCESS: All subject files passed validation.")
else:
    print("\nWARNING: Inspect failed records before continuing.")

print("=" * 70)
