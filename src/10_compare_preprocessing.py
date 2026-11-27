
from pathlib import Path
from collections import Counter
import csv

import numpy as np


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASELINE_DIR = ROOT / "data" / "processed" / "subjects"

EXPERIMENT_ROOT = ROOT / "data" / "processed" / "experiments"

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_FILE = REPORT_DIR / "subject_splits.csv"

OUTPUT_CSV = REPORT_DIR / "preprocessing_comparison.csv"
OUTPUT_TXT = REPORT_DIR / "preprocessing_comparison_summary.txt"

CLASSES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]

EXPERIMENTS = {
    "EXP1_1_40Hz_0_4s": BASELINE_DIR,
    "EXP2_8_30Hz_0_4s":
        EXPERIMENT_ROOT / "EXP2_8_30Hz_0_4s" / "subjects",
    "EXP3_1_40Hz_05_25s":
        EXPERIMENT_ROOT / "EXP3_1_40Hz_05_25s" / "subjects",
    "EXP4_8_30Hz_05_25s":
        EXPERIMENT_ROOT / "EXP4_8_30Hz_05_25s" / "subjects"
}

EXPECTED_SUBJECTS = 109


# ============================================================
# 2. LOAD PARTICIPANT SPLITS
# ============================================================

print("=" * 70)
print("NEURODECODE-BCI PREPROCESSING COMPARISON")
print("=" * 70)

if not SPLIT_FILE.exists():
    raise FileNotFoundError(SPLIT_FILE)

with open(
    SPLIT_FILE,
    "r",
    newline="",
    encoding="utf-8"
) as file:

    split_rows = list(csv.DictReader(file))

split_map = {
    row["subject"]: row["split"]
    for row in split_rows
}

if len(split_map) != EXPECTED_SUBJECTS:
    raise ValueError(
        f"Expected {EXPECTED_SUBJECTS} split assignments, "
        f"found {len(split_map)}."
    )

expected_subjects = set(split_map)

print("Participants in split manifest:", len(expected_subjects))


# ============================================================
# 3. INITIALISE RESULTS
# ============================================================

comparison_rows = []
experiment_results = {}

all_experiments_valid = True


# ============================================================
# 4. COMPARE EACH EXPERIMENT
# ============================================================

for experiment_name, data_dir in EXPERIMENTS.items():

    print("\n" + "=" * 70)
    print("CHECKING:", experiment_name)
    print("=" * 70)

    if not data_dir.is_dir():
        print("ERROR: Experiment directory missing:", data_dir)
        all_experiments_valid = False
        continue

    files = list(data_dir.glob("S???_preprocessed.npz"))

    actual_subjects = {
        file.stem.replace("_preprocessed", "")
        for file in files
    }

    missing_subjects = expected_subjects - actual_subjects
    extra_subjects = actual_subjects - expected_subjects

    print("Files found:", len(files))
    print("Missing subjects:", len(missing_subjects))
    print("Unexpected subjects:", len(extra_subjects))

    if missing_subjects or extra_subjects:
        all_experiments_valid = False

    experiment_data = {
        split: {
            "subjects": 0,
            "epochs": 0,
            "classes": Counter(),
            "samples": Counter(),
            "errors": 0
        }
        for split in ["train", "validation", "test"]
    }

    for file_path in sorted(files):

        subject = file_path.stem.replace(
            "_preprocessed", ""
        )

        if subject not in split_map:
            continue

        split = split_map[subject]

        try:

            with np.load(
                file_path,
                allow_pickle=False
            ) as data:

                required = {
                    "X",
                    "y",
                    "subject_ids",
                    "run_ids",
                    "channel_names",
                    "sampling_rate"
                }

                if not required.issubset(data.files):
                    raise ValueError("Required arrays missing.")

                X = data["X"]
                y = data["y"]
                subject_ids = data["subject_ids"]
                run_ids = data["run_ids"]
                channel_names = data["channel_names"]
                sampling_rate = float(data["sampling_rate"])

            if X.ndim != 3:
                raise ValueError("Invalid EEG array dimensions.")

            if len(X) != len(y):
                raise ValueError("Epoch and label counts differ.")

            if len(subject_ids) != len(y):
                raise ValueError("Subject ID count differs.")

            if len(run_ids) != len(y):
                raise ValueError("Run ID count differs.")

            if not np.all(subject_ids == subject):
                raise ValueError("Incorrect subject IDs.")

            if not np.isfinite(X).all():
                raise ValueError("Non-finite EEG values.")

            if sampling_rate != 128:
                raise ValueError("Unexpected sampling rate.")

            if X.shape[1] != 64:
                raise ValueError("Unexpected channel count.")

            if len(channel_names) != 64:
                raise ValueError("Invalid channel metadata.")

            if not set(y.tolist()).issubset(set(CLASSES)):
                raise ValueError("Unexpected class labels.")

            if not set(np.unique(run_ids).tolist()).issubset(
                {4, 6, 8, 10, 12, 14}
            ):
                raise ValueError("Unexpected run IDs.")

            result = experiment_data[split]

            result["subjects"] += 1
            result["epochs"] += len(y)
            result["classes"].update(y.tolist())
            result["samples"][X.shape[2]] += len(y)

        except Exception as error:

            experiment_data[split]["errors"] += 1
            all_experiments_valid = False

            print(
                f"ERROR in {subject}: {error}"
            )

    # --------------------------------------------------------
    # PRINT AND STORE EXPERIMENT SUMMARY
    # --------------------------------------------------------

    total_epochs = 0

    for split in ["train", "validation", "test"]:

        result = experiment_data[split]

        total_epochs += result["epochs"]

        print(f"\n{split.upper()}")

        print("Subjects:", result["subjects"])
        print("Epochs:", result["epochs"])
        print("Errors:", result["errors"])

        for class_name in CLASSES:

            count = result["classes"].get(class_name, 0)

            print(f"{class_name}: {count}")

        for sample_count, epoch_count in sorted(
            result["samples"].items()
        ):

            print(
                f"Epoch length {sample_count}: "
                f"{epoch_count} epochs"
            )

        comparison_rows.append({
            "experiment": experiment_name,
            "split": split,
            "subjects": result["subjects"],
            "epochs": result["epochs"],
            "left_hand": result["classes"].get("left_hand", 0),
            "right_hand": result["classes"].get("right_hand", 0),
            "both_hands": result["classes"].get("both_hands", 0),
            "both_feet": result["classes"].get("both_feet", 0),
            "errors": result["errors"]
        })

        if result["subjects"] != {
            "train": 76,
            "validation": 16,
            "test": 17
        }[split]:
            all_experiments_valid = False

    experiment_results[experiment_name] = {
        "total_epochs": total_epochs,
        "data": experiment_data
    }

    print("\nTOTAL EXPERIMENT EPOCHS:", total_epochs)


# ============================================================
# 5. SAVE COMPARISON CSV
# ============================================================

fieldnames = [
    "experiment",
    "split",
    "subjects",
    "epochs",
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet",
    "errors"
]

with open(
    OUTPUT_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(comparison_rows)


# ============================================================
# 6. SAVE TEXT SUMMARY
# ============================================================

with open(
    OUTPUT_TXT,
    "w",
    encoding="utf-8"
) as file:

    file.write("PREPROCESSING EXPERIMENT COMPARISON\n")
    file.write("=" * 60 + "\n")

    for experiment_name, result in experiment_results.items():

        file.write(f"\n{experiment_name}\n")
        file.write(
            f"Total epochs: {result['total_epochs']}\n"
        )

        for split in ["train", "validation", "test"]:

            split_result = result["data"][split]

            file.write(f"\n{split.upper()}\n")

            file.write(
                f"Subjects: {split_result['subjects']}\n"
            )

            file.write(
                f"Epochs: {split_result['epochs']}\n"
            )

            for class_name in CLASSES:

                file.write(
                    f"{class_name}: "
                    f"{split_result['classes'].get(class_name, 0)}\n"
                )

    file.write("\nFINAL STATUS\n")

    file.write(
        "ALL EXPERIMENTS PASSED\n"
        if all_experiments_valid
        else "SOME EXPERIMENTS NEED INSPECTION\n"
    )


# ============================================================
# 7. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PREPROCESSING COMPARISON COMPLETED")
print("=" * 70)

for experiment_name, result in experiment_results.items():

    print(
        experiment_name,
        ":",
        result["total_epochs"],
        "epochs"
    )

print("\nComparison CSV:", OUTPUT_CSV)
print("Summary report:", OUTPUT_TXT)

if all_experiments_valid:
    print("\nSUCCESS: All experiment files passed structural checks.")
else:
    print("\nWARNING: Inspect missing files or errors.")

print("=" * 70)
