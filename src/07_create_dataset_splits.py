
from pathlib import Path
import csv

import numpy as np


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "subjects"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = REPORT_DIR / "subject_splits.csv"

SEED = 42

CLASSES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]

# Exact participant counts for 109 subjects.
TRAIN_COUNT = 76
VALIDATION_COUNT = 16
TEST_COUNT = 17

SPLIT_COUNTS = {
    "train": TRAIN_COUNT,
    "validation": VALIDATION_COUNT,
    "test": TEST_COUNT
}


# ============================================================
# 2. FIND PROCESSED SUBJECT FILES
# ============================================================

print("=" * 70)
print("NEURODECODE-BCI SUBJECT-WISE DATASET SPLITTING")
print("=" * 70)

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Processed data directory not found: {DATA_DIR}"
    )

subject_files = sorted(
    DATA_DIR.glob("S???_preprocessed.npz")
)

if not subject_files:
    raise FileNotFoundError(
        "No processed subject files found."
    )

subjects = [
    file.stem.replace("_preprocessed", "")
    for file in subject_files
]

if len(subjects) != len(set(subjects)):
    raise ValueError("Duplicate subject files found.")

total_subjects = len(subjects)

print("Total subjects found:", total_subjects)

if total_subjects != sum(SPLIT_COUNTS.values()):
    raise ValueError(
        f"Expected {sum(SPLIT_COUNTS.values())} subjects, "
        f"but found {total_subjects}. "
        "Review the dataset before creating splits."
    )


# ============================================================
# 3. LOAD SUBJECT-LEVEL CLASS COUNTS
# ============================================================

subject_information = {}

for file_path, subject in zip(subject_files, subjects):

    with np.load(
        file_path,
        allow_pickle=False
    ) as data:

        y = data["y"]
        subject_ids = data["subject_ids"]

    if not np.all(subject_ids == subject):
        raise ValueError(
            f"Incorrect subject IDs in {file_path.name}"
        )

    if not set(y.tolist()).issubset(set(CLASSES)):
        raise ValueError(
            f"Unexpected labels in {file_path.name}"
        )

    class_counts = {
        class_name: int(np.sum(y == class_name))
        for class_name in CLASSES
    }

    subject_information[subject] = {
        "epochs": len(y),
        "class_counts": class_counts
    }

print("Subject files successfully inspected.")


# ============================================================
# 4. SHUFFLE SUBJECTS WITH FIXED RANDOM SEED
# ============================================================

rng = np.random.default_rng(SEED)

shuffled_subjects = np.array(subjects, dtype=str)
rng.shuffle(shuffled_subjects)

train_subjects = shuffled_subjects[:TRAIN_COUNT]

validation_subjects = shuffled_subjects[
    TRAIN_COUNT:TRAIN_COUNT + VALIDATION_COUNT
]

test_subjects = shuffled_subjects[
    TRAIN_COUNT + VALIDATION_COUNT:
]


# ============================================================
# 5. CREATE SPLIT ASSIGNMENTS
# ============================================================

split_assignments = {}

for subject in train_subjects:
    split_assignments[subject] = "train"

for subject in validation_subjects:
    split_assignments[subject] = "validation"

for subject in test_subjects:
    split_assignments[subject] = "test"


# ============================================================
# 6. VERIFY SPLIT INTEGRITY
# ============================================================

train_set = set(train_subjects)
validation_set = set(validation_subjects)
test_set = set(test_subjects)

assert train_set.isdisjoint(validation_set)
assert train_set.isdisjoint(test_set)
assert validation_set.isdisjoint(test_set)

assert (
    train_set | validation_set | test_set
) == set(subjects)

assert len(split_assignments) == total_subjects

print("\nSplit integrity checks passed.")


# ============================================================
# 7. SAVE SUBJECT SPLIT MANIFEST
# ============================================================

fieldnames = [
    "subject",
    "split",
    "epochs",
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for subject in sorted(subjects):

        information = subject_information[subject]

        row = {
            "subject": subject,
            "split": split_assignments[subject],
            "epochs": information["epochs"]
        }

        row.update(information["class_counts"])

        writer.writerow(row)


# ============================================================
# 8. CALCULATE SPLIT-LEVEL STATISTICS
# ============================================================

split_class_counts = {
    split: {name: 0 for name in CLASSES}
    for split in SPLIT_COUNTS
}

split_epochs = {
    split: 0
    for split in SPLIT_COUNTS
}

for subject, split in split_assignments.items():

    information = subject_information[subject]

    split_epochs[split] += information["epochs"]

    for class_name in CLASSES:
        split_class_counts[split][class_name] += (
            information["class_counts"][class_name]
        )


# ============================================================
# 9. PRINT FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("DATASET SPLIT SUMMARY")
print("=" * 70)

print(f"Random seed: {SEED}")

for split in SPLIT_COUNTS:

    print(f"\n{split.upper()}")

    print(
        "Subjects:",
        SPLIT_COUNTS[split]
    )

    print(
        "Epochs:",
        split_epochs[split]
    )

    for class_name in CLASSES:
        print(
            f"{class_name}: "
            f"{split_class_counts[split][class_name]}"
        )

print("\nTOTAL SUBJECTS:", total_subjects)

print("Train:", len(train_set))
print("Validation:", len(validation_set))
print("Test:", len(test_set))

print("\nSubject overlap:")
print("Train vs Validation:", len(train_set & validation_set))
print("Train vs Test:", len(train_set & test_set))
print("Validation vs Test:", len(validation_set & test_set))

print("\nSplit manifest saved at:")
print(OUTPUT_FILE)

print("\nSUCCESS: Participant-wise splits created.")

print("=" * 70)
