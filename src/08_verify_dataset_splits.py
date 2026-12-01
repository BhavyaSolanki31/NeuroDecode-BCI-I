
from pathlib import Path
from collections import Counter, defaultdict
import csv

import numpy as np


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "subjects"

REPORT_DIR = PROJECT_ROOT / "reports"

SPLIT_FILE = REPORT_DIR / "subject_splits.csv"

OUTPUT_FILE = REPORT_DIR / "split_verification.txt"

CLASSES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]

EXPECTED_COUNTS = {
    "train": 76,
    "validation": 16,
    "test": 17
}

EXPECTED_TOTAL = 109


# ============================================================
# 2. CHECK INPUT FILES
# ============================================================

print("=" * 70)
print("NEURODECODE-BCI SPLIT VERIFICATION")
print("=" * 70)

if not SPLIT_FILE.is_file():
    raise FileNotFoundError(SPLIT_FILE)

if not DATA_DIR.is_dir():
    raise FileNotFoundError(DATA_DIR)


# ============================================================
# 3. READ SPLIT MANIFEST
# ============================================================

with open(
    SPLIT_FILE,
    "r",
    newline="",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    required_columns = {
        "subject",
        "split",
        "epochs",
        *CLASSES
    }

    if not required_columns.issubset(reader.fieldnames or []):
        raise ValueError(
            "Split CSV is missing required columns."
        )

    rows = list(reader)


if not rows:
    raise ValueError("Split manifest is empty.")


# ============================================================
# 4. CHECK DUPLICATES AND ASSIGNMENTS
# ============================================================

subjects = [row["subject"] for row in rows]

if len(subjects) != len(set(subjects)):
    raise ValueError("Duplicate subject assignments found.")

split_subjects = {
    "train": set(),
    "validation": set(),
    "test": set()
}

for row in rows:

    subject = row["subject"]
    split = row["split"]

    if split not in split_subjects:
        raise ValueError(
            f"Invalid split assignment: {split}"
        )

    split_subjects[split].add(subject)


# ============================================================
# 5. VERIFY PARTICIPANT COUNTS
# ============================================================

print("\nPARTICIPANT COUNTS")

for split, expected in EXPECTED_COUNTS.items():

    actual = len(split_subjects[split])

    print(
        f"{split}: {actual} "
        f"(expected: {expected})"
    )

    if actual != expected:
        raise ValueError(
            f"Incorrect participant count in {split}."
        )

if len(subjects) != EXPECTED_TOTAL:
    raise ValueError(
        f"Expected {EXPECTED_TOTAL} subjects, "
        f"found {len(subjects)}."
    )


# ============================================================
# 6. VERIFY NO SUBJECT OVERLAP
# ============================================================

train = split_subjects["train"]
validation = split_subjects["validation"]
test = split_subjects["test"]

overlap_train_validation = train & validation
overlap_train_test = train & test
overlap_validation_test = validation & test

print("\nSUBJECT OVERLAP")

print(
    "Train vs Validation:",
    len(overlap_train_validation)
)

print(
    "Train vs Test:",
    len(overlap_train_test)
)

print(
    "Validation vs Test:",
    len(overlap_validation_test)
)

if (
    overlap_train_validation
    or overlap_train_test
    or overlap_validation_test
):
    raise ValueError("Participant leakage detected.")


# ============================================================
# 7. VERIFY SUBJECT FILES AND EPOCH COUNTS
# ============================================================

split_epochs = Counter()

split_class_counts = {
    split: Counter()
    for split in EXPECTED_COUNTS
}

split_subject_epochs = defaultdict(dict)

for row in rows:

    subject = row["subject"]
    split = row["split"]

    file_path = (
        DATA_DIR / f"{subject}_preprocessed.npz"
    )

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    with np.load(
        file_path,
        allow_pickle=False
    ) as data:

        X = data["X"]
        y = data["y"]
        subject_ids = data["subject_ids"]

    if len(X) != len(y):
        raise ValueError(
            f"Epoch/label mismatch: {subject}"
        )

    if not np.all(subject_ids == subject):
        raise ValueError(
            f"Incorrect subject IDs: {subject}"
        )

    manifest_epochs = int(row["epochs"])

    if len(y) != manifest_epochs:
        raise ValueError(
            f"Epoch count mismatch for {subject}: "
            f"manifest={manifest_epochs}, actual={len(y)}"
        )

    actual_class_counts = Counter(y.tolist())

    for class_name in CLASSES:

        manifest_count = int(row[class_name])

        actual_count = actual_class_counts.get(
            class_name, 0
        )

        if manifest_count != actual_count:
            raise ValueError(
                f"Class count mismatch for {subject}, "
                f"{class_name}"
            )

        split_class_counts[split][class_name] += actual_count

    split_epochs[split] += len(y)

    split_subject_epochs[split][subject] = len(y)


# ============================================================
# 8. CLASS BALANCE REPORT
# ============================================================

print("\nSPLIT CLASS DISTRIBUTION")

for split in EXPECTED_COUNTS:

    print(f"\n{split.upper()}")

    total = split_epochs[split]

    print("Subjects:", len(split_subjects[split]))
    print("Epochs:", total)

    for class_name in CLASSES:

        count = split_class_counts[split][class_name]

        percentage = (
            count / total * 100
            if total > 0 else 0
        )

        print(
            f"{class_name}: {count} "
            f"({percentage:.2f}%)"
        )

        if count == 0:
            raise ValueError(
                f"{class_name} is missing from {split}."
            )


# ============================================================
# 9. CHECK OVERALL EPOCH TOTAL
# ============================================================

total_epochs = sum(split_epochs.values())

print("\nOVERALL EPOCH TOTAL:", total_epochs)

if total_epochs != 9795:
    print(
        "WARNING: Overall epoch total differs "
        "from the expected current total of 9795."
    )


# ============================================================
# 10. SAVE VERIFICATION REPORT
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write("NEURODECODE-BCI SPLIT VERIFICATION\n")
    file.write("=" * 55 + "\n")

    file.write(f"Total subjects: {len(subjects)}\n")
    file.write(f"Total epochs: {total_epochs}\n")

    for split in EXPECTED_COUNTS:

        file.write(f"\n{split.upper()}\n")

        file.write(
            f"Subjects: {len(split_subjects[split])}\n"
        )

        file.write(
            f"Epochs: {split_epochs[split]}\n"
        )

        for class_name in CLASSES:

            file.write(
                f"{class_name}: "
                f"{split_class_counts[split][class_name]}\n"
            )

    file.write("\nSUBJECT OVERLAP\n")

    file.write(
        f"Train-validation: "
        f"{len(overlap_train_validation)}\n"
    )

    file.write(
        f"Train-test: {len(overlap_train_test)}\n"
    )

    file.write(
        f"Validation-test: "
        f"{len(overlap_validation_test)}\n"
    )

    file.write("\nVERIFICATION COMPLETED\n")


# ============================================================
# 11. FINAL RESULT
# ============================================================

print("\n" + "=" * 70)
print("SPLIT VERIFICATION COMPLETED")
print("=" * 70)

print("Duplicate subjects: 0")
print("Participant overlap: 0")
print("Manifest and NPZ counts: MATCHED")
print("All four classes present in every split.")

print("\nReport saved:", OUTPUT_FILE)

print("\nSUCCESS: Split integrity verified.")

print("=" * 70)
