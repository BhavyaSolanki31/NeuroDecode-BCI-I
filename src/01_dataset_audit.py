
from pathlib import Path
import csv
import re


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "files"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = REPORT_DIR / "dataset_inventory.csv"

EXPECTED_RUNS = [4, 6, 8, 10, 12, 14]

SUBJECT_PATTERN = re.compile(r"^S\d{3}$")


# ============================================================
# 2. VERIFY RAW DATA DIRECTORY
# ============================================================

print("=" * 65)
print("NEURODECODE-BCI DATASET AUDIT")
print("=" * 65)

print("Project root:", PROJECT_ROOT)
print("Raw dataset:", RAW_DATA_DIR)

if not RAW_DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {RAW_DATA_DIR}"
    )


# ============================================================
# 3. FIND SUBJECT FOLDERS
# ============================================================

subject_folders = sorted(
    folder
    for folder in RAW_DATA_DIR.iterdir()
    if folder.is_dir()
    and SUBJECT_PATTERN.fullmatch(folder.name)
)

if not subject_folders:
    raise FileNotFoundError(
        "No valid subject folders found."
    )

print("\nSubjects found:", len(subject_folders))


# ============================================================
# 4. INSPECT EDF FILES
# ============================================================

inventory = []

total_expected = 0
total_found = 0
total_missing = 0

for folder in subject_folders:

    subject = folder.name

    for run in EXPECTED_RUNS:

        filename = f"{subject}R{run:02d}.edf"
        filepath = folder / filename

        total_expected += 1

        exists = filepath.is_file()

        if exists:
            total_found += 1
            status = "FOUND"
            file_size = filepath.stat().st_size
        else:
            total_missing += 1
            status = "MISSING"
            file_size = 0

        inventory.append({
            "subject": subject,
            "run": run,
            "filename": filename,
            "status": status,
            "file_size_bytes": file_size
        })

        print(
            f"{subject} | Run {run:02d} | {status}"
        )


# ============================================================
# 5. SAVE INVENTORY REPORT
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "subject",
            "run",
            "filename",
            "status",
            "file_size_bytes"
        ]
    )

    writer.writeheader()
    writer.writerows(inventory)


# ============================================================
# 6. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("DATASET AUDIT SUMMARY")
print("=" * 65)

print("Subjects:", len(subject_folders))
print("Expected EDF files:", total_expected)
print("Files found:", total_found)
print("Files missing:", total_missing)

print("\nInventory saved at:")
print(OUTPUT_FILE)

print("=" * 65)
