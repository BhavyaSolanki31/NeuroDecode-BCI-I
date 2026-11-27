
from pathlib import Path
import pandas as pd

# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed" / "subjects"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================================
# CHECK DATA DIRECTORY
# ==========================================================

print("=" * 65)
print("EEG TRAINING FILE SELECTION AUDIT")
print("=" * 65)

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATA_DIR}"
    )

# Original files: S001.npz, S002.npz, etc.
original_files = sorted([
    p for p in DATA_DIR.glob("S*.npz")
    if not p.stem.endswith("_preprocessed")
])

# Preprocessed files: S001_preprocessed.npz, etc.
preprocessed_files = sorted(
    DATA_DIR.glob("S*_preprocessed.npz")
)

all_files = sorted(DATA_DIR.glob("*.npz"))

# ==========================================================
# EXTRACT PARTICIPANT IDS
# ==========================================================

original_ids = {
    p.stem for p in original_files
}

preprocessed_ids = {
    p.stem.replace("_preprocessed", "")
    for p in preprocessed_files
}

matching_ids = original_ids & preprocessed_ids

original_only = original_ids - preprocessed_ids
preprocessed_only = preprocessed_ids - original_ids

# ==========================================================
# DISPLAY SUMMARY
# ==========================================================

print("\nSTEP 1: FILE COUNTS")

print("Dataset directory:", DATA_DIR)
print("Total NPZ files:", len(all_files))
print("Original files:", len(original_files))
print("Preprocessed files:", len(preprocessed_files))

print("\nSTEP 2: PARTICIPANT PAIRING")

print("Matching participant pairs:", len(matching_ids))
print("Original-only participants:", len(original_only))
print("Preprocessed-only participants:", len(preprocessed_only))

if original_only:
    print("\nOriginal-only IDs:")
    print(sorted(original_only))

if preprocessed_only:
    print("\nPreprocessed-only IDs:")
    print(sorted(preprocessed_only))

# ==========================================================
# BUILD PARTICIPANT REPORT
# ==========================================================

participant_rows = []

all_subjects = sorted(
    original_ids | preprocessed_ids
)

for subject in all_subjects:

    original_exists = subject in original_ids
    preprocessed_exists = subject in preprocessed_ids

    if original_exists and preprocessed_exists:
        status = "BOTH_FILES_PRESENT"

    elif original_exists:
        status = "ORIGINAL_ONLY"

    else:
        status = "PREPROCESSED_ONLY"

    participant_rows.append({
        "subject": subject,
        "original_exists": original_exists,
        "preprocessed_exists": preprocessed_exists,
        "status": status
    })

participant_df = pd.DataFrame(participant_rows)

participant_report = (
    REPORT_DIR / "training_file_selection_audit.csv"
)

participant_df.to_csv(
    participant_report,
    index=False
)

# ==========================================================
# CHECK DUPLICATE FILE SELECTION RISK
# ==========================================================

print("\nSTEP 3: DUPLICATE LOADING RISK")

print(
    "Participants with both versions:",
    len(matching_ids)
)

if len(matching_ids) > 0:
    print(
        "WARNING: Loading both file versions together "
        "could duplicate EEG trials."
    )
else:
    print("No matching original/preprocessed pairs found.")

# ==========================================================
# VERIFY EXPECTED DATASET STRUCTURE
# ==========================================================

print("\nSTEP 4: STRUCTURE CHECK")

expected_participants = 109

print(
    "Expected participants:",
    expected_participants
)

print(
    "Original participant count:",
    len(original_ids)
)

print(
    "Preprocessed participant count:",
    len(preprocessed_ids)
)

if (
    len(original_ids) == expected_participants
    and len(preprocessed_ids) == expected_participants
    and original_ids == preprocessed_ids
):
    print("STRUCTURE: PASS")
    print("All expected participants have both versions.")

else:
    print("STRUCTURE: CHECK REQUIRED")
    print("Participant counts or IDs differ from expectations.")

# ==========================================================
# SAVE SUMMARY REPORT
# ==========================================================

summary_path = REPORT_DIR / "training_file_selection_summary.txt"

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("EEG TRAINING FILE SELECTION AUDIT\n")
    file.write("=" * 55 + "\n")

    file.write(f"Total NPZ files: {len(all_files)}\n")
    file.write(f"Original files: {len(original_files)}\n")
    file.write(f"Preprocessed files: {len(preprocessed_files)}\n")

    file.write(f"Matching pairs: {len(matching_ids)}\n")
    file.write(f"Original-only: {len(original_only)}\n")
    file.write(f"Preprocessed-only: {len(preprocessed_only)}\n")

    file.write("\nBoth versions must not be loaded together.\n")
    file.write(
        "This audit checks file selection only; "
        "it does not establish which version is scientifically preferable.\n"
    )

# ==========================================================
# FINAL RESULT
# ==========================================================

print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("=" * 65)

print("Participant report:")
print(participant_report)

print("\nSummary report:")
print(summary_path)

print("\nNo dataset files were modified.")

print("=" * 65)
giv