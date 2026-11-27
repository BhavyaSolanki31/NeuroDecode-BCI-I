
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed" / "subjects"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

ATOL = 1e-6

KEYS_TO_COMPARE = [
    "X",
    "y",
    "subject_ids",
    "run_ids",
    "channel_names",
    "sampling_rate"
]

# --------------------------------------------------
# COMPARISON FUNCTION
# --------------------------------------------------

def compare_arrays(original, processed, key):

    result = {
        "key": key,
        "same_shape": original.shape == processed.shape,
        "same_values": False,
        "max_absolute_difference": np.nan,
        "mean_absolute_difference": np.nan,
        "status": "UNKNOWN"
    }

    if original.shape != processed.shape:
        result["status"] = "SHAPE_MISMATCH"
        return result

    if np.issubdtype(original.dtype, np.number) and \
       np.issubdtype(processed.dtype, np.number):

        if not (
            np.isfinite(original).all()
            and np.isfinite(processed).all()
        ):
            result["status"] = "NON_FINITE_VALUES"
            return result

        difference = np.abs(
            original.astype(np.float64)
            - processed.astype(np.float64)
        )

        result["max_absolute_difference"] = float(
            difference.max()
        )

        result["mean_absolute_difference"] = float(
            difference.mean()
        )

        same = np.allclose(
            original,
            processed,
            rtol=0,
            atol=ATOL
        )

    else:
        same = np.array_equal(original, processed)

    result["same_values"] = bool(same)

    result["status"] = (
        "IDENTICAL"
        if same
        else "DIFFERENT_VALUES"
    )

    return result


# --------------------------------------------------
# FIND ORIGINAL FILES
# --------------------------------------------------

original_files = sorted(
    p for p in DATA_DIR.glob("S*.npz")
    if "_preprocessed" not in p.stem
)

if not original_files:
    raise FileNotFoundError(
        f"No original NPZ files found in {DATA_DIR}"
    )

subject_results = []
key_results = []

print("=" * 65)
print("ORIGINAL VS PREPROCESSED EEG DATA COMPARISON")
print("=" * 65)

# --------------------------------------------------
# COMPARE EACH PARTICIPANT
# --------------------------------------------------

for original_path in original_files:

    subject = original_path.stem

    processed_path = (
        DATA_DIR / f"{subject}_preprocessed.npz"
    )

    if not processed_path.exists():

        subject_results.append({
            "subject": subject,
            "status": "MISSING_PREPROCESSED_FILE"
        })

        continue

    with np.load(
        original_path,
        allow_pickle=True
    ) as original_data:

        original = {
            key: original_data[key].copy()
            for key in original_data.files
        }

    with np.load(
        processed_path,
        allow_pickle=True
    ) as processed_data:

        processed = {
            key: processed_data[key].copy()
            for key in processed_data.files
        }

    common_keys = (
        set(original.keys())
        & set(processed.keys())
    )

    subject_key_results = []

    for key in KEYS_TO_COMPARE:

        if key not in common_keys:
            key_results.append({
                "subject": subject,
                "key": key,
                "status": "MISSING_KEY"
            })
            subject_key_results.append(False)
            continue

        comparison = compare_arrays(
            original[key],
            processed[key],
            key
        )

        comparison["subject"] = subject

        key_results.append(comparison)

        subject_key_results.append(
            comparison["status"] == "IDENTICAL"
        )

    all_identical = all(subject_key_results)

    subject_results.append({
        "subject": subject,
        "status": (
            "ALL_COMMON_DATA_IDENTICAL"
            if all_identical
            else "DATA_DIFFERENCES_FOUND"
        ),
        "original_keys": len(original),
        "processed_keys": len(processed),
        "extra_processed_keys": ",".join(
            sorted(set(processed) - set(original))
        )
    })

    print(
        f"{subject}: "
        f"{'PASS' if all_identical else 'CHECK'}"
    )

# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

subject_df = pd.DataFrame(subject_results)
key_df = pd.DataFrame(key_results)

subject_report = REPORT_DIR / "npz_subject_comparison.csv"
key_report = REPORT_DIR / "npz_key_comparison.csv"

subject_df.to_csv(subject_report, index=False)
key_df.to_csv(key_report, index=False)

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("COMPARISON SUMMARY")
print("=" * 65)

print("Original files:", len(original_files))

if "status" in subject_df.columns:

    print(
        "All common data identical:",
        (subject_df["status"] == "ALL_COMMON_DATA_IDENTICAL").sum()
    )

    print(
        "Differences found:",
        (subject_df["status"] == "DATA_DIFFERENCES_FOUND").sum()
    )

    print(
        "Missing processed files:",
        (subject_df["status"] == "MISSING_PREPROCESSED_FILE").sum()
    )

if not key_df.empty:

    print("\nKEY-WISE SUMMARY")

    print(
        key_df.groupby(
            ["key", "status"]
        ).size().to_string()
    )

print("\nREPORTS SAVED")

print(subject_report)
print(key_report)

print("\nNo original or preprocessed files were modified.")

print("=" * 65)
