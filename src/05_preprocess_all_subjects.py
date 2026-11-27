
from pathlib import Path
from collections import Counter
import csv
import re
import traceback

import mne
import numpy as np


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "files"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "subjects"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

AUDIT_FILE = REPORT_DIR / "preprocessing_audit.csv"

EXPECTED_RUNS = [4, 6, 8, 10, 12, 14]

RUN_MAPPING = {
    4: {"T1": "left_hand", "T2": "right_hand"},
    6: {"T1": "both_hands", "T2": "both_feet"},
    8: {"T1": "left_hand", "T2": "right_hand"},
    10: {"T1": "both_hands", "T2": "both_feet"},
    12: {"T1": "left_hand", "T2": "right_hand"},
    14: {"T1": "both_hands", "T2": "both_feet"}
}

CLASSES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]

TARGET_SFREQ = 128
LOW_FREQ = 1.0
HIGH_FREQ = 40.0

TMIN = 0.0
TMAX = 4.0

SUBJECT_PATTERN = re.compile(r"^S\d{3}$")


# ============================================================
# 2. FIND SUBJECTS
# ============================================================

print("=" * 70)
print("NEURODECODE-BCI FULL DATASET PREPROCESSING")
print("=" * 70)

if not RAW_DIR.exists():
    raise FileNotFoundError(
        f"Raw dataset directory not found: {RAW_DIR}"
    )

subject_folders = sorted(
    folder
    for folder in RAW_DIR.iterdir()
    if folder.is_dir()
    and SUBJECT_PATTERN.fullmatch(folder.name)
)

if not subject_folders:
    raise FileNotFoundError("No valid subject folders found.")

print("Subjects discovered:", len(subject_folders))
print("Runs per subject:", EXPECTED_RUNS)


# ============================================================
# 3. INITIALISE AUDIT VARIABLES
# ============================================================

audit_rows = []

successful_subjects = 0
failed_subjects = 0

total_epochs = 0

global_class_counts = {
    class_name: 0 for class_name in CLASSES
}

canonical_channels = None


# ============================================================
# 4. PREPROCESS EACH SUBJECT
# ============================================================

for subject_index, subject_folder in enumerate(
    subject_folders, start=1
):

    subject = subject_folder.name

    print("\n" + "=" * 70)
    print(
        f"SUBJECT {subject_index}/{len(subject_folders)}: "
        f"{subject}"
    )
    print("=" * 70)

    subject_X = []
    subject_y = []
    subject_run_ids = []

    subject_failed = False

    for run in EXPECTED_RUNS:

        filename = f"{subject}R{run:02d}.edf"
        filepath = subject_folder / filename

        row = {
            "subject": subject,
            "run": run,
            "filename": filename,
            "status": "",
            "sampling_rate_original": "",
            "channels": "",
            "t1_count": 0,
            "t2_count": 0,
            "retained_epochs": 0,
            "error": ""
        }

        raw = None
        epochs = None

        try:

            print(f"\nProcessing {filename}")

            if not filepath.is_file():
                raise FileNotFoundError(filepath)

            # ------------------------------------------------
            # LOAD EDF
            # ------------------------------------------------

            raw = mne.io.read_raw_edf(
                filepath,
                preload=True,
                verbose="ERROR"
            )

            original_sfreq = float(raw.info["sfreq"])

            row["sampling_rate_original"] = original_sfreq

            if original_sfreq <= 2 * HIGH_FREQ:
                raise ValueError(
                    "Sampling rate is too low for 40 Hz filtering."
                )

            # ------------------------------------------------
            # SELECT EEG CHANNELS
            # ------------------------------------------------

            raw.pick("eeg")

            channel_names = list(raw.ch_names)

            row["channels"] = len(channel_names)

            if len(channel_names) == 0:
                raise ValueError("No EEG channels found.")

            # Establish and verify consistent channel order.
            if canonical_channels is None:
                canonical_channels = channel_names.copy()

            if channel_names != canonical_channels:
                raise ValueError(
                    "EEG channel names/order differ from "
                    "the reference recording."
                )

            # ------------------------------------------------
            # FILTERING
            # ------------------------------------------------

            raw.filter(
                l_freq=LOW_FREQ,
                h_freq=HIGH_FREQ,
                method="iir",
                verbose="ERROR"
            )

            # ------------------------------------------------
            # AVERAGE REFERENCE
            # ------------------------------------------------

            raw.set_eeg_reference(
                ref_channels="average",
                projection=False,
                verbose="ERROR"
            )

            # ------------------------------------------------
            # RESAMPLING
            # ------------------------------------------------

            raw.resample(
                TARGET_SFREQ,
                npad="auto",
                verbose="ERROR"
            )

            # ------------------------------------------------
            # EVENT EXTRACTION
            # ------------------------------------------------

            events, event_id = mne.events_from_annotations(
                raw,
                event_id={"T1": 1, "T2": 2},
                verbose="ERROR"
            )

            if "T1" not in event_id or "T2" not in event_id:
                raise ValueError(
                    "T1 or T2 annotations missing."
                )

            if len(events) == 0:
                raise ValueError("No T1/T2 events found.")

            t1_code = event_id["T1"]
            t2_code = event_id["T2"]

            row["t1_count"] = int(
                np.sum(events[:, 2] == t1_code)
            )

            row["t2_count"] = int(
                np.sum(events[:, 2] == t2_code)
            )

            if row["t1_count"] == 0 or row["t2_count"] == 0:
                raise ValueError(
                    "One or both event types have zero occurrences."
                )

            # ------------------------------------------------
            # CREATE EPOCHS
            # ------------------------------------------------

            epochs = mne.Epochs(
                raw,
                events,
                event_id=event_id,
                tmin=TMIN,
                tmax=TMAX,
                baseline=None,
                preload=True,
                reject_by_annotation=True,
                verbose="ERROR"
            )

            if len(epochs) == 0:
                raise ValueError("No epochs retained.")

            # ------------------------------------------------
            # EXTRACT EEG DATA AND LABELS
            # ------------------------------------------------

            X = epochs.get_data(copy=True)

            reverse_mapping = {
                code: name
                for name, code in event_id.items()
            }

            run_mapping = RUN_MAPPING[run]

            y = np.array([
                run_mapping[reverse_mapping[int(code)]]
                for code in epochs.events[:, 2]
            ])

            if not np.isfinite(X).all():
                raise ValueError(
                    "Non-finite values found in EEG data."
                )

            expected_time_points = int(
                round((TMAX - TMIN) * TARGET_SFREQ) + 1
            )

            if X.shape[1] != len(canonical_channels):
                raise ValueError("Unexpected channel dimension.")

            if X.shape[2] != expected_time_points:
                raise ValueError(
                    f"Unexpected time dimension: {X.shape[2]}"
                )

            # ------------------------------------------------
            # STORE RUN DATA
            # ------------------------------------------------

            subject_X.append(X.astype(np.float32))
            subject_y.append(y)

            subject_run_ids.append(
                np.full(len(y), run, dtype=np.int16)
            )

            row["retained_epochs"] = len(X)
            row["status"] = "SUCCESS"

            print("Original sampling rate:", original_sfreq)
            print("Channels:", len(channel_names))
            print("T1 events:", row["t1_count"])
            print("T2 events:", row["t2_count"])
            print("Retained epochs:", len(X))

        except Exception as error:

            subject_failed = True

            row["status"] = "ERROR"
            row["error"] = repr(error)

            print("ERROR:", repr(error))

            traceback.print_exc()

        finally:

            if epochs is not None:
                del epochs

            if raw is not None:
                raw.close()

        audit_rows.append(row)

    # ========================================================
    # 5. SAVE SUBJECT ONLY IF ALL RUNS SUCCEEDED
    # ========================================================

    if subject_failed or len(subject_X) != len(EXPECTED_RUNS):

        failed_subjects += 1

        print(
            f"\nSUBJECT {subject} NOT SAVED: "
            "one or more runs failed."
        )

        continue

    X_subject = np.concatenate(subject_X, axis=0)
    y_subject = np.concatenate(subject_y, axis=0)

    run_ids = np.concatenate(subject_run_ids, axis=0)

    subject_ids = np.full(
        len(y_subject),
        subject,
        dtype="<U4"
    )

    if not (
        len(X_subject)
        == len(y_subject)
        == len(run_ids)
        == len(subject_ids)
    ):
        raise ValueError(
            f"Array length mismatch for {subject}"
        )

    # ========================================================
    # 6. SAVE SUBJECT FILE
    # ========================================================

    output_file = (
        OUTPUT_DIR / f"{subject}_preprocessed.npz"
    )

    np.savez_compressed(
        output_file,
        X=X_subject,
        y=y_subject,
        subject_ids=subject_ids,
        run_ids=run_ids,
        channel_names=np.array(canonical_channels),
        sampling_rate=np.array(TARGET_SFREQ),
        tmin=np.array(TMIN),
        tmax=np.array(TMAX),
        classes=np.array(CLASSES)
    )

    successful_subjects += 1
    total_epochs += len(y_subject)

    subject_counts = Counter(y_subject.tolist())

    for class_name in CLASSES:
        global_class_counts[class_name] += (
            subject_counts.get(class_name, 0)
        )

    print("\nSUBJECT SAVED:", output_file)
    print("Total subject epochs:", len(X_subject))
    print("Subject EEG shape:", X_subject.shape)


# ============================================================
# 7. SAVE AUDIT CSV
# ============================================================

fieldnames = [
    "subject",
    "run",
    "filename",
    "status",
    "sampling_rate_original",
    "channels",
    "t1_count",
    "t2_count",
    "retained_epochs",
    "error"
]

with open(
    AUDIT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(audit_rows)


# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FULL PREPROCESSING SUMMARY")
print("=" * 70)

print("Subjects discovered:", len(subject_folders))
print("Successful subjects:", successful_subjects)
print("Failed subjects:", failed_subjects)

print("Total retained epochs:", total_epochs)

print("\nGLOBAL CLASS DISTRIBUTION")

for class_name in CLASSES:
    print(
        f"{class_name}: "
        f"{global_class_counts[class_name]}"
    )

print("\nPreprocessing audit:", AUDIT_FILE)
print("Processed subject files:", OUTPUT_DIR)

print("=" * 70)

if failed_subjects > 0:
    print(
        "WARNING: Inspect the audit CSV before continuing."
    )
else:
    print(
        "SUCCESS: All discovered subjects were processed."
    )
