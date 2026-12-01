
from pathlib import Path
import csv
import re
import traceback

import mne
import numpy as np


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "files"

BASELINE_DIR = ROOT / "data" / "processed" / "subjects"

EXPERIMENT_DIR = ROOT / "data" / "processed" / "experiments"

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

AUDIT_FILE = REPORT_DIR / "preprocessing_experiments_audit.csv"

SUBJECT_PATTERN = re.compile(r"^S\d{3}$")

RUNS = [4, 6, 8, 10, 12, 14]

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

EXPERIMENTS = {
    "EXP2_8_30Hz_0_4s": {
        "low": 8.0,
        "high": 30.0,
        "tmin": 0.0,
        "tmax": 4.0
    },
    "EXP3_1_40Hz_05_25s": {
        "low": 1.0,
        "high": 40.0,
        "tmin": 0.5,
        "tmax": 2.5
    },
    "EXP4_8_30Hz_05_25s": {
        "low": 8.0,
        "high": 30.0,
        "tmin": 0.5,
        "tmax": 2.5
    }
}


# ============================================================
# 2. FIND SUBJECTS
# ============================================================

print("=" * 70)
print("PREPROCESSING EXPERIMENTS")
print("=" * 70)

if not RAW_DIR.exists():
    raise FileNotFoundError(RAW_DIR)

if not BASELINE_DIR.exists():
    raise FileNotFoundError(BASELINE_DIR)

subject_folders = sorted(
    folder
    for folder in RAW_DIR.iterdir()
    if folder.is_dir()
    and SUBJECT_PATTERN.fullmatch(folder.name)
)

if len(subject_folders) != 109:
    raise ValueError(
        f"Expected 109 subjects, found {len(subject_folders)}."
    )

print("Subjects discovered:", len(subject_folders))


# ============================================================
# 3. LOAD REFERENCE CHANNEL ORDER
# ============================================================

reference_file = BASELINE_DIR / "S001_preprocessed.npz"

if not reference_file.exists():
    raise FileNotFoundError(reference_file)

with np.load(
    reference_file,
    allow_pickle=False
) as reference:

    canonical_channels = reference["channel_names"].tolist()

print("Reference EEG channels:", len(canonical_channels))


# ============================================================
# 4. INITIALISE AUDIT
# ============================================================

audit_rows = []

for experiment_name, settings in EXPERIMENTS.items():

    print("\n" + "=" * 70)
    print("EXPERIMENT:", experiment_name)
    print("Filter:", settings["low"], "-", settings["high"], "Hz")
    print("Epoch:", settings["tmin"], "-", settings["tmax"], "seconds")
    print("=" * 70)

    experiment_output = (
        EXPERIMENT_DIR / experiment_name / "subjects"
    )

    experiment_output.mkdir(
        parents=True,
        exist_ok=True
    )

    total_epochs = 0
    successful_subjects = 0
    failed_subjects = 0

    for index, subject_folder in enumerate(
        subject_folders, start=1
    ):

        subject = subject_folder.name

        print(
            f"\n[{index}/{len(subject_folders)}] "
            f"Processing {subject}"
        )

        all_X = []
        all_y = []
        all_run_ids = []

        subject_failed = False

        for run in RUNS:

            filepath = (
                subject_folder
                / f"{subject}R{run:02d}.edf"
            )

            raw = None
            epochs = None

            try:

                if not filepath.is_file():
                    raise FileNotFoundError(filepath)

                raw = mne.io.read_raw_edf(
                    filepath,
                    preload=True,
                    verbose="ERROR"
                )

                original_sfreq = float(raw.info["sfreq"])

                if original_sfreq <= 2 * settings["high"]:
                    raise ValueError(
                        "Sampling rate too low for filter."
                    )

                # Select EEG channels.
                raw.pick("eeg")

                if list(raw.ch_names) != canonical_channels:
                    raise ValueError(
                        "Channel names/order mismatch."
                    )

                # Band-pass filtering.
                raw.filter(
                    l_freq=settings["low"],
                    h_freq=settings["high"],
                    method="iir",
                    verbose="ERROR"
                )

                # Average reference.
                raw.set_eeg_reference(
                    ref_channels="average",
                    projection=False,
                    verbose="ERROR"
                )

                # Resample.
                raw.resample(
                    TARGET_SFREQ,
                    npad="auto",
                    verbose="ERROR"
                )

                # Extract T1 and T2.
                events, event_id = mne.events_from_annotations(
                    raw,
                    event_id={"T1": 1, "T2": 2},
                    verbose="ERROR"
                )

                if (
                    "T1" not in event_id
                    or "T2" not in event_id
                    or len(events) == 0
                ):
                    raise ValueError(
                        "Missing T1/T2 events."
                    )

                # Epoching.
                epochs = mne.Epochs(
                    raw,
                    events,
                    event_id=event_id,
                    tmin=settings["tmin"],
                    tmax=settings["tmax"],
                    baseline=None,
                    preload=True,
                    reject_by_annotation=True,
                    verbose="ERROR"
                )

                if len(epochs) == 0:
                    raise ValueError("No epochs retained.")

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
                        "Non-finite EEG values found."
                    )

                expected_samples = int(
                    round(
                        (settings["tmax"] - settings["tmin"])
                        * TARGET_SFREQ
                    )
                ) + 1

                if X.shape[2] != expected_samples:
                    raise ValueError(
                        f"Expected {expected_samples} samples, "
                        f"found {X.shape[2]}."
                    )

                all_X.append(X.astype(np.float32))
                all_y.append(y)

                all_run_ids.append(
                    np.full(len(y), run, dtype=np.int16)
                )

            except Exception as error:

                subject_failed = True

                print(
                    f"ERROR {subject} Run {run}: {error}"
                )

                traceback.print_exc()

            finally:

                if epochs is not None:
                    del epochs

                if raw is not None:
                    raw.close()

        # Save only if every run succeeded.
        if subject_failed or len(all_X) != len(RUNS):

            failed_subjects += 1

            audit_rows.append({
                "experiment": experiment_name,
                "subject": subject,
                "status": "FAILED",
                "epochs": 0,
                "error": "One or more runs failed."
            })

            continue

        # Combine six runs.
        X_subject = np.concatenate(all_X, axis=0)
        y_subject = np.concatenate(all_y, axis=0)
        run_ids = np.concatenate(all_run_ids, axis=0)

        subject_ids = np.full(
            len(y_subject),
            subject,
            dtype="<U4"
        )

        # Save experiment-specific output.
        output_file = (
            experiment_output
            / f"{subject}_preprocessed.npz"
        )

        np.savez_compressed(
            output_file,
            X=X_subject,
            y=y_subject,
            subject_ids=subject_ids,
            run_ids=run_ids,
            channel_names=np.array(canonical_channels),
            sampling_rate=np.array(TARGET_SFREQ),
            tmin=np.array(settings["tmin"]),
            tmax=np.array(settings["tmax"]),
            low_freq=np.array(settings["low"]),
            high_freq=np.array(settings["high"]),
            classes=np.array(CLASSES)
        )

        successful_subjects += 1
        total_epochs += len(y_subject)

        audit_rows.append({
            "experiment": experiment_name,
            "subject": subject,
            "status": "SUCCESS",
            "epochs": len(y_subject),
            "error": ""
        })

        print(
            f"Saved {subject}: "
            f"{X_subject.shape}, "
            f"epochs={len(y_subject)}"
        )

    print("\nEXPERIMENT SUMMARY")
    print("Successful subjects:", successful_subjects)
    print("Failed subjects:", failed_subjects)
    print("Total epochs:", total_epochs)


# ============================================================
# 5. SAVE EXPERIMENT AUDIT
# ============================================================

fieldnames = [
    "experiment",
    "subject",
    "status",
    "epochs",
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
# 6. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("ALL PREPROCESSING EXPERIMENTS FINISHED")
print("=" * 70)

print("EXP1 baseline:", BASELINE_DIR)

for experiment_name in EXPERIMENTS:

    print(
        experiment_name,
        "->",
        EXPERIMENT_DIR / experiment_name / "subjects"
    )

print("\nAudit saved:", AUDIT_FILE)

print("=" * 70)
