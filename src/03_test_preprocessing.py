
from pathlib import Path
from collections import Counter

import mne
import numpy as np


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "files"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "preprocessing_test"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUBJECT = "S001"
RUN = 4

TARGET_SFREQ = 128
LOW_FREQ = 1.0
HIGH_FREQ = 40.0

TMIN = 0.0
TMAX = 4.0

EDF_FILE = (
    RAW_DATA_DIR
    / SUBJECT
    / f"{SUBJECT}R{RUN:02d}.edf"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / f"{SUBJECT}R{RUN:02d}_preprocessed.npz"
)

RUN_MAPPING = {
    4: {"T1": "left_hand", "T2": "right_hand"},
    8: {"T1": "left_hand", "T2": "right_hand"},
    12: {"T1": "left_hand", "T2": "right_hand"},
    6: {"T1": "both_hands", "T2": "both_feet"},
    10: {"T1": "both_hands", "T2": "both_feet"},
    14: {"T1": "both_hands", "T2": "both_feet"}
}

CLASSES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]


# ============================================================
# 2. VERIFY INPUT
# ============================================================

print("=" * 65)
print("NEURODECODE-BCI PREPROCESSING TEST")
print("=" * 65)

print("Subject:", SUBJECT)
print("Run:", RUN)
print("Input:", EDF_FILE)

if RUN not in RUN_MAPPING:
    raise ValueError(f"Unsupported run: {RUN}")

if not EDF_FILE.is_file():
    raise FileNotFoundError(EDF_FILE)


# ============================================================
# 3. LOAD EDF
# ============================================================

raw = None
epochs = None

try:

    print("\nSTEP 1: LOADING EDF")

    raw = mne.io.read_raw_edf(
        EDF_FILE,
        preload=True,
        verbose="ERROR"
    )

    print("EDF loaded successfully.")
    print("Original sampling rate:", raw.info["sfreq"])
    print("Original channels:", len(raw.ch_names))

    if raw.info["sfreq"] <= 2 * HIGH_FREQ:
        raise ValueError(
            "Original sampling rate is too low "
            "for the selected 40 Hz filter."
        )

    # ========================================================
    # 4. SELECT EEG CHANNELS
    # ========================================================

    print("\nSTEP 2: SELECTING EEG CHANNELS")

    raw.pick("eeg")

    if len(raw.ch_names) == 0:
        raise ValueError("No EEG channels found.")

    channel_names = list(raw.ch_names)

    print("Selected EEG channels:", len(channel_names))

    # ========================================================
    # 5. BAND-PASS FILTER
    # ========================================================

    print("\nSTEP 3: APPLYING BAND-PASS FILTER")

    raw.filter(
        l_freq=LOW_FREQ,
        h_freq=HIGH_FREQ,
        method="iir",
        verbose="ERROR"
    )

    print(f"Filter applied: {LOW_FREQ}-{HIGH_FREQ} Hz")

    # ========================================================
    # 6. AVERAGE REFERENCE
    # ========================================================

    print("\nSTEP 4: APPLYING AVERAGE REFERENCE")

    raw.set_eeg_reference(
        ref_channels="average",
        projection=False,
        verbose="ERROR"
    )

    print("Average reference applied.")

    # ========================================================
    # 7. RESAMPLING
    # ========================================================

    print("\nSTEP 5: RESAMPLING")

    raw.resample(
        TARGET_SFREQ,
        npad="auto",
        verbose="ERROR"
    )

    print("New sampling rate:", raw.info["sfreq"])

    # ========================================================
    # 8. EVENT EXTRACTION
    # ========================================================

    print("\nSTEP 6: EXTRACTING EVENTS")

    events, event_id = mne.events_from_annotations(
        raw,
        event_id={"T1": 1, "T2": 2},
        verbose="ERROR"
    )

    print("Event mapping:", event_id)
    print("Total selected events:", len(events))

    if len(events) == 0:
        raise ValueError("No T1/T2 events found.")

    if "T1" not in event_id or "T2" not in event_id:
        raise ValueError("T1 or T2 annotations are missing.")

    # ========================================================
    # 9. CREATE EPOCHS
    # ========================================================

    print("\nSTEP 7: CREATING EPOCHS")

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

    print("Epoching completed.")

    # ========================================================
    # 10. EXTRACT EEG ARRAYS
    # ========================================================

    print("\nSTEP 8: EXTRACTING ARRAYS")

    X = epochs.get_data(copy=True)

    event_codes = epochs.events[:, 2]

    reverse_mapping = {
        code: name
        for name, code in event_id.items()
    }

    run_mapping = RUN_MAPPING[RUN]

    y = np.array([
        run_mapping[reverse_mapping[int(code)]]
        for code in event_codes
    ])

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite EEG values found."
        )

    if len(X) != len(y):
        raise ValueError(
            "Epoch and label counts do not match."
        )

    # ========================================================
    # 11. DATA QUALITY SUMMARY
    # ========================================================

    print("\nSTEP 9: DATASET SUMMARY")

    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Channels:", len(channel_names))
    print("Sampling rate:", TARGET_SFREQ)
    print("Time points:", X.shape[2])

    class_counts = Counter(y.tolist())

    print("\nCLASS DISTRIBUTION")

    for class_name in CLASSES:
        print(
            f"{class_name}: "
            f"{class_counts.get(class_name, 0)}"
        )

    print("\nDropped epochs:", len(epochs.drop_log) - len(epochs))

    # ========================================================
    # 12. SAVE PROCESSED DATA
    # ========================================================

    print("\nSTEP 10: SAVING PROCESSED DATA")

    np.savez_compressed(
        OUTPUT_FILE,
        X=X.astype(np.float32),
        y=y,
        subject_ids=np.array([SUBJECT] * len(y)),
        run_ids=np.array([RUN] * len(y)),
        channel_names=np.array(channel_names),
        sampling_rate=np.array(TARGET_SFREQ),
        tmin=np.array(TMIN),
        tmax=np.array(TMAX),
        classes=np.array(CLASSES)
    )

    print("Saved:", OUTPUT_FILE)

    # ========================================================
    # 13. FINAL RESULT
    # ========================================================

    print("\n" + "=" * 65)
    print("PREPROCESSING TEST COMPLETED")
    print("=" * 65)

    print("Total retained epochs:", len(X))
    print("EEG shape:", X.shape)
    print("Labels:", len(y))
    print("All values finite:", np.isfinite(X).all())

finally:

    if epochs is not None:
        del epochs

    if raw is not None:
        raw.close()
