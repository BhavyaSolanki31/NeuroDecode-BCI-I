
from pathlib import Path
from collections import Counter
import numpy as np
import mne


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "files"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SUBJECT = "S001"
RUN = 4

EDF_FILE = (
    RAW_DATA_DIR
    / SUBJECT
    / f"{SUBJECT}R{RUN:02d}.edf"
)

OUTPUT_FILE = (
    REPORT_DIR / f"eeg_inspection_{SUBJECT}R{RUN:02d}.txt"
)


# ============================================================
# 2. CHECK EDF FILE
# ============================================================

print("=" * 65)
print("NEURODECODE-BCI EEG INSPECTION")
print("=" * 65)

print("EDF file:", EDF_FILE)

if not EDF_FILE.is_file():
    raise FileNotFoundError(
        f"EDF file not found: {EDF_FILE}"
    )


# ============================================================
# 3. READ EDF RECORDING
# ============================================================

print("\nReading EDF recording...")

raw = None

try:

    raw = mne.io.read_raw_edf(
        str(EDF_FILE),
        preload=False,
        verbose="ERROR"
    )

    print("EDF successfully loaded.")

    # ========================================================
    # 4. BASIC RECORDING INFORMATION
    # ========================================================

    sampling_rate = float(raw.info["sfreq"])
    channel_count = len(raw.ch_names)
    sample_count = raw.n_times

    duration = sample_count / sampling_rate

    print("\nRECORDING INFORMATION")

    print("Subject:", SUBJECT)
    print("Run:", RUN)
    print("Sampling frequency:", sampling_rate, "Hz")
    print("Number of channels:", channel_count)
    print("Number of samples:", sample_count)
    print("Duration:", round(duration, 2), "seconds")

    # ========================================================
    # 5. CHANNEL INSPECTION
    # ========================================================

    print("\nCHANNEL NAMES")

    for index, channel in enumerate(raw.ch_names, start=1):
        print(f"{index}. {channel}")

    channel_types = raw.get_channel_types()
    type_counts = dict(Counter(channel_types))

    print("\nCHANNEL TYPES")

    for channel_type, count in type_counts.items():
        print(f"{channel_type}: {count}")

    # ========================================================
    # 6. ANNOTATION INSPECTION
    # ========================================================

    annotations = raw.annotations

    annotation_names = [
        str(name).strip()
        for name in annotations.description
    ]

    annotation_counts = dict(
        Counter(annotation_names)
    )

    print("\nANNOTATIONS")

    for name, count in annotation_counts.items():
        print(f"{name}: {count}")

    # ========================================================
    # 7. EVENT EXTRACTION
    # ========================================================

    print("\nEVENT EXTRACTION")

    events, event_id = mne.events_from_annotations(
        raw,
        verbose="ERROR"
    )

    print("Event mapping:", event_id)
    print("Total extracted events:", len(events))

    event_counts = {}

    for event_name, event_code in event_id.items():

        count = int(
            np.sum(events[:, 2] == event_code)
        )

        event_counts[event_name] = count

        print(f"{event_name}: {count}")

    # ========================================================
    # 8. MOTOR IMAGERY EVENT INSPECTION
    # ========================================================

    t1_count = event_counts.get("T1", 0)
    t2_count = event_counts.get("T2", 0)

    print("\nMOTOR IMAGERY EVENTS")

    print("T1 events:", t1_count)
    print("T2 events:", t2_count)

    # ========================================================
    # 9. SAVE INSPECTION REPORT
    # ========================================================

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "NEURODECODE-BCI EEG INSPECTION REPORT\n"
        )

        file.write("=" * 55 + "\n")

        file.write(f"Subject: {SUBJECT}\n")
        file.write(f"Run: {RUN}\n")
        file.write(f"Sampling rate: {sampling_rate} Hz\n")
        file.write(f"Channels: {channel_count}\n")
        file.write(f"Samples: {sample_count}\n")
        file.write(f"Duration: {duration:.2f} seconds\n")

        file.write("\nCHANNEL NAMES\n")

        for channel in raw.ch_names:
            file.write(channel + "\n")

        file.write("\nCHANNEL TYPES\n")

        for name, count in type_counts.items():
            file.write(f"{name}: {count}\n")

        file.write("\nANNOTATIONS\n")

        for name, count in annotation_counts.items():
            file.write(f"{name}: {count}\n")

        file.write("\nEVENT MAPPING\n")

        for name, code in event_id.items():
            file.write(f"{name}: {code}\n")

        file.write(f"\nTotal events: {len(events)}\n")
        file.write(f"T1 events: {t1_count}\n")
        file.write(f"T2 events: {t2_count}\n")

    print("\nInspection report saved:", OUTPUT_FILE)

finally:

    if raw is not None:
        raw.close()


# ============================================================
# 10. FINAL STATUS
# ============================================================

print("\n" + "=" * 65)
print("EEG INSPECTION COMPLETED")
print("=" * 65)
