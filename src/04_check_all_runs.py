
from pathlib import Path
import csv
import mne


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "files"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SUBJECT = "S001"

RUN_MAPPING = {
    4: ("left_hand", "right_hand"),
    6: ("both_hands", "both_feet"),
    8: ("left_hand", "right_hand"),
    10: ("both_hands", "both_feet"),
    12: ("left_hand", "right_hand"),
    14: ("both_hands", "both_feet")
}

OUTPUT_FILE = REPORT_DIR / f"{SUBJECT}_run_audit.csv"


# ============================================================
# 2. AUDIT
# ============================================================

results = []

print("=" * 65)
print("NEURODECODE-BCI RUN AUDIT")
print("=" * 65)

for run, (t1_class, t2_class) in RUN_MAPPING.items():

    filename = f"{SUBJECT}R{run:02d}.edf"
    filepath = RAW_DIR / SUBJECT / filename

    row = {
        "subject": SUBJECT,
        "run": run,
        "filename": filename,
        "status": "",
        "sampling_rate": "",
        "channels": "",
        "t1_class": t1_class,
        "t2_class": t2_class,
        "t1_count": 0,
        "t2_count": 0,
        "error": ""
    }

    raw = None

    try:

        print(f"\nChecking {filename}")

        if not filepath.is_file():
            raise FileNotFoundError(filepath)

        raw = mne.io.read_raw_edf(
            filepath,
            preload=False,
            verbose="ERROR"
        )

        row["sampling_rate"] = raw.info["sfreq"]
        row["channels"] = len(raw.ch_names)

        events, event_id = mne.events_from_annotations(
            raw,
            verbose="ERROR"
        )

        for name, code in event_id.items():

            if name.strip() == "T1":
                row["t1_count"] = int(
                    (events[:, 2] == code).sum()
                )

            elif name.strip() == "T2":
                row["t2_count"] = int(
                    (events[:, 2] == code).sum()
                )

        if row["t1_count"] == 0 or row["t2_count"] == 0:
            row["status"] = "CHECK_EVENTS"
        else:
            row["status"] = "SUCCESS"

        print("Sampling rate:", row["sampling_rate"])
        print("Channels:", row["channels"])
        print("T1:", row["t1_count"], "->", t1_class)
        print("T2:", row["t2_count"], "->", t2_class)
        print("Status:", row["status"])

    except Exception as error:

        row["status"] = "ERROR"
        row["error"] = repr(error)

        print("ERROR:", repr(error))

    finally:

        if raw is not None:
            raw.close()

    results.append(row)


# ============================================================
# 3. SAVE REPORT
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# ============================================================
# 4. SUMMARY
# ============================================================

successful = sum(
    row["status"] == "SUCCESS"
    for row in results
)

print("\n" + "=" * 65)
print("RUN AUDIT SUMMARY")
print("=" * 65)

print("Subject:", SUBJECT)
print("Total runs:", len(results))
print("Successful runs:", successful)
print("Runs requiring inspection:", len(results) - successful)

print("Report saved:", OUTPUT_FILE)

print("=" * 65)
