
from pathlib import Path
import csv
import gc
import time

import joblib
import numpy as np

from mne.decoding import CSP

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "subjects"
SPLIT_FILE = ROOT / "reports" / "subject_splits.csv"

MODEL_DIR = ROOT / "models" / "CSP_SVM"
RESULT_DIR = ROOT / "results" / "CSP_SVM"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "csp_svm_exp1.joblib"

METRICS_FILE = RESULT_DIR / "validation_metrics.csv"
CONFUSION_FILE = RESULT_DIR / "confusion_matrix.csv"
PREDICTIONS_FILE = RESULT_DIR / "validation_predictions.csv"
REPORT_FILE = RESULT_DIR / "classification_report.txt"

CLASSES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]

EXPECTED_CHANNELS = 64
EXPECTED_SAMPLES = 513
EXPECTED_SFREQ = 128

N_COMPONENTS = 8

EXPERIMENT_NAME = "EXP1_1_40Hz_0_4s"


# ============================================================
# 2. CHECK INPUT FILES
# ============================================================

print("=" * 70)
print("CSP + SVM EEG MOTOR IMAGERY CLASSIFICATION")
print("=" * 70)

if not DATA_DIR.exists():
    raise FileNotFoundError(DATA_DIR)

if not SPLIT_FILE.exists():
    raise FileNotFoundError(SPLIT_FILE)


# ============================================================
# 3. LOAD PARTICIPANT SPLITS
# ============================================================

with open(
    SPLIT_FILE,
    "r",
    newline="",
    encoding="utf-8"
) as file:

    split_rows = list(csv.DictReader(file))

split_map = {
    row["subject"]: row["split"]
    for row in split_rows
}

if len(split_map) != 109:
    raise ValueError(
        f"Expected 109 subjects, found {len(split_map)}"
    )

train_subjects = sorted(
    subject
    for subject, split in split_map.items()
    if split == "train"
)

validation_subjects = sorted(
    subject
    for subject, split in split_map.items()
    if split == "validation"
)

test_subjects = sorted(
    subject
    for subject, split in split_map.items()
    if split == "test"
)

if len(train_subjects) != 76:
    raise ValueError("Expected 76 training subjects.")

if len(validation_subjects) != 16:
    raise ValueError("Expected 16 validation subjects.")

if len(test_subjects) != 17:
    raise ValueError("Expected 17 test subjects.")

print("\nPARTICIPANT SPLITS")
print("Training:", len(train_subjects))
print("Validation:", len(validation_subjects))
print("Testing:", len(test_subjects), "(not loaded)")


# ============================================================
# 4. FUNCTION TO LOAD SUBJECT DATA
# ============================================================

def load_split(subject_list, split_name):

    print(f"\nLoading {split_name} data...")

    total_epochs = 0

    # First pass: count epochs.
    for subject in subject_list:

        file_path = (
            DATA_DIR / f"{subject}_preprocessed.npz"
        )

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        with np.load(
            file_path,
            allow_pickle=False
        ) as data:

            total_epochs += len(data["y"])

    # Allocate arrays.
    X = np.empty(
        (
            total_epochs,
            EXPECTED_CHANNELS,
            EXPECTED_SAMPLES
        ),
        dtype=np.float32
    )

    y = np.empty(total_epochs, dtype="<U20")
    subject_ids = np.empty(total_epochs, dtype="<U4")

    position = 0

    # Second pass: load EEG recordings.
    for index, subject in enumerate(
        subject_list,
        start=1
    ):

        file_path = (
            DATA_DIR / f"{subject}_preprocessed.npz"
        )

        with np.load(
            file_path,
            allow_pickle=False
        ) as data:

            subject_X = data["X"]
            subject_y = data["y"]
            ids = data["subject_ids"]

            sampling_rate = float(data["sampling_rate"])

            if subject_X.shape[1:] != (
                EXPECTED_CHANNELS,
                EXPECTED_SAMPLES
            ):
                raise ValueError(
                    f"Unexpected shape for {subject}: "
                    f"{subject_X.shape}"
                )

            if sampling_rate != EXPECTED_SFREQ:
                raise ValueError(
                    f"Unexpected sampling rate: {subject}"
                )

            if len(subject_X) != len(subject_y):
                raise ValueError(
                    f"EEG and label mismatch: {subject}"
                )

            if not np.all(ids == subject):
                raise ValueError(
                    f"Incorrect subject IDs: {subject}"
                )

            if not np.isfinite(subject_X).all():
                raise ValueError(
                    f"Non-finite EEG values: {subject}"
                )

            if not set(subject_y.tolist()).issubset(
                set(CLASSES)
            ):
                raise ValueError(
                    f"Unexpected labels: {subject}"
                )

            count = len(subject_y)

            X[position:position + count] = subject_X
            y[position:position + count] = subject_y
            subject_ids[position:position + count] = subject

            position += count

        if index % 10 == 0:
            print(
                f"Loaded {index}/{len(subject_list)} subjects"
            )

    if position != total_epochs:
        raise ValueError("Loaded epoch count mismatch.")

    print(f"{split_name} shape:", X.shape)

    return X, y, subject_ids


# ============================================================
# 5. LOAD TRAINING DATA
# ============================================================

X_train, y_train, train_ids = load_split(
    train_subjects,
    "TRAINING"
)

print("\nTRAINING CLASS DISTRIBUTION")

for class_name in CLASSES:
    print(
        f"{class_name}: "
        f"{int(np.sum(y_train == class_name))}"
    )

if set(np.unique(y_train)) != set(CLASSES):
    raise ValueError(
        "All four classes must be present in training."
    )


# ============================================================
# 6. CSP FEATURE EXTRACTION
# ============================================================

print("\n" + "=" * 70)
print("FITTING COMMON SPATIAL PATTERNS")
print("=" * 70)

csp = CSP(
    n_components=N_COMPONENTS,
    reg="ledoit_wolf",
    log=True,
    norm_trace=False,
    transform_into="average_power",
    component_order="mutual_info"
)

X_train_features = csp.fit_transform(
    X_train,
    y_train
)

print(
    "Training CSP feature shape:",
    X_train_features.shape
)

del X_train
gc.collect()


# ============================================================
# 7. BUILD AND TRAIN SVM
# ============================================================

print("\n" + "=" * 70)
print("TRAINING SUPPORT VECTOR MACHINE")
print("=" * 70)

svm_model = make_pipeline(
    StandardScaler(),
    SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced",
        decision_function_shape="ovr"
    )
)

training_start = time.perf_counter()

svm_model.fit(
    X_train_features,
    y_train
)

training_time = time.perf_counter() - training_start

print("SVM training completed.")
print(f"Training time: {training_time:.2f} seconds")

del X_train_features
del y_train
gc.collect()


# ============================================================
# 8. LOAD VALIDATION DATA
# ============================================================

X_validation, y_validation, validation_ids = load_split(
    validation_subjects,
    "VALIDATION"
)

print("\nVALIDATION CLASS DISTRIBUTION")

for class_name in CLASSES:
    print(
        f"{class_name}: "
        f"{int(np.sum(y_validation == class_name))}"
    )


# ============================================================
# 9. VALIDATION CSP FEATURES
# ============================================================

print("\nExtracting validation CSP features...")

X_validation_features = csp.transform(
    X_validation
)

print(
    "Validation feature shape:",
    X_validation_features.shape
)

del X_validation
gc.collect()


# ============================================================
# 10. GENERATE PREDICTIONS
# ============================================================

print("\nGenerating validation predictions...")

prediction_start = time.perf_counter()

y_pred = svm_model.predict(
    X_validation_features
)

prediction_time = time.perf_counter() - prediction_start

del X_validation_features
gc.collect()


# ============================================================
# 11. CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    y_validation,
    y_pred
)

balanced_accuracy = balanced_accuracy_score(
    y_validation,
    y_pred
)

macro_precision = precision_score(
    y_validation,
    y_pred,
    labels=CLASSES,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_validation,
    y_pred,
    labels=CLASSES,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_validation,
    y_pred,
    labels=CLASSES,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 70)
print("SVM VALIDATION PERFORMANCE")
print("=" * 70)

print(f"Accuracy:          {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")
print(f"Macro precision:   {macro_precision:.4f}")
print(f"Macro recall:      {macro_recall:.4f}")
print(f"Macro F1-score:    {macro_f1:.4f}")

print(f"Training time:     {training_time:.2f} seconds")
print(f"Prediction time:   {prediction_time:.2f} seconds")


# ============================================================
# 12. CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_validation,
    y_pred,
    labels=CLASSES,
    target_names=CLASSES,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write("CSP + SVM VALIDATION REPORT\n")
    file.write("=" * 60 + "\n")

    file.write(f"Experiment: {EXPERIMENT_NAME}\n")
    file.write(f"Training subjects: {len(train_subjects)}\n")
    file.write(
        f"Validation subjects: {len(validation_subjects)}\n"
    )

    file.write(f"\nAccuracy: {accuracy:.6f}\n")
    file.write(
        f"Balanced accuracy: {balanced_accuracy:.6f}\n"
    )
    file.write(
        f"Macro precision: {macro_precision:.6f}\n"
    )
    file.write(
        f"Macro recall: {macro_recall:.6f}\n"
    )
    file.write(f"Macro F1: {macro_f1:.6f}\n")

    file.write(f"\nTraining time: {training_time:.2f} seconds\n")
    file.write(
        f"Prediction time: {prediction_time:.2f} seconds\n"
    )

    file.write("\nCLASSIFICATION REPORT\n")
    file.write(report)


# ============================================================
# 13. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_validation,
    y_pred,
    labels=CLASSES
)

print("\nCONFUSION MATRIX")
print(cm)

with open(
    CONFUSION_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        ["Actual/Predicted"] + CLASSES
    )

    for class_name, matrix_row in zip(CLASSES, cm):
        writer.writerow(
            [class_name] + matrix_row.tolist()
        )


# ============================================================
# 14. SAVE METRICS
# ============================================================

with open(
    METRICS_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fieldnames = [
        "experiment",
        "model",
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "training_time_seconds",
        "prediction_time_seconds",
        "training_subjects",
        "validation_subjects"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerow({
        "experiment": EXPERIMENT_NAME,
        "model": "CSP_SVM_RBF",
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
        "training_subjects": len(train_subjects),
        "validation_subjects": len(validation_subjects)
    })


# ============================================================
# 15. SAVE PREDICTIONS
# ============================================================

with open(
    PREDICTIONS_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "subject",
        "actual_label",
        "predicted_label",
        "correct"
    ])

    for subject, actual, predicted in zip(
        validation_ids,
        y_validation,
        y_pred
    ):

        writer.writerow([
            subject,
            actual,
            predicted,
            int(actual == predicted)
        ])


# ============================================================
# 16. SAVE TRAINED MODEL
# ============================================================

model_bundle = {
    "model_name": "CSP_SVM_RBF",
    "experiment": EXPERIMENT_NAME,
    "csp": csp,
    "svm": svm_model,
    "classes": CLASSES,
    "sampling_rate": EXPECTED_SFREQ,
    "channels": EXPECTED_CHANNELS,
    "samples": EXPECTED_SAMPLES,
    "n_components": N_COMPONENTS,
    "kernel": "rbf",
    "C": 1.0,
    "gamma": "scale",
    "training_subjects": train_subjects,
    "validation_subjects": validation_subjects
}

joblib.dump(
    model_bundle,
    MODEL_FILE
)


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CSP + SVM TRAINING COMPLETED")
print("=" * 70)

print(f"Accuracy: {accuracy * 100:.2f}%")
print(
    f"Balanced accuracy: "
    f"{balanced_accuracy * 100:.2f}%"
)
print(f"Macro F1-score: {macro_f1 * 100:.2f}%")

print("\nSAVED FILES")

print("Model:", MODEL_FILE)
print("Metrics:", METRICS_FILE)
print("Confusion matrix:", CONFUSION_FILE)
print("Predictions:", PREDICTIONS_FILE)
print("Classification report:", REPORT_FILE)

print("\nTest participants were not loaded or evaluated.")

print("=" * 70)
