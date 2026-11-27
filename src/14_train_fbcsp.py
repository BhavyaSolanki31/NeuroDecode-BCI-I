
from pathlib import Path
import csv
import json
import time
import gc
import joblib

import numpy as np

from scipy.signal import butter, sosfiltfilt
from scipy.linalg import eigh

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42
np.random.seed(SEED)


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "subjects"
SPLIT_FILE = ROOT / "reports" / "subject_splits.csv"

MODEL_DIR = ROOT / "models" / "FBCSP"
RESULT_DIR = ROOT / "results" / "FBCSP"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]

SAMPLE_RATE = 128
EXPECTED_CHANNELS = 64
EXPECTED_SAMPLES = 513

FREQUENCY_BANDS = {
    "mu_low": (8.0, 12.0),
    "mu_high": (12.0, 16.0),
    "beta_low": (16.0, 24.0),
    "beta_high": (24.0, 30.0)
}

FILTER_ORDER = 4
CSP_COMPONENTS_PER_CLASS = 4
REGULARIZATION = 1e-6

EXPERIMENT_NAME = "FBCSP_EXP1_1_40Hz_0_4s"

METRICS_FILE = RESULT_DIR / "validation_metrics.csv"
PREDICTIONS_FILE = RESULT_DIR / "validation_predictions.csv"
METADATA_FILE = RESULT_DIR / "experiment_metadata.json"


# ============================================================
# 3. LOAD PARTICIPANT SPLITS
# ============================================================

print("=" * 70)
print("FBCSP EEG MOTOR IMAGERY CLASSIFICATION")
print("=" * 70)

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Processed data folder not found: {DATA_DIR}"
    )

if not SPLIT_FILE.exists():
    raise FileNotFoundError(
        f"Split manifest not found: {SPLIT_FILE}"
    )

with open(
    SPLIT_FILE,
    "r",
    newline="",
    encoding="utf-8"
) as file:

    split_rows = list(csv.DictReader(file))

if not split_rows:
    raise ValueError("Subject split manifest is empty.")

required_columns = {"subject", "split"}

if not required_columns.issubset(split_rows[0].keys()):
    raise ValueError(
        "Expected lowercase CSV columns: subject and split."
    )

split_map = {}

for row in split_rows:

    subject = row["subject"].strip()
    split = row["split"].strip().lower()

    if subject in split_map:
        raise ValueError(
            f"Duplicate participant in split manifest: {subject}"
        )

    split_map[subject] = split

if len(split_map) != 109:
    raise ValueError(
        f"Expected 109 participants, found {len(split_map)}."
    )

train_subjects = sorted(
    subject for subject, split in split_map.items()
    if split == "train"
)

validation_subjects = sorted(
    subject for subject, split in split_map.items()
    if split in ("validation", "val")
)

test_subjects = sorted(
    subject for subject, split in split_map.items()
    if split == "test"
)

if (
    len(train_subjects) != 76
    or len(validation_subjects) != 16
    or len(test_subjects) != 17
):
    raise ValueError(
        "Unexpected participant split sizes: "
        f"Train={len(train_subjects)}, "
        f"Validation={len(validation_subjects)}, "
        f"Test={len(test_subjects)}"
    )

if (
    set(train_subjects) & set(validation_subjects)
    or set(train_subjects) & set(test_subjects)
    or set(validation_subjects) & set(test_subjects)
):
    raise ValueError("Participant overlap detected.")

print("\nPARTICIPANT SPLITS")
print("Training:", len(train_subjects))
print("Validation:", len(validation_subjects))
print("Test:", len(test_subjects))
print("Test participants will not be loaded.")


# ============================================================
# 4. LOAD SUBJECT DATA
# ============================================================

def load_subjects(subject_list, split_name):

    X_parts = []
    y_parts = []
    group_parts = []

    reference_channels = None

    print(f"\nLoading {split_name} data...")

    for index, subject in enumerate(
        subject_list,
        start=1
    ):

        file_path = (
            DATA_DIR / f"{subject}_preprocessed.npz"
        )

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        with np.load(
            file_path,
            allow_pickle=False
        ) as data:

            required_keys = [
                "X",
                "y",
                "subject_ids",
                "sampling_rate"
            ]

            for key in required_keys:

                if key not in data:
                    raise KeyError(
                        f"{key} missing from {file_path}"
                    )

            X_subject = np.asarray(
                data["X"],
                dtype=np.float32
            )

            y_subject = data["y"].astype(str)

            subject_ids = data[
                "subject_ids"
            ].astype(str)

            sfreq = float(
                data["sampling_rate"]
            )

            if X_subject.ndim != 3:
                raise ValueError(
                    f"Invalid EEG dimensions: {subject}"
                )

            if X_subject.shape[1:] != (
                EXPECTED_CHANNELS,
                EXPECTED_SAMPLES
            ):
                raise ValueError(
                    f"Unexpected shape for {subject}: "
                    f"{X_subject.shape}"
                )

            if sfreq != SAMPLE_RATE:
                raise ValueError(
                    f"Unexpected sampling rate for {subject}: "
                    f"{sfreq}"
                )

            if len(X_subject) != len(y_subject):
                raise ValueError(
                    f"EEG and label mismatch: {subject}"
                )

            if not np.all(subject_ids == subject):
                raise ValueError(
                    f"Subject ID mismatch: {subject}"
                )

            if not np.isfinite(X_subject).all():
                raise ValueError(
                    f"Non-finite EEG values: {subject}"
                )

            if not set(np.unique(y_subject)).issubset(
                set(CLASSES)
            ):
                raise ValueError(
                    f"Unexpected labels in {subject}"
                )

            if "channel_names" in data:

                channel_names = tuple(
                    data["channel_names"].astype(str).tolist()
                )

                if reference_channels is None:
                    reference_channels = channel_names

                elif channel_names != reference_channels:
                    raise ValueError(
                        f"Channel order mismatch: {subject}"
                    )

            X_parts.append(X_subject)
            y_parts.append(y_subject)

            group_parts.append(
                np.full(len(y_subject), subject)
            )

        if index % 10 == 0:
            print(
                f"Loaded {index}/{len(subject_list)} participants"
            )

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts)
    groups = np.concatenate(group_parts)

    del X_parts, y_parts, group_parts
    gc.collect()

    print(f"{split_name} shape:", X.shape)

    return X, y, groups, reference_channels


# ============================================================
# 5. LOAD TRAINING AND VALIDATION DATA
# ============================================================

X_train, y_train, train_groups, channel_names = (
    load_subjects(
        train_subjects,
        "TRAINING"
    )
)

X_validation, y_validation, validation_groups, validation_channels = (
    load_subjects(
        validation_subjects,
        "EXTERNAL VALIDATION"
    )
)

if (
    channel_names is not None
    and validation_channels is not None
    and channel_names != validation_channels
):
    raise ValueError(
        "Training and validation channel order differs."
    )

if set(np.unique(y_train)) != set(CLASSES):
    raise ValueError(
        "Training data does not contain all four classes."
    )

if set(np.unique(y_validation)) != set(CLASSES):
    raise ValueError(
        "Validation data does not contain all four classes."
    )

print("\nTRAINING CLASS DISTRIBUTION")

for class_name in CLASSES:

    print(
        class_name,
        ":",
        int(np.sum(y_train == class_name))
    )

print("\nValidation epochs:", len(y_validation))


# ============================================================
# 6. FILTER BANK
# ============================================================

def filter_epochs(X, low, high):

    nyquist = SAMPLE_RATE / 2.0

    if not (0 < low < high < nyquist):
        raise ValueError(
            f"Invalid frequency range: {low}-{high}"
        )

    sos = butter(
        FILTER_ORDER,
        [low, high],
        btype="bandpass",
        fs=SAMPLE_RATE,
        output="sos"
    )

    filtered = sosfiltfilt(
        sos,
        X,
        axis=-1
    )

    return np.asarray(
        filtered,
        dtype=np.float32
    )


# ============================================================
# 7. COMMON SPATIAL PATTERN
#    ONE-VS-REST MULTICLASS CSP
# ============================================================

class OneVsRestCSP:

    def __init__(
        self,
        classes,
        n_components=4,
        regularization=1e-6
    ):

        self.classes = list(classes)
        self.n_components = n_components
        self.regularization = regularization
        self.filters_ = {}

    @staticmethod
    def _mean_covariance(X):

        n_epochs, n_channels, _ = X.shape

        covariance_sum = np.zeros(
            (n_channels, n_channels),
            dtype=np.float64
        )

        for epoch in X:

            epoch = epoch.astype(
                np.float64,
                copy=False
            )

            covariance = epoch @ epoch.T

            trace = np.trace(covariance)

            if trace <= 0:
                continue

            covariance_sum += covariance / trace

        return covariance_sum / n_epochs

    def fit(self, X, y):

        n_channels = X.shape[1]

        for class_name in self.classes:

            class_epochs = X[
                y == class_name
            ]

            rest_epochs = X[
                y != class_name
            ]

            if (
                len(class_epochs) == 0
                or len(rest_epochs) == 0
            ):
                raise ValueError(
                    f"Missing samples for {class_name}"
                )

            class_cov = self._mean_covariance(
                class_epochs
            )

            rest_cov = self._mean_covariance(
                rest_epochs
            )

            total_cov = (
                class_cov + rest_cov
            )

            total_cov += (
                self.regularization
                * np.eye(n_channels)
            )

            eigenvalues, eigenvectors = eigh(
                class_cov,
                total_cov
            )

            order = np.argsort(
                eigenvalues
            )[::-1]

            n_half = self.n_components // 2

            selected_indices = np.concatenate([
                order[:n_half],
                order[-n_half:]
            ])

            filters = eigenvectors[
                :, selected_indices
            ].T

            self.filters_[class_name] = filters

        return self

    def transform(self, X):

        feature_parts = []

        for class_name in self.classes:

            filters = self.filters_[class_name]

            projected = np.einsum(
                "kc,nct->nkt",
                filters,
                X
            )

            variances = np.var(
                projected,
                axis=-1
            )

            normalized_variances = (
                variances
                / (
                    np.sum(
                        variances,
                        axis=1,
                        keepdims=True
                    ) + 1e-12
                )
            )

            features = np.log(
                normalized_variances + 1e-12
            )

            feature_parts.append(features)

        return np.concatenate(
            feature_parts,
            axis=1
        )


# ============================================================
# 8. FBCSP FEATURE EXTRACTION
# ============================================================

print("\n" + "=" * 70)
print("FBCSP FEATURE EXTRACTION")
print("=" * 70)

train_feature_banks = []
validation_feature_banks = []

fitted_csp_models = {}

for band_name, (low, high) in FREQUENCY_BANDS.items():

    print(
        f"\nProcessing {band_name}: "
        f"{low}-{high} Hz"
    )

    X_train_band = filter_epochs(
        X_train,
        low,
        high
    )

    X_validation_band = filter_epochs(
        X_validation,
        low,
        high
    )

    csp = OneVsRestCSP(
        classes=CLASSES,
        n_components=CSP_COMPONENTS_PER_CLASS,
        regularization=REGULARIZATION
    )

    # Fit CSP using training participants only.
    csp.fit(
        X_train_band,
        y_train
    )

    train_features = csp.transform(
        X_train_band
    )

    validation_features = csp.transform(
        X_validation_band
    )

    train_feature_banks.append(
        train_features
    )

    validation_feature_banks.append(
        validation_features
    )

    fitted_csp_models[band_name] = csp

    print(
        "Training features:",
        train_features.shape
    )

    print(
        "Validation features:",
        validation_features.shape
    )

    del X_train_band, X_validation_band
    del train_features, validation_features

    gc.collect()


# Combine frequency-band features.
X_train_features = np.concatenate(
    train_feature_banks,
    axis=1
)

X_validation_features = np.concatenate(
    validation_feature_banks,
    axis=1
)

del train_feature_banks, validation_feature_banks
gc.collect()

print("\nCOMBINED FEATURE SHAPES")
print("Training:", X_train_features.shape)
print("Validation:", X_validation_features.shape)

if not np.isfinite(X_train_features).all():
    raise ValueError(
        "Non-finite training features."
    )

if not np.isfinite(X_validation_features).all():
    raise ValueError(
        "Non-finite validation features."
    )


# ============================================================
# 9. CLASSIFIERS
# ============================================================

classifiers = {

    "LDA": Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            LinearDiscriminantAnalysis(
                solver="lsqr",
                shrinkage="auto"
            )
        )
    ]),

    "SVM": Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced"
            )
        )
    ])
}


# ============================================================
# 10. TRAIN AND EVALUATE MODELS
# ============================================================

results = []
all_predictions = {}

for model_name, classifier in classifiers.items():

    print("\n" + "=" * 70)
    print(f"TRAINING FBCSP + {model_name}")
    print("=" * 70)

    start_time = time.perf_counter()

    classifier.fit(
        X_train_features,
        y_train
    )

    training_time = (
        time.perf_counter() - start_time
    )

    prediction_start = time.perf_counter()

    y_pred = classifier.predict(
        X_validation_features
    )

    prediction_time = (
        time.perf_counter() - prediction_start
    )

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

    cm = confusion_matrix(
        y_validation,
        y_pred,
        labels=CLASSES
    )

    report = classification_report(
        y_validation,
        y_pred,
        labels=CLASSES,
        target_names=CLASSES,
        zero_division=0
    )

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy * 100:.2f}%"
    )

    print(
        f"Macro precision: "
        f"{macro_precision * 100:.2f}%"
    )

    print(
        f"Macro recall: "
        f"{macro_recall * 100:.2f}%"
    )

    print(
        f"Macro F1-score: "
        f"{macro_f1 * 100:.2f}%"
    )

    print(
        f"Training time: {training_time:.2f} seconds"
    )

    print(
        f"Prediction time: {prediction_time:.2f} seconds"
    )

    print("\nCLASSIFICATION REPORT")
    print(report)

    print("\nCONFUSION MATRIX")
    print(cm)

    # Save confusion matrix.
    confusion_file = (
        RESULT_DIR
        / f"{model_name.lower()}_confusion_matrix.csv"
    )

    with open(
        confusion_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            ["Actual/Predicted"] + CLASSES
        )

        for class_name, row in zip(CLASSES, cm):

            writer.writerow(
                [class_name] + row.tolist()
            )

    # Save classification report.
    report_file = (
        RESULT_DIR
        / f"{model_name.lower()}_classification_report.txt"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            f"FBCSP + {model_name}\n"
        )

        file.write(
            f"Experiment: {EXPERIMENT_NAME}\n\n"
        )

        file.write(
            f"Accuracy: {accuracy:.6f}\n"
        )

        file.write(
            f"Balanced accuracy: {balanced_accuracy:.6f}\n"
        )

        file.write(
            f"Macro precision: {macro_precision:.6f}\n"
        )

        file.write(
            f"Macro recall: {macro_recall:.6f}\n"
        )

        file.write(
            f"Macro F1: {macro_f1:.6f}\n\n"
        )

        file.write(report)

    # Save fitted classifier and CSP filters together.
    model_bundle = {
        "classifier": classifier,
        "csp_models": fitted_csp_models,
        "frequency_bands": FREQUENCY_BANDS,
        "classes": CLASSES,
        "sampling_rate": SAMPLE_RATE,
        "filter_order": FILTER_ORDER,
        "csp_components_per_class": CSP_COMPONENTS_PER_CLASS,
        "channel_names": channel_names,
        "experiment": EXPERIMENT_NAME
    }

    model_file = (
        MODEL_DIR
        / f"fbcsp_{model_name.lower()}.joblib"
    )

    joblib.dump(
        model_bundle,
        model_file
    )

    print("Saved model:", model_file)

    results.append({
        "experiment": EXPERIMENT_NAME,
        "model": f"FBCSP_{model_name}",
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
        "training_participants": len(train_subjects),
        "validation_participants": len(validation_subjects)
    })

    all_predictions[model_name] = y_pred


# ============================================================
# 11. SAVE METRICS
# ============================================================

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
    "training_participants",
    "validation_participants"
]

with open(
    METRICS_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


# ============================================================
# 12. SAVE VALIDATION PREDICTIONS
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
        "fbcsp_lda_prediction",
        "fbcsp_svm_prediction"
    ])

    for index in range(len(y_validation)):

        writer.writerow([
            validation_groups[index],
            y_validation[index],
            all_predictions["LDA"][index],
            all_predictions["SVM"][index]
        ])


# ============================================================
# 13. SAVE EXPERIMENT METADATA
# ============================================================

metadata = {
    "experiment": EXPERIMENT_NAME,
    "seed": SEED,
    "sampling_rate": SAMPLE_RATE,
    "channels": EXPECTED_CHANNELS,
    "samples": EXPECTED_SAMPLES,
    "classes": CLASSES,
    "frequency_bands": FREQUENCY_BANDS,
    "filter_order": FILTER_ORDER,
    "csp_components_per_class": CSP_COMPONENTS_PER_CLASS,
    "regularization": REGULARIZATION,
    "training_subjects": train_subjects,
    "validation_subjects": validation_subjects,
    "test_subjects_not_loaded": True,
    "feature_method": "One-vs-rest CSP per frequency band",
    "classifiers": ["LDA", "RBF-SVM"]
}

with open(
    METADATA_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FBCSP EXPERIMENT COMPLETED")
print("=" * 70)

for result in results:

    print(
        f"\n{result['model']}"
    )

    print(
        f"Accuracy: "
        f"{result['accuracy'] * 100:.2f}%"
    )

    print(
        f"Balanced accuracy: "
        f"{result['balanced_accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro F1: "
        f"{result['macro_f1'] * 100:.2f}%"
    )

print("\nSAVED FILES")

print(
    "LDA:",
    MODEL_DIR / "fbcsp_lda.joblib"
)

print(
    "SVM:",
    MODEL_DIR / "fbcsp_svm.joblib"
)

print("Metrics:", METRICS_FILE)
print("Predictions:", PREDICTIONS_FILE)
print("Metadata:", METADATA_FILE)

print("\nTest participants were not loaded or evaluated.")

print("=" * 70)
