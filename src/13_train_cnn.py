
from pathlib import Path
import csv
import gc
import json
import time

import numpy as np
import tensorflow as tf

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from tensorflow.keras import layers, models, callbacks, regularizers


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "subjects"
SPLIT_FILE = ROOT / "reports" / "subject_splits.csv"

MODEL_DIR = ROOT / "models" / "CNN"
RESULT_DIR = ROOT / "results" / "CNN"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "cnn_exp1.keras"
NORMALIZATION_FILE = MODEL_DIR / "cnn_normalization.npz"
METRICS_FILE = RESULT_DIR / "validation_metrics.csv"
CONFUSION_FILE = RESULT_DIR / "confusion_matrix.csv"
PREDICTIONS_FILE = RESULT_DIR / "validation_predictions.csv"
REPORT_FILE = RESULT_DIR / "classification_report.txt"
HISTORY_FILE = RESULT_DIR / "training_history.csv"

CLASSES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]

EXPECTED_CHANNELS = 64
EXPECTED_SAMPLES = 513
EXPECTED_SFREQ = 128

BATCH_SIZE = 32
MAX_EPOCHS = 60
LEARNING_RATE = 0.001

EXPERIMENT_NAME = "EXP1_1_40Hz_0_4s"


# ============================================================
# 3. CHECK INPUT FILES
# ============================================================

print("=" * 70)
print("CNN EEG MOTOR IMAGERY CLASSIFICATION")
print("=" * 70)

if not DATA_DIR.exists():
    raise FileNotFoundError(DATA_DIR)

if not SPLIT_FILE.exists():
    raise FileNotFoundError(SPLIT_FILE)


# ============================================================
# 4. LOAD PARTICIPANT SPLITS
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
        f"Expected 109 participants, found {len(split_map)}"
    )

train_subjects = sorted(
    subject for subject, split in split_map.items()
    if split == "train"
)

external_validation_subjects = sorted(
    subject for subject, split in split_map.items()
    if split == "validation"
)

test_subjects = sorted(
    subject for subject, split in split_map.items()
    if split == "test"
)

if (
    len(train_subjects) != 76
    or len(external_validation_subjects) != 16
    or len(test_subjects) != 17
):
    raise ValueError("Unexpected participant split sizes.")

print("\nPARTICIPANT SPLITS")
print("Training pool:", len(train_subjects))
print("External validation:", len(external_validation_subjects))
print("Test:", len(test_subjects), "(untouched)")


# ============================================================
# 5. LOAD SUBJECT DATA
# ============================================================

def load_subjects(subject_list, split_name):

    print(f"\nLoading {split_name} data...")

    X_parts = []
    y_parts = []
    group_parts = []

    reference_channels = None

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

            required = [
                "X",
                "y",
                "subject_ids",
                "sampling_rate"
            ]

            for key in required:
                if key not in data:
                    raise KeyError(
                        f"{key} missing from {file_path}"
                    )

            X_subject = np.asarray(
                data["X"],
                dtype=np.float32
            )

            y_subject = data["y"].astype(str)
            ids = data["subject_ids"].astype(str)

            sfreq = float(data["sampling_rate"])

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

            if sfreq != EXPECTED_SFREQ:
                raise ValueError(
                    f"Unexpected sampling rate: {subject}"
                )

            if len(X_subject) != len(y_subject):
                raise ValueError(
                    f"EEG and label mismatch: {subject}"
                )

            if not np.all(ids == subject):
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
                    f"Unexpected labels: {subject}"
                )

            # Verify channel order when channel names exist.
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
                f"Loaded {index}/{len(subject_list)} subjects"
            )

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts)
    groups = np.concatenate(group_parts)

    del X_parts, y_parts, group_parts
    gc.collect()

    print(f"{split_name} shape:", X.shape)

    return X, y, groups, reference_channels


# ============================================================
# 6. LOAD TRAINING PARTICIPANTS
# ============================================================

X_training_pool, y_training_pool, training_groups, channel_names = (
    load_subjects(
        train_subjects,
        "TRAINING POOL"
    )
)

print("\nTRAINING POOL CLASS DISTRIBUTION")

for class_name in CLASSES:
    print(
        class_name,
        ":",
        int(np.sum(y_training_pool == class_name))
    )


# ============================================================
# 7. INTERNAL PARTICIPANT-LEVEL SPLIT
# ============================================================

print("\nCreating internal participant-level split...")

gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=SEED
)

fit_indices, monitor_indices = next(
    gss.split(
        X_training_pool,
        y_training_pool,
        groups=training_groups
    )
)

fit_subjects = sorted(
    set(training_groups[fit_indices])
)

monitor_subjects = sorted(
    set(training_groups[monitor_indices])
)

if set(fit_subjects) & set(monitor_subjects):
    raise ValueError("Internal participant leakage detected.")

print("Model-fitting participants:", len(fit_subjects))
print("Early-stopping participants:", len(monitor_subjects))

X_fit = X_training_pool[fit_indices]
y_fit = y_training_pool[fit_indices]

X_monitor = X_training_pool[monitor_indices]
y_monitor = y_training_pool[monitor_indices]

del X_training_pool, y_training_pool, training_groups
gc.collect()


# ============================================================
# 8. LABEL ENCODING
# ============================================================

encoder = LabelEncoder()
encoder.fit(CLASSES)

y_fit_encoded = encoder.transform(y_fit)
y_monitor_encoded = encoder.transform(y_monitor)


# ============================================================
# 9. TRAINING-ONLY NORMALIZATION
# ============================================================

print("\nCalculating normalization from fitting participants only...")

# One mean and standard deviation per EEG channel.
channel_mean = X_fit.mean(
    axis=(0, 2),
    keepdims=True
)

channel_std = X_fit.std(
    axis=(0, 2),
    keepdims=True
)

channel_std = np.maximum(
    channel_std,
    1e-6
)

def normalize_eeg(X):

    X_normalized = (
        X - channel_mean
    ) / channel_std

    return np.asarray(
        X_normalized,
        dtype=np.float32
    )


X_fit = normalize_eeg(X_fit)
X_monitor = normalize_eeg(X_monitor)

# Keras input: epochs x channels x samples x 1.
X_fit = X_fit[..., np.newaxis]
X_monitor = X_monitor[..., np.newaxis]

print("Normalized fitting shape:", X_fit.shape)
print("Normalized monitor shape:", X_monitor.shape)


# ============================================================
# 10. BUILD CNN MODEL
# ============================================================

def build_cnn():

    inputs = layers.Input(
        shape=(
            EXPECTED_CHANNELS,
            EXPECTED_SAMPLES,
            1
        )
    )

    # Temporal feature extraction.
    x = layers.Conv2D(
        16,
        kernel_size=(1, 25),
        padding="same",
        use_bias=False
    )(inputs)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("elu")(x)

    x = layers.MaxPooling2D(
        pool_size=(1, 4)
    )(x)

    x = layers.Dropout(0.25)(x)

    # Additional temporal feature extraction.
    x = layers.Conv2D(
        32,
        kernel_size=(1, 15),
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("elu")(x)

    x = layers.MaxPooling2D(
        pool_size=(1, 4)
    )(x)

    x = layers.Dropout(0.25)(x)

    # Spatial feature extraction across all channels.
    x = layers.Conv2D(
        64,
        kernel_size=(EXPECTED_CHANNELS, 1),
        padding="valid",
        use_bias=False,
        kernel_regularizer=regularizers.l2(1e-4)
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("elu")(x)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        64,
        activation="elu",
        kernel_regularizer=regularizers.l2(1e-4)
    )(x)

    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(
        len(CLASSES),
        activation="softmax"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="EEG_CNN"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


model = build_cnn()

model.summary()


# ============================================================
# 11. CALLBACKS
# ============================================================

checkpoint_path = MODEL_DIR / "cnn_best_internal.keras"

training_callbacks = [

    callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    ),

    callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        mode="min",
        verbose=1
    ),

    callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        mode="min",
        verbose=1
    ),

    callbacks.CSVLogger(
        str(HISTORY_FILE)
    )
]


# ============================================================
# 12. TRAIN CNN
# ============================================================

print("\n" + "=" * 70)
print("CNN TRAINING STARTED")
print("=" * 70)

start_time = time.perf_counter()

history = model.fit(
    X_fit,
    y_fit_encoded,
    validation_data=(
        X_monitor,
        y_monitor_encoded
    ),
    epochs=MAX_EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=training_callbacks,
    shuffle=True,
    verbose=1
)

training_time = time.perf_counter() - start_time

print(
    f"\nTraining time: {training_time:.2f} seconds"
)

# Load the best checkpoint selected using internal participants.
model = tf.keras.models.load_model(
    checkpoint_path
)

del X_fit, X_monitor
del y_fit_encoded, y_monitor_encoded
del y_fit, y_monitor, fit_indices, monitor_indices
gc.collect()


# ============================================================
# 13. LOAD EXTERNAL VALIDATION PARTICIPANTS
# ============================================================

X_validation, y_validation, validation_groups, validation_channels = (
    load_subjects(
        external_validation_subjects,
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

y_validation_encoded = encoder.transform(
    y_validation
)

X_validation = normalize_eeg(
    X_validation
)

X_validation = X_validation[..., np.newaxis]

print(
    "\nExternal validation input shape:",
    X_validation.shape
)


# ============================================================
# 14. EXTERNAL VALIDATION PREDICTIONS
# ============================================================

print("\nGenerating external validation predictions...")

prediction_start = time.perf_counter()

probabilities = model.predict(
    X_validation,
    batch_size=BATCH_SIZE,
    verbose=1
)

prediction_time = time.perf_counter() - prediction_start

y_pred_encoded = np.argmax(
    probabilities,
    axis=1
)

y_pred = encoder.inverse_transform(
    y_pred_encoded
)

del X_validation
gc.collect()


# ============================================================
# 15. CALCULATE METRICS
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
print("CNN EXTERNAL VALIDATION RESULTS")
print("=" * 70)

print(f"Accuracy:          {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")
print(f"Macro precision:   {macro_precision:.4f}")
print(f"Macro recall:      {macro_recall:.4f}")
print(f"Macro F1-score:    {macro_f1:.4f}")

print(f"Training time:     {training_time:.2f} seconds")
print(f"Prediction time:   {prediction_time:.2f} seconds")


# ============================================================
# 16. CLASSIFICATION REPORT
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

    file.write("CNN EXTERNAL VALIDATION REPORT\n")
    file.write("=" * 60 + "\n")

    file.write(f"Experiment: {EXPERIMENT_NAME}\n")
    file.write(f"Model-fitting participants: {len(fit_subjects)}\n")
    file.write(f"Early-stopping participants: {len(monitor_subjects)}\n")
    file.write(
        f"External validation participants: "
        f"{len(external_validation_subjects)}\n"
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
# 17. CONFUSION MATRIX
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

    for class_name, row in zip(CLASSES, cm):

        writer.writerow(
            [class_name] + row.tolist()
        )


# ============================================================
# 18. SAVE VALIDATION PREDICTIONS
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
        validation_groups,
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
# 19. SAVE METRICS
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
        "model_fitting_subjects",
        "early_stopping_subjects",
        "external_validation_subjects"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerow({
        "experiment": EXPERIMENT_NAME,
        "model": "CNN",
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
        "model_fitting_subjects": len(fit_subjects),
        "early_stopping_subjects": len(monitor_subjects),
        "external_validation_subjects": len(external_validation_subjects)
    })


# ============================================================
# 20. SAVE FINAL MODEL AND NORMALIZATION
# ============================================================

model.save(MODEL_FILE)

np.savez_compressed(
    NORMALIZATION_FILE,
    mean=channel_mean,
    std=channel_std,
    classes=np.array(CLASSES),
    channel_names=(
        np.array(channel_names)
        if channel_names is not None
        else np.array([])
    )
)

metadata = {
    "model": "CNN",
    "experiment": EXPERIMENT_NAME,
    "seed": SEED,
    "sampling_rate": EXPECTED_SFREQ,
    "channels": EXPECTED_CHANNELS,
    "samples": EXPECTED_SAMPLES,
    "classes": CLASSES,
    "model_fitting_subjects": fit_subjects,
    "early_stopping_subjects": monitor_subjects,
    "external_validation_subjects": external_validation_subjects,
    "test_subjects_not_loaded": True
}

with open(
    MODEL_DIR / "experiment_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ============================================================
# 21. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CNN TRAINING AND VALIDATION COMPLETED")
print("=" * 70)

print(f"Accuracy: {accuracy * 100:.2f}%")
print(
    f"Balanced accuracy: "
    f"{balanced_accuracy * 100:.2f}%"
)
print(f"Macro F1-score: {macro_f1 * 100:.2f}%")

print("\nSAVED FILES")

print("Model:", MODEL_FILE)
print("Normalization:", NORMALIZATION_FILE)
print("Metrics:", METRICS_FILE)
print("Confusion matrix:", CONFUSION_FILE)
print("Predictions:", PREDICTIONS_FILE)
print("Report:", REPORT_FILE)
print("Training history:", HISTORY_FILE)

print("\nTest participants were not loaded or evaluated.")

print("=" * 70)
