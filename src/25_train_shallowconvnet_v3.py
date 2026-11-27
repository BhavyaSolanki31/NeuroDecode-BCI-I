"""
ShallowConvNet V3
Participant-independent EEG motor imagery classification.

Architecture:
1. Multi-scale temporal CNN
2. Spatial depthwise convolution
3. Separable temporal convolutions
4. Global average pooling
5. Dense classification head

Uses existing participant-level train/validation/test split.
Test participants are never loaded during training.
"""

import os
import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from tensorflow.keras import layers, Model

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "subjects"

SPLIT_FILE = PROJECT_ROOT / "reports" / "subject_splits.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "ShallowConvNet_V3"

MODEL_DIR = PROJECT_ROOT / "models" / "ShallowConvNet_V3"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]

NUM_CLASSES = 4

NUM_CHANNELS = 64
NUM_SAMPLES = 513

FILE_SUFFIX = "_preprocessed.npz"

BATCH_SIZE = 32
EPOCHS = 120

LEARNING_RATE = 0.0005

EARLY_STOPPING_PATIENCE = 20
REDUCE_LR_PATIENCE = 5


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)

tf.keras.utils.set_random_seed(SEED)

try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass


print("=" * 65)
print("SHALLOWCONVNET V3")
print("MULTI-SCALE TEMPORAL + SPATIAL CNN")
print("=" * 65)

print("TensorFlow:", tf.__version__)
print("Data directory:", DATA_DIR)
print("Split file:", SPLIT_FILE)


# ============================================================
# 3. PARTICIPANT SPLIT
# ============================================================

def normalize_subject_id(value):

    value = str(value).strip().upper()

    if value.startswith("S"):

        suffix = value[1:]

        if suffix.isdigit():
            return f"S{int(suffix):03d}"

        return value

    if value.isdigit():
        return f"S{int(value):03d}"

    return value


def load_split_manifest():

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Split manifest not found: {SPLIT_FILE}"
        )

    df = pd.read_csv(SPLIT_FILE)

    subject_col = next(
        (
            c for c in df.columns
            if c.lower() in [
                "subject",
                "subject_id",
                "participant"
            ]
        ),
        None
    )

    split_col = next(
        (
            c for c in df.columns
            if c.lower() in [
                "split",
                "set",
                "subset"
            ]
        ),
        None
    )

    if subject_col is None or split_col is None:
        raise ValueError(
            f"Cannot identify split columns: {list(df.columns)}"
        )

    df = df[[subject_col, split_col]].copy()

    df.columns = ["subject", "split"]

    df["subject"] = df["subject"].apply(
        normalize_subject_id
    )

    df["split"] = (
        df["split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["split"] = df["split"].replace({
        "val": "validation",
        "valid": "validation",
        "testing": "test",
        "training": "train"
    })

    if df["subject"].duplicated().any():
        raise ValueError(
            "Duplicate subject IDs in split manifest."
        )

    allowed = {
        "train",
        "validation",
        "test"
    }

    if not set(df["split"]).issubset(allowed):
        raise ValueError(
            f"Unexpected split values: {df['split'].unique()}"
        )

    train_subjects = set(
        df.loc[df["split"] == "train", "subject"]
    )

    val_subjects = set(
        df.loc[df["split"] == "validation", "subject"]
    )

    test_subjects = set(
        df.loc[df["split"] == "test", "subject"]
    )

    if not train_subjects or not val_subjects or not test_subjects:
        raise ValueError(
            "Train, validation and test splits must all be non-empty."
        )

    if (
        train_subjects & val_subjects
        or train_subjects & test_subjects
        or val_subjects & test_subjects
    ):
        raise ValueError(
            "Participant overlap detected between splits."
        )

    print("\nPARTICIPANT SPLIT")

    print("Training participants:", len(train_subjects))
    print("Validation participants:", len(val_subjects))
    print("Test participants:", len(test_subjects))

    print("Test participants will NOT be loaded.")

    return train_subjects, val_subjects, test_subjects


# ============================================================
# 4. LABEL ENCODING
# ============================================================

def encode_labels(y, classes=None):

    y = np.asarray(y)

    if y.dtype.kind in ("U", "S", "O"):

        mapping = {
            name: index
            for index, name in enumerate(CLASS_NAMES)
        }

        encoded = []

        for label in y:

            label = str(label).strip().lower()

            if label not in mapping:
                raise ValueError(
                    f"Unknown class label: {label}"
                )

            encoded.append(mapping[label])

        return np.asarray(
            encoded,
            dtype=np.int64
        )

    if classes is not None:

        class_list = [
            str(c).strip().lower()
            for c in np.asarray(classes).tolist()
        ]

        if len(class_list) == NUM_CLASSES:

            mapping = {
                name: index
                for index, name in enumerate(CLASS_NAMES)
            }

            try:
                return np.asarray(
                    [
                        mapping[class_list[int(label)]]
                        for label in y
                    ],
                    dtype=np.int64
                )

            except (KeyError, ValueError, IndexError, TypeError):
                pass

    raise ValueError(
        "Numeric labels found without verified class mapping. "
        "Inspect the NPZ classes metadata."
    )


# ============================================================
# 5. LOAD PARTICIPANT DATA
# ============================================================

def load_subjects(subject_list, split_name):

    X_list = []
    y_list = []
    participant_ids = []

    for subject in sorted(subject_list):

        file_path = DATA_DIR / f"{subject}{FILE_SUFFIX}"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing participant file: {file_path}"
            )

        with np.load(file_path, allow_pickle=False) as data:

            if "X" not in data.files or "y" not in data.files:
                raise ValueError(
                    f"{file_path.name} must contain X and y."
                )

            X = np.asarray(
                data["X"],
                dtype=np.float32
            )

            classes = (
                data["classes"]
                if "classes" in data.files
                else None
            )

            y = encode_labels(
                data["y"],
                classes
            )

        if X.ndim != 3:
            raise ValueError(
                f"{subject}: expected 3D data, got {X.shape}"
            )

        if X.shape[1:] != (
            NUM_CHANNELS,
            NUM_SAMPLES
        ):
            raise ValueError(
                f"{subject}: unexpected shape {X.shape}. "
                f"Expected (epochs, 64, 513)."
            )

        if len(X) != len(y):
            raise ValueError(
                f"{subject}: X and y lengths do not match."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                f"{subject}: non-finite EEG values detected."
            )

        if not np.isin(y, np.arange(NUM_CLASSES)).all():
            raise ValueError(
                f"{subject}: invalid encoded class labels."
            )

        X_list.append(X)
        y_list.append(y)

        participant_ids.extend(
            [subject] * len(y)
        )

        print(
            f"Loaded {split_name} {subject}: {len(X)} epochs"
        )

    if not X_list:
        raise ValueError(
            f"No participants loaded for {split_name}."
        )

    X_all = np.concatenate(
        X_list,
        axis=0
    )

    y_all = np.concatenate(
        y_list,
        axis=0
    )

    subject_ids = np.asarray(
        participant_ids
    )

    return X_all, y_all, subject_ids


# ============================================================
# 6. TRAINING-ONLY NORMALIZATION
# ============================================================

def normalize_data(X_train, X_val):

    mean = X_train.mean(
        axis=(0, 2),
        keepdims=True
    )

    std = X_train.std(
        axis=(0, 2),
        keepdims=True
    )

    std = np.maximum(
        std,
        1e-6
    )

    X_train = (X_train - mean) / std

    X_val = (X_val - mean) / std

    return X_train, X_val, mean, std


# ============================================================
# 7. V3 MODEL ARCHITECTURE
# ============================================================

def temporal_branch(
    inputs,
    filters,
    kernel_size,
    name
):

    x = layers.Conv2D(
        filters=filters,
        kernel_size=(1, kernel_size),
        padding="same",
        use_bias=False,
        name=f"{name}_conv"
    )(inputs)

    x = layers.BatchNormalization(
        name=f"{name}_bn"
    )(x)

    x = layers.ELU(
        name=f"{name}_elu"
    )(x)

    return x


def build_shallowconvnet_v3():

    inputs = layers.Input(
        shape=(
            NUM_CHANNELS,
            NUM_SAMPLES,
            1
        ),
        name="eeg_input"
    )

    # Multi-scale temporal feature extraction

    branch_small = temporal_branch(
        inputs,
        16,
        15,
        "temporal_15"
    )

    branch_medium = temporal_branch(
        inputs,
        16,
        31,
        "temporal_31"
    )

    branch_large = temporal_branch(
        inputs,
        16,
        63,
        "temporal_63"
    )

    x = layers.Concatenate(
        axis=-1,
        name="multi_scale_concat"
    )([
        branch_small,
        branch_medium,
        branch_large
    ])

    x = layers.BatchNormalization(
        name="multi_scale_bn"
    )(x)

    # Spatial filtering across EEG channels

    x = layers.DepthwiseConv2D(
        kernel_size=(NUM_CHANNELS, 1),
        depth_multiplier=2,
        padding="valid",
        use_bias=False,
        depthwise_constraint=tf.keras.constraints.max_norm(1.0),
        name="spatial_depthwise"
    )(x)

    x = layers.BatchNormalization(
        name="spatial_bn"
    )(x)

    x = layers.ELU(
        name="spatial_elu"
    )(x)

    x = layers.AveragePooling2D(
        pool_size=(1, 4),
        name="pool_1"
    )(x)

    x = layers.Dropout(
        0.35,
        name="dropout_1"
    )(x)

    # First temporal refinement

    x = layers.SeparableConv2D(
        filters=64,
        kernel_size=(1, 15),
        padding="same",
        use_bias=False,
        name="separable_temporal_1"
    )(x)

    x = layers.BatchNormalization(
        name="temporal_bn_1"
    )(x)

    x = layers.ELU(
        name="temporal_elu_1"
    )(x)

    x = layers.AveragePooling2D(
        pool_size=(1, 4),
        name="pool_2"
    )(x)

    x = layers.Dropout(
        0.35,
        name="dropout_2"
    )(x)

    # Second temporal refinement

    x = layers.SeparableConv2D(
        filters=96,
        kernel_size=(1, 9),
        padding="same",
        use_bias=False,
        name="separable_temporal_2"
    )(x)

    x = layers.BatchNormalization(
        name="temporal_bn_2"
    )(x)

    x = layers.ELU(
        name="temporal_elu_2"
    )(x)

    # Global feature aggregation

    x = layers.GlobalAveragePooling2D(
        name="global_average_pool"
    )(x)

    # Classification head

    x = layers.Dense(
        64,
        activation="elu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="classifier_dense"
    )(x)

    x = layers.Dropout(
        0.40,
        name="classifier_dropout"
    )(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="class_probabilities"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="ShallowConvNet_V3"
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        clipnorm=1.0
    )

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ============================================================
# 8. VALIDATION EVALUATION AND SAVING
# ============================================================

def evaluate_and_save(
    model,
    X_val,
    y_val,
    val_ids
):

    print("\nEVALUATING BEST CHECKPOINT")

    probabilities = model.predict(
        X_val,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    balanced_acc = balanced_accuracy_score(
        y_val,
        predictions
    )

    macro_f1 = f1_score(
        y_val,
        predictions,
        labels=np.arange(NUM_CLASSES),
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_val,
        predictions,
        labels=np.arange(NUM_CLASSES),
        target_names=CLASS_NAMES,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_val,
        predictions,
        labels=np.arange(NUM_CLASSES)
    )

    print("\nVALIDATION RESULTS")
    print("=" * 60)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")

    print("\nCLASSIFICATION REPORT")
    print(report)

    print("\nCONFUSION MATRIX")
    print(matrix)

    metrics = {
        "model": "ShallowConvNet_V3",
        "evaluation": "validation",
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_acc),
        "macro_f1": float(macro_f1),
        "validation_samples": int(len(y_val)),
        "validation_participants": int(
            len(np.unique(val_ids))
        ),
        "test_participants_evaluated": 0,
        "seed": SEED,
        "epochs_requested": EPOCHS,
        "batch_size": BATCH_SIZE,
        "initial_learning_rate": LEARNING_RATE
    }

    with open(
        OUTPUT_DIR / "validation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    with open(
        OUTPUT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    pd.DataFrame({

        "actual": [
            CLASS_NAMES[i]
            for i in y_val
        ],

        "predicted": [
            CLASS_NAMES[i]
            for i in predictions
        ],

        "participant": val_ids

    }).to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False
    )

    np.save(
        OUTPUT_DIR / "validation_probabilities.npy",
        probabilities
    )

    return metrics


# ============================================================
# 9. MAIN TRAINING FUNCTION
# ============================================================

def main():

    train_subjects, val_subjects, test_subjects = (
        load_split_manifest()
    )

    print("\nLOADING TRAINING DATA")

    X_train, y_train, train_ids = load_subjects(
        train_subjects,
        "train"
    )

    print("\nLOADING VALIDATION DATA")

    X_val, y_val, val_ids = load_subjects(
        val_subjects,
        "validation"
    )

    # Verify participant separation

    if not set(train_ids).isdisjoint(set(val_ids)):
        raise ValueError(
            "Training and validation participant overlap detected."
        )

    if (
        set(train_ids) & test_subjects
        or set(val_ids) & test_subjects
    ):
        raise ValueError(
            "Test participant overlap detected."
        )

    print("\nDATASET SUMMARY")

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    print(
        "Training participants:",
        len(np.unique(train_ids))
    )

    print(
        "Validation participants:",
        len(np.unique(val_ids))
    )

    # Class distribution

    print("\nCLASS DISTRIBUTION")

    for index, name in enumerate(CLASS_NAMES):

        train_count = int(
            np.sum(y_train == index)
        )

        val_count = int(
            np.sum(y_val == index)
        )

        print(
            f"{name}: "
            f"train={train_count}, "
            f"validation={val_count}"
        )

        if train_count == 0:
            raise ValueError(
                f"No training samples for class: {name}"
            )

    # Normalize using training participants only

    X_train, X_val, mean, std = normalize_data(
        X_train,
        X_val
    )

    np.savez(
        MODEL_DIR / "normalization_parameters.npz",
        mean=mean,
        std=std
    )

    # Add model feature dimension

    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]

    # Class weights from training labels only

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=y_train
    )

    class_weights = {
        int(i): float(weight)
        for i, weight in enumerate(weights)
    }

    print("\nCLASS WEIGHTS")
    print(class_weights)

    # Build model

    model = build_shallowconvnet_v3()

    model.summary()

    # Model paths

    best_model_path = (
        MODEL_DIR / "shallowconvnet_v3_best.keras"
    )

    final_model_path = (
        MODEL_DIR / "shallowconvnet_v3_final.keras"
    )

    # Callbacks

    callbacks = [

        ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-6,
            verbose=1
        ),

        CSVLogger(
            str(OUTPUT_DIR / "training_history.csv"),
            append=False
        )
    ]

    # Training

    print("\nSTARTING V3 TRAINING")

    print("Maximum epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=1
    )

    # Save training history

    pd.DataFrame(
        history.history
    ).to_csv(
        OUTPUT_DIR / "training_history_copy.csv",
        index=False
    )

    best_epoch_loss = int(
        np.argmin(
            history.history["val_loss"]
        ) + 1
    )

    best_epoch_accuracy = int(
        np.argmax(
            history.history["val_accuracy"]
        ) + 1
    )

    print("\nTRAINING SUMMARY")

    print(
        "Epochs completed:",
        len(history.history["loss"])
    )

    print(
        "Best validation loss epoch:",
        best_epoch_loss
    )

    print(
        "Best validation accuracy epoch:",
        best_epoch_accuracy
    )

    print(
        "Best validation accuracy:",
        float(
            max(history.history["val_accuracy"])
        )
    )

    # Load exact best checkpoint selected by val_loss

    if not best_model_path.exists():
        raise FileNotFoundError(
            f"Best checkpoint not created: {best_model_path}"
        )

    best_model = tf.keras.models.load_model(
        best_model_path
    )

    best_model.save(
        final_model_path
    )

    # Evaluate the same checkpoint and save all artifacts

    metrics = evaluate_and_save(
        best_model,
        X_val,
        y_val,
        val_ids
    )

    metrics["epochs_completed"] = int(
        len(history.history["loss"])
    )

    metrics["best_val_loss_epoch"] = best_epoch_loss

    metrics["best_val_accuracy_epoch"] = (
        best_epoch_accuracy
    )

    metrics["checkpoint_selection_metric"] = "val_loss"

    with open(
        OUTPUT_DIR / "validation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # Final summary

    print("\n" + "=" * 65)
    print("SHALLOWCONVNET V3 TRAINING COMPLETED")
    print("=" * 65)

    print("Best checkpoint:", best_model_path)
    print("Final model:", final_model_path)

    print("Results directory:", OUTPUT_DIR)

    print(
        "Validation accuracy:",
        metrics["accuracy"]
    )

    print(
        "Balanced accuracy:",
        metrics["balanced_accuracy"]
    )

    print(
        "Macro F1:",
        metrics["macro_f1"]
    )

    print("\nTest participants were NOT loaded or evaluated.")

    print("=" * 65)


# ============================================================
# 10. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()