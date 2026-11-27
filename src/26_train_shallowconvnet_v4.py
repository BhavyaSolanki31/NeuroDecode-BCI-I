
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

from tensorflow.keras import Model, layers, regularizers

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

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "subjects_4_40Hz"
)

SPLIT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "subject_splits.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "ShallowConvNet_V4"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "ShallowConvNet_V4"
)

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

FILE_SUFFIX = ".npz"

BATCH_SIZE = 32
EPOCHS = 100

LEARNING_RATE = 0.0003

EARLY_STOPPING_PATIENCE = 15
REDUCE_LR_PATIENCE = 5

DROPOUT_RATE = 0.35
L2_RATE = 0.0001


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


print("=" * 70)
print("SHALLOWCONVNET V4 TRAINING")
print("=" * 70)

print("TensorFlow:", tf.__version__)
print("Project:", PROJECT_ROOT)
print("Dataset:", DATA_DIR)


# ============================================================
# 3. SUBJECT ID NORMALIZATION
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


# ============================================================
# 4. LOAD PARTICIPANT SPLIT
# ============================================================

def load_split_manifest():

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Split file not found: {SPLIT_FILE}"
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
            f"Invalid split columns: {list(df.columns)}"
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
            "Duplicate subject IDs detected."
        )

    allowed = {"train", "validation", "test"}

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
            "All three participant splits must be non-empty."
        )

    if train_subjects & val_subjects:
        raise ValueError(
            "Train-validation overlap detected."
        )

    if train_subjects & test_subjects:
        raise ValueError(
            "Train-test overlap detected."
        )

    if val_subjects & test_subjects:
        raise ValueError(
            "Validation-test overlap detected."
        )

    print("\nPARTICIPANT SPLIT")
    print("Training:", len(train_subjects))
    print("Validation:", len(val_subjects))
    print("Test:", len(test_subjects))

    print("Test participants will remain untouched.")

    return train_subjects, val_subjects, test_subjects


# ============================================================
# 5. LABEL ENCODING
# ============================================================

def encode_labels(y, classes=None):

    y = np.asarray(y)

    mapping = {
        name: index
        for index, name in enumerate(CLASS_NAMES)
    }

    # Text labels

    if y.dtype.kind in ("U", "S", "O"):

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

    # Numeric labels require explicit class metadata.

    if classes is not None:

        class_list = [
            str(c).strip().lower()
            for c in np.asarray(classes).tolist()
        ]

        if (
            len(class_list) == NUM_CLASSES
            and set(class_list) == set(CLASS_NAMES)
        ):

            class_mapping = {
                i: mapping[name]
                for i, name in enumerate(class_list)
            }

            try:
                return np.asarray(
                    [
                        class_mapping[int(label)]
                        for label in y
                    ],
                    dtype=np.int64
                )

            except (ValueError, KeyError, TypeError):
                pass

    raise ValueError(
        "Unable to safely encode numeric labels. "
        "Verify the original label mapping and classes metadata."
    )


# ============================================================
# 6. LOAD SUBJECT DATA
# ============================================================

def load_subjects(subject_list, split_name):

    X_list = []
    y_list = []
    participant_ids = []

    for subject in sorted(subject_list):

        file_path = DATA_DIR / f"{subject}{FILE_SUFFIX}"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing file: {file_path}"
            )

        with np.load(
            file_path,
            allow_pickle=False
        ) as data:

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
                f"{subject}: unexpected shape {X.shape}"
            )

        if len(X) != len(y):
            raise ValueError(
                f"{subject}: X/y length mismatch."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                f"{subject}: non-finite EEG values."
            )

        if not np.isin(
            y,
            np.arange(NUM_CLASSES)
        ).all():
            raise ValueError(
                f"{subject}: invalid labels."
            )

        X_list.append(X)
        y_list.append(y)

        participant_ids.extend(
            [subject] * len(y)
        )

        print(
            f"{split_name}: {subject} | "
            f"Samples: {len(X)}"
        )

    if not X_list:
        raise ValueError(
            f"No data loaded for {split_name}"
        )

    X_all = np.concatenate(
        X_list,
        axis=0
    )

    y_all = np.concatenate(
        y_list,
        axis=0
    )

    participant_ids = np.asarray(
        participant_ids
    )

    return X_all, y_all, participant_ids


# ============================================================
# 7. TRAINING-ONLY NORMALIZATION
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
# 8. MULTI-SCALE TEMPORAL BLOCK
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
        kernel_regularizer=regularizers.l2(L2_RATE),
        name=f"{name}_conv"
    )(inputs)

    x = layers.BatchNormalization(
        name=f"{name}_bn"
    )(x)

    x = layers.ELU(
        name=f"{name}_elu"
    )(x)

    return x


def multi_scale_block(inputs):

    branch_15 = temporal_branch(
        inputs,
        12,
        15,
        "branch_15"
    )

    branch_31 = temporal_branch(
        inputs,
        12,
        31,
        "branch_31"
    )

    branch_63 = temporal_branch(
        inputs,
        12,
        63,
        "branch_63"
    )

    x = layers.Concatenate(
        axis=-1,
        name="multi_scale_concat"
    )([
        branch_15,
        branch_31,
        branch_63
    ])

    x = layers.BatchNormalization(
        name="multi_scale_bn"
    )(x)

    return x


# ============================================================
# 9. SPATIAL FILTERING
# ============================================================

def spatial_block(inputs):

    x = layers.DepthwiseConv2D(
        kernel_size=(NUM_CHANNELS, 1),
        depth_multiplier=2,
        padding="valid",
        use_bias=False,
        depthwise_constraint=tf.keras.constraints.max_norm(1.0),
        name="spatial_depthwise"
    )(inputs)

    x = layers.BatchNormalization(
        name="spatial_bn"
    )(x)

    x = layers.ELU(
        name="spatial_elu"
    )(x)

    x = layers.AveragePooling2D(
        pool_size=(1, 4),
        name="spatial_pool"
    )(x)

    x = layers.Dropout(
        DROPOUT_RATE,
        name="spatial_dropout"
    )(x)

    return x


# ============================================================
# 10. SE CHANNEL ATTENTION
# ============================================================

def se_attention(inputs, reduction=4):

    channels = int(inputs.shape[-1])

    x = layers.GlobalAveragePooling2D(
        name="se_global_pool"
    )(inputs)

    x = layers.Dense(
        max(channels // reduction, 8),
        activation="relu",
        kernel_regularizer=regularizers.l2(L2_RATE),
        name="se_reduce"
    )(x)

    x = layers.Dense(
        channels,
        activation="sigmoid",
        name="se_expand"
    )(x)

    x = layers.Reshape(
        (1, 1, channels),
        name="se_reshape"
    )(x)

    output = layers.Multiply(
        name="se_channel_attention"
    )([
        inputs,
        x
    ])

    return output


# ============================================================
# 11. RESIDUAL TEMPORAL BLOCK
# ============================================================

def residual_temporal_block(
    inputs,
    filters,
    kernel_size,
    dropout_rate=0.30,
    name="residual"
):

    shortcut = layers.Conv2D(
        filters=filters,
        kernel_size=(1, 1),
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(L2_RATE),
        name=f"{name}_shortcut"
    )(inputs)

    shortcut = layers.BatchNormalization(
        name=f"{name}_shortcut_bn"
    )(shortcut)

    x = layers.SeparableConv2D(
        filters=filters,
        kernel_size=(1, kernel_size),
        padding="same",
        use_bias=False,
        depthwise_regularizer=regularizers.l2(L2_RATE),
        pointwise_regularizer=regularizers.l2(L2_RATE),
        name=f"{name}_sepconv1"
    )(inputs)

    x = layers.BatchNormalization(
        name=f"{name}_bn1"
    )(x)

    x = layers.ELU(
        name=f"{name}_elu1"
    )(x)

    x = layers.Dropout(
        dropout_rate,
        name=f"{name}_dropout"
    )(x)

    x = layers.SeparableConv2D(
        filters=filters,
        kernel_size=(1, kernel_size),
        padding="same",
        use_bias=False,
        depthwise_regularizer=regularizers.l2(L2_RATE),
        pointwise_regularizer=regularizers.l2(L2_RATE),
        name=f"{name}_sepconv2"
    )(x)

    x = layers.BatchNormalization(
        name=f"{name}_bn2"
    )(x)

    x = layers.Add(
        name=f"{name}_add"
    )([
        shortcut,
        x
    ])

    x = layers.ELU(
        name=f"{name}_output"
    )(x)

    return x


# ============================================================
# 12. BUILD V4 MODEL
# ============================================================

def build_shallowconvnet_v4():

    inputs = layers.Input(
        shape=(
            NUM_CHANNELS,
            NUM_SAMPLES,
            1
        ),
        name="eeg_input"
    )

    # Multi-scale temporal extraction

    x = multi_scale_block(inputs)

    # Spatial filtering

    x = spatial_block(x)

    # Channel attention

    x = se_attention(
        x,
        reduction=4
    )

    # Temporal feature refinement

    x = layers.SeparableConv2D(
        filters=64,
        kernel_size=(1, 15),
        padding="same",
        use_bias=False,
        name="initial_temporal_refinement"
    )(x)

    x = layers.BatchNormalization(
        name="initial_temporal_bn"
    )(x)

    x = layers.ELU(
        name="initial_temporal_elu"
    )(x)

    # First residual block

    x = residual_temporal_block(
        x,
        filters=64,
        kernel_size=15,
        dropout_rate=0.30,
        name="residual_temporal_1"
    )

    x = layers.AveragePooling2D(
        pool_size=(1, 4),
        name="temporal_pool"
    )(x)

    x = layers.Dropout(
        DROPOUT_RATE,
        name="temporal_dropout"
    )(x)

    # Second residual block

    x = residual_temporal_block(
        x,
        filters=96,
        kernel_size=9,
        dropout_rate=0.30,
        name="residual_temporal_2"
    )

    # Global feature aggregation

    x = layers.GlobalAveragePooling2D(
        name="global_average_pool"
    )(x)

    # Classification head

    x = layers.Dense(
        64,
        activation="elu",
        kernel_regularizer=regularizers.l2(L2_RATE),
        name="classifier_dense"
    )(x)

    x = layers.Dropout(
        0.40,
        name="classifier_dropout"
    )(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="class_output"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="ShallowConvNet_V4"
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
# 13. VALIDATION EVALUATION
# ============================================================

def evaluate_validation(
    model,
    X_val,
    y_val,
    val_ids
):

    print("\nEVALUATING BEST V4 CHECKPOINT")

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

        "model": "ShallowConvNet_V4",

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

        "learning_rate": LEARNING_RATE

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

    prediction_df = pd.DataFrame({

        "actual": [
            CLASS_NAMES[i] for i in y_val
        ],

        "predicted": [
            CLASS_NAMES[i] for i in predictions
        ],

        "participant": val_ids

    })

    prediction_df.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False
    )

    np.save(
        OUTPUT_DIR / "validation_probabilities.npy",
        probabilities
    )

    return metrics


# ============================================================
# 14. MAIN TRAINING PIPELINE
# ============================================================

def main():

    train_subjects, val_subjects, test_subjects = (
        load_split_manifest()
    )

    print("\nCHECKING DATASET DIRECTORY")

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR}"
        )

    available_files = {
        p.stem
        for p in DATA_DIR.glob("*.npz")
    }

    required_subjects = (
        train_subjects
        | val_subjects
        | test_subjects
    )

    missing_subjects = required_subjects - available_files

    if missing_subjects:
        raise FileNotFoundError(
            f"Missing subject files: {sorted(missing_subjects)}"
        )

    print("Dataset files:", len(available_files))
    print("Split subjects:", len(required_subjects))

    print("\nLOADING TRAINING PARTICIPANTS")

    X_train, y_train, train_ids = load_subjects(
        train_subjects,
        "TRAIN"
    )

    print("\nLOADING VALIDATION PARTICIPANTS")

    X_val, y_val, val_ids = load_subjects(
        val_subjects,
        "VALIDATION"
    )

    # Verify participant separation

    if not set(train_ids).isdisjoint(set(val_ids)):
        raise ValueError(
            "Train-validation participant overlap."
        )

    if set(train_ids) & test_subjects:
        raise ValueError(
            "Train-test participant overlap."
        )

    if set(val_ids) & test_subjects:
        raise ValueError(
            "Validation-test participant overlap."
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

    print(
        "Test participants:",
        len(test_subjects)
    )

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
            f"Train={train_count}, "
            f"Validation={val_count}"
        )

        if train_count == 0:
            raise ValueError(
                f"No training samples for {name}"
            )

        if val_count == 0:
            raise ValueError(
                f"No validation samples for {name}"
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

    # Add CNN input dimension

    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]

    # Class weights from training labels only

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=y_train
    )

    class_weights = {
        int(i): float(w)
        for i, w in enumerate(weights)
    }

    print("\nCLASS WEIGHTS")
    print(class_weights)

    # Build model

    model = build_shallowconvnet_v4()

    model.summary()

    best_model_path = (
        MODEL_DIR / "shallowconvnet_v4_best.keras"
    )

    final_model_path = (
        MODEL_DIR / "shallowconvnet_v4_final.keras"
    )

    # Callbacks: select highest validation accuracy

    callbacks = [

        ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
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

    print("\nSTARTING SHALLOWCONVNET V4")

    print("Epochs:", EPOCHS)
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

    history_df = pd.DataFrame(
        history.history
    )

    history_df.to_csv(
        OUTPUT_DIR / "training_history.csv",
        index=False
    )

    history_df.to_csv(
        OUTPUT_DIR / "training_history_copy.csv",
        index=False
    )

    # Best epochs

    best_loss_epoch = int(
        np.argmin(
            history.history["val_loss"]
        ) + 1
    )

    best_accuracy_epoch = int(
        np.argmax(
            history.history["val_accuracy"]
        ) + 1
    )

    best_history_val_accuracy = float(
        np.max(history.history["val_accuracy"])
    )

    print("\nTRAINING SUMMARY")

    print(
        "Epochs completed:",
        len(history.history["loss"])
    )

    print(
        "Best validation loss epoch:",
        best_loss_epoch
    )

    print(
        "Best validation accuracy epoch:",
        best_accuracy_epoch
    )

    print(
        "Best validation accuracy:",
        best_history_val_accuracy
    )

    # Load best validation accuracy checkpoint

    if not best_model_path.exists():
        raise FileNotFoundError(
            "Best V4 checkpoint was not created."
        )

    best_model = tf.keras.models.load_model(
        best_model_path
    )

    best_model.save(
        final_model_path
    )

    print("\nBEST CHECKPOINT LOADED")
    print("Selection metric: val_accuracy")

    # Validation evaluation

    metrics = evaluate_validation(
        best_model,
        X_val,
        y_val,
        val_ids
    )

    metrics["epochs_completed"] = int(
        len(history.history["loss"])
    )

    metrics["best_val_loss_epoch"] = best_loss_epoch

    metrics["best_val_accuracy_epoch"] = (
        best_accuracy_epoch
    )

    metrics["best_history_val_accuracy"] = (
        best_history_val_accuracy
    )

    metrics["checkpoint_selection_metric"] = (
        "val_accuracy"
    )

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

    print("\n" + "=" * 70)

    print("SHALLOWCONVNET V4 TRAINING COMPLETED")

    print("=" * 70)

    print("Best model:", best_model_path)
    print("Final model:", final_model_path)
    print("Results:", OUTPUT_DIR)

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

    print("\nTEST PARTICIPANTS WERE NOT EVALUATED.")

    print("=" * 70)


# ============================================================
# 15. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
