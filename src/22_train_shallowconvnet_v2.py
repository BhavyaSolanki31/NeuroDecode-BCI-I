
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

# Separate folders: previous V2 results remain unchanged.
OUTPUT_DIR = PROJECT_ROOT / "results" / "ShallowConvNet_V2A"
MODEL_DIR = PROJECT_ROOT / "models" / "ShallowConvNet_V2A"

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

BATCH_SIZE = 32
EPOCHS = 120
LEARNING_RATE = 0.0005
DROPOUT_RATE = 0.40
EARLY_STOPPING_PATIENCE = 25

FILE_SUFFIX = "_preprocessed.npz"

# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass

print("=" * 65)
print("SHALLOWCONVNET V2-A")
print("120 EPOCHS | PATIENCE 25")
print("=" * 65)

print("TensorFlow:", tf.__version__)
print("Data directory:", DATA_DIR)
print("Split file:", SPLIT_FILE)

# ============================================================
# 3. LOAD PARTICIPANT SPLITS
# ============================================================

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
                "subject", "subject_id", "participant"
            ]
        ),
        None
    )

    split_col = next(
        (
            c for c in df.columns
            if c.lower() in ["split", "set", "subset"]
        ),
        None
    )

    if subject_col is None or split_col is None:
        raise ValueError(
            f"Cannot identify split columns: {list(df.columns)}"
        )

    df = df[[subject_col, split_col]].copy()
    df.columns = ["subject", "split"]

    df["subject"] = (
        df["subject"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df["subject"] = df["subject"].apply(
        lambda x: (
            x if x.startswith("S")
            else f"S{int(x):03d}" if x.isdigit()
            else x
        )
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
        raise ValueError("Duplicate subject IDs in split manifest.")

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

    assert train_subjects.isdisjoint(val_subjects)
    assert train_subjects.isdisjoint(test_subjects)
    assert val_subjects.isdisjoint(test_subjects)

    if not train_subjects or not val_subjects:
        raise ValueError("Training or validation split is empty.")

    print("\nPARTICIPANT SPLIT")
    print("Training participants:", len(train_subjects))
    print("Validation participants:", len(val_subjects))
    print("Test participants:", len(test_subjects))

    return train_subjects, val_subjects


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

        return np.asarray(encoded, dtype=np.int64)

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
            except (KeyError, ValueError, IndexError):
                pass

    raise ValueError(
        "Numeric labels found without a verified class mapping. "
        "Inspect the NPZ class metadata before training."
    )


# ============================================================
# 5. LOAD SUBJECT DATA
# ============================================================

def load_subjects(subject_list):

    X_list = []
    y_list = []
    loaded_subjects = []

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

            X = np.asarray(data["X"], dtype=np.float32)

            classes = (
                data["classes"]
                if "classes" in data.files
                else None
            )

            y = encode_labels(data["y"], classes)

        if X.ndim != 3:
            raise ValueError(
                f"{subject}: expected 3D data, got {X.shape}"
            )

        if X.shape[1:] != (NUM_CHANNELS, NUM_SAMPLES):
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

        loaded_subjects.extend([subject] * len(y))

        print(f"Loaded {subject}: {len(X)} epochs")

    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)

    subject_ids = np.asarray(loaded_subjects)

    return X_all, y_all, subject_ids


# ============================================================
# 6. TRAINING-ONLY NORMALIZATION
# ============================================================

def normalize_data(X_train, X_val):

    # Fit normalization only on training participants.
    mean = X_train.mean(
        axis=(0, 2),
        keepdims=True
    )

    std = X_train.std(
        axis=(0, 2),
        keepdims=True
    )

    std = np.maximum(std, 1e-6)

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    return X_train, X_val, mean, std


# ============================================================
# 7. CHANNEL ATTENTION
# ============================================================

def channel_attention(x, reduction=8):

    channels = int(x.shape[-1])

    attention = layers.GlobalAveragePooling2D(
        keepdims=True
    )(x)

    attention = layers.Conv2D(
        max(channels // reduction, 4),
        kernel_size=1,
        activation="relu",
        padding="same"
    )(attention)

    attention = layers.Conv2D(
        channels,
        kernel_size=1,
        activation="sigmoid"
    )(attention)

    return layers.Multiply()([x, attention])


# ============================================================
# 8. TEMPORAL ATTENTION
# ============================================================

def temporal_attention(x):

    attention = layers.Lambda(
        lambda z: tf.reduce_mean(
            z,
            axis=-1,
            keepdims=True
        )
    )(x)

    attention = layers.Conv2D(
        1,
        kernel_size=(1, 7),
        padding="same",
        activation="sigmoid"
    )(attention)

    return layers.Multiply()([x, attention])


# ============================================================
# 9. RESIDUAL BLOCK
# ============================================================

def residual_block(x, filters, dropout_rate=0.25):

    shortcut = x

    y = layers.BatchNormalization()(x)
    y = layers.Activation("elu")(y)

    y = layers.SeparableConv2D(
        filters,
        kernel_size=(1, 15),
        padding="same",
        use_bias=False
    )(y)

    y = layers.BatchNormalization()(y)
    y = layers.Activation("elu")(y)
    y = layers.Dropout(dropout_rate)(y)

    y = layers.SeparableConv2D(
        filters,
        kernel_size=(1, 7),
        padding="same",
        use_bias=False
    )(y)

    if int(shortcut.shape[-1]) != filters:

        shortcut = layers.Conv2D(
            filters,
            kernel_size=1,
            padding="same",
            use_bias=False
        )(shortcut)

    output = layers.Add()([shortcut, y])

    return layers.Activation("elu")(output)


# ============================================================
# 10. SHALLOWCONVNET V2 ARCHITECTURE
# ============================================================

def build_shallowconvnet_v2():

    inputs = layers.Input(
        shape=(NUM_CHANNELS, NUM_SAMPLES, 1)
    )

    # Multi-scale temporal convolutions.
    branch_16 = layers.Conv2D(
        16,
        kernel_size=(1, 16),
        padding="same",
        use_bias=False
    )(inputs)

    branch_32 = layers.Conv2D(
        16,
        kernel_size=(1, 32),
        padding="same",
        use_bias=False
    )(inputs)

    branch_64 = layers.Conv2D(
        16,
        kernel_size=(1, 64),
        padding="same",
        use_bias=False
    )(inputs)

    x = layers.Concatenate(axis=-1)([
        branch_16,
        branch_32,
        branch_64
    ])

    x = layers.BatchNormalization()(x)
    x = layers.Activation("elu")(x)

    # Spatial depthwise convolution.
    x = layers.DepthwiseConv2D(
        kernel_size=(NUM_CHANNELS, 1),
        padding="valid",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("elu")(x)
    x = layers.Dropout(DROPOUT_RATE)(x)

    # Feature projection.
    x = layers.Conv2D(
        32,
        kernel_size=(1, 1),
        padding="same",
        use_bias=False
    )(x)

    # Residual feature learning.
    x = residual_block(x, 32, 0.25)

    # Channel attention.
    x = channel_attention(x)

    # Temporal attention.
    x = temporal_attention(x)

    # Second residual block.
    x = residual_block(x, 32, 0.30)

    x = channel_attention(x)

    # Classification head.
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        64,
        activation="elu",
        kernel_regularizer=tf.keras.regularizers.l2(0.001)
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Dropout(DROPOUT_RATE)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="ShallowConvNet_V2A"
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ============================================================
# 11. MAIN TRAINING FUNCTION
# ============================================================

def main():

    # Load participant manifest.
    train_subjects, val_subjects = load_split_manifest()

    print("\nLOADING TRAINING DATA")

    X_train, y_train, train_ids = load_subjects(
        train_subjects
    )

    print("\nLOADING VALIDATION DATA")

    X_val, y_val, val_ids = load_subjects(
        val_subjects
    )

    # Verify no participant overlap.
    assert set(train_ids).isdisjoint(set(val_ids))

    print("\nDATASET SUMMARY")
    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    for index, name in enumerate(CLASS_NAMES):

        print(
            f"{name}: "
            f"train={np.sum(y_train == index)}, "
            f"validation={np.sum(y_val == index)}"
        )

    # Training-only normalization.
    X_train, X_val, mean, std = normalize_data(
        X_train,
        X_val
    )

    np.savez(
        MODEL_DIR / "normalization_parameters.npz",
        mean=mean,
        std=std
    )

    # Add model feature dimension.
    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]

    # Calculate class weights using training labels.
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

    # Build model.
    model = build_shallowconvnet_v2()

    model.summary()

    # --------------------------------------------------------
    # CALLBACKS
    # --------------------------------------------------------

    callbacks = [

        ModelCheckpoint(
            filepath=str(
                MODEL_DIR / "shallowconvnet_v2a_best.keras"
            ),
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
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),

        CSVLogger(
            str(OUTPUT_DIR / "training_history.csv")
        )
    ]

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    print("\nSTARTING V2-A TRAINING")
    print("Maximum epochs:", EPOCHS)
    print("Early stopping patience:", EARLY_STOPPING_PATIENCE)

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

    # Save final restored model.
    model.save(
        MODEL_DIR / "shallowconvnet_v2a_final.keras"
    )

    # --------------------------------------------------------
    # VALIDATION EVALUATION
    # --------------------------------------------------------

    print("\nEVALUATING VALIDATION DATA")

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

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    metrics = {
        "model": "ShallowConvNet_V2A",
        "evaluation": "validation",
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_acc),
        "macro_f1": float(macro_f1),
        "training_participants": len(train_subjects),
        "validation_participants": len(val_subjects),
        "test_participants_evaluated": 0,
        "seed": SEED,
        "epochs_requested": EPOCHS,
        "epochs_completed": len(history.history["loss"]),
        "best_epoch": int(
            np.argmin(history.history["val_loss"]) + 1
        ),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE
    }

    with open(
        OUTPUT_DIR / "validation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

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
            CLASS_NAMES[i] for i in y_val
        ],
        "predicted": [
            CLASS_NAMES[i] for i in predictions
        ],
        "participant": val_ids
    }).to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False
    )

    pd.DataFrame(
        history.history
    ).to_csv(
        OUTPUT_DIR / "training_history_copy.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("SHALLOWCONVNET V2-A TRAINING COMPLETED")
    print("=" * 65)

    print("Model:", MODEL_DIR / "shallowconvnet_v2a_best.keras")
    print("Final model:", MODEL_DIR / "shallowconvnet_v2a_final.keras")
    print("Results:", OUTPUT_DIR)

    print("\nTest participants were NOT loaded or evaluated.")

    print("=" * 65)


if __name__ == "__main__":
    main()

