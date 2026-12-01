
from pathlib import Path
import csv
import json
import random
import time

import numpy as np
import tensorflow as tf

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    DepthwiseConv2D,
    SeparableConv2D,
    BatchNormalization,
    Activation,
    AveragePooling2D,
    Dropout,
    Flatten,
    Dense
)
from tensorflow.keras.constraints import max_norm
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "subjects"
SPLIT_FILE = ROOT / "reports" / "subject_splits.csv"

MODEL_DIR = ROOT / "models" / "EEGNet"
RESULT_DIR = ROOT / "results" / "EEGNet"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "eegnet_exp1.keras"
NORMALIZATION_FILE = MODEL_DIR / "eegnet_normalization.npz"

CLASSES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASSES)
}

N_CHANNELS = 64
N_SAMPLES = 513
N_CLASSES = 4

EPOCHS = 80
BATCH_SIZE = 32
LEARNING_RATE = 0.001


# ============================================================
# LOAD SPLIT MANIFEST
# ============================================================

def load_splits():

    with open(
        SPLIT_FILE,
        newline="",
        encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("Split manifest is empty.")

    if not {"subject", "split"}.issubset(rows[0]):
        raise ValueError(
            "Expected CSV columns: subject, split"
        )

    split_map = {}

    for row in rows:

        subject = row["subject"].strip()
        split = row["split"].strip().lower()

        if subject in split_map:
            raise ValueError(
                f"Duplicate subject: {subject}"
            )

        split_map[subject] = split

    train = sorted([
        subject
        for subject, split in split_map.items()
        if split == "train"
    ])

    validation = sorted([
        subject
        for subject, split in split_map.items()
        if split in ("validation", "val")
    ])

    test = sorted([
        subject
        for subject, split in split_map.items()
        if split == "test"
    ])

    if (
        len(train) != 76
        or len(validation) != 16
        or len(test) != 17
    ):
        raise ValueError(
            "Unexpected participant split sizes."
        )

    if (
        set(train) & set(validation)
        or set(train) & set(test)
        or set(validation) & set(test)
    ):
        raise ValueError("Subject overlap detected.")

    print("Train subjects:", len(train))
    print("Validation subjects:", len(validation))
    print("Test subjects:", len(test))

    return train, validation


# ============================================================
# LOAD EEG DATA
# ============================================================

def load_data(subjects):

    X_list = []
    y_list = []
    subject_list = []

    reference_channels = None

    for subject in subjects:

        file_path = (
            DATA_DIR / f"{subject}_preprocessed.npz"
        )

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        with np.load(
            file_path,
            allow_pickle=False
        ) as data:

            X = np.asarray(
                data["X"],
                dtype=np.float32
            )

            y = data["y"].astype(str)

            if X.ndim != 3:
                raise ValueError(
                    f"Invalid dimensions: {subject}"
                )

            if X.shape[1:] != (
                N_CHANNELS,
                N_SAMPLES
            ):
                raise ValueError(
                    f"Unexpected EEG shape: {subject}"
                )

            if len(X) != len(y):
                raise ValueError(
                    f"Label count mismatch: {subject}"
                )

            if not np.isfinite(X).all():
                raise ValueError(
                    f"Invalid EEG values: {subject}"
                )

            if not set(np.unique(y)).issubset(
                set(CLASSES)
            ):
                raise ValueError(
                    f"Unexpected labels: {subject}"
                )

            if "sampling_rate" in data:

                sfreq = float(data["sampling_rate"])

                if not np.isclose(sfreq, 128):
                    raise ValueError(
                        f"Sampling rate mismatch: {subject}"
                    )

            if "subject_ids" in data:

                saved_ids = data[
                    "subject_ids"
                ].astype(str)

                if not np.all(saved_ids == subject):
                    raise ValueError(
                        f"Subject ID mismatch: {subject}"
                    )

            if "channel_names" in data:

                channels = tuple(
                    data["channel_names"].astype(str)
                )

                if reference_channels is None:
                    reference_channels = channels

                elif channels != reference_channels:
                    raise ValueError(
                        f"Channel order mismatch: {subject}"
                    )

            y_encoded = np.array([
                CLASS_TO_INDEX[label]
                for label in y
            ], dtype=np.int64)

            X_list.append(X)
            y_list.append(y_encoded)

            subject_list.extend(
                [subject] * len(y_encoded)
            )

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list)

    return (
        X,
        y,
        np.array(subject_list),
        reference_channels
    )


# ============================================================
# EEGNET ARCHITECTURE
# ============================================================

def build_eegnet():

    inputs = Input(
        shape=(N_CHANNELS, N_SAMPLES, 1)
    )

    # Temporal convolution
    x = Conv2D(
        filters=8,
        kernel_size=(1, 64),
        padding="same",
        use_bias=False
    )(inputs)

    x = BatchNormalization()(x)

    # Spatial depthwise convolution
    x = DepthwiseConv2D(
        kernel_size=(N_CHANNELS, 1),
        depth_multiplier=2,
        use_bias=False,
        depthwise_constraint=max_norm(1.0)
    )(x)

    x = BatchNormalization()(x)

    x = Activation("elu")(x)

    x = AveragePooling2D(
        pool_size=(1, 4)
    )(x)

    x = Dropout(0.5)(x)

    # Separable convolution
    x = SeparableConv2D(
        filters=16,
        kernel_size=(1, 16),
        padding="same",
        use_bias=False
    )(x)

    x = BatchNormalization()(x)

    x = Activation("elu")(x)

    x = AveragePooling2D(
        pool_size=(1, 8)
    )(x)

    x = Dropout(0.5)(x)

    x = Flatten()(x)

    outputs = Dense(
        N_CLASSES,
        activation="softmax",
        kernel_constraint=max_norm(0.25)
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="EEGNet"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 70)
    print("EEGNET TRAINING - NEURODECODE BCI")
    print("=" * 70)

    train_subjects, validation_subjects = (
        load_splits()
    )

    print("\nLoading training data...")

    X_train, y_train, train_ids, train_channels = (
        load_data(train_subjects)
    )

    print("Training shape:", X_train.shape)

    print("\nLoading validation data...")

    X_val, y_val, val_ids, val_channels = (
        load_data(validation_subjects)
    )

    print("Validation shape:", X_val.shape)

    if (
        train_channels is not None
        and val_channels is not None
        and train_channels != val_channels
    ):
        raise ValueError(
            "Training/validation channel order mismatch."
        )

    if set(np.unique(y_train)) != set(range(N_CLASSES)):
        raise ValueError(
            "Training set missing one or more classes."
        )

    # --------------------------------------------------------
    # TRAINING-ONLY NORMALIZATION
    # --------------------------------------------------------

    print("\nCalculating normalization statistics...")

    # Per-channel statistics across training epochs and time.
    mean = np.mean(
        X_train,
        axis=(0, 2),
        keepdims=True,
        dtype=np.float64
    ).astype(np.float32)

    std = np.std(
        X_train,
        axis=(0, 2),
        keepdims=True,
        dtype=np.float64
    ).astype(np.float32)

    std = np.maximum(std, 1e-6)

    np.savez_compressed(
        NORMALIZATION_FILE,
        mean=mean,
        std=std,
        channel_names=np.array(
            train_channels
            if train_channels is not None
            else [],
            dtype=str
        )
    )

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    if (
        not np.isfinite(X_train).all()
        or not np.isfinite(X_val).all()
    ):
        raise ValueError(
            "Normalization produced invalid values."
        )

    # TensorFlow format: epochs, channels, samples, 1
    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]

    print("Final training shape:", X_train.shape)
    print("Final validation shape:", X_val.shape)

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    class_weights_array = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(N_CLASSES),
        y=y_train
    )

    class_weights = {
        index: float(weight)
        for index, weight in enumerate(
            class_weights_array
        )
    }

    print("\nClass weights:", class_weights)

    # --------------------------------------------------------
    # BUILD MODEL
    # --------------------------------------------------------

    model = build_eegnet()

    model.summary()

    callbacks = [
        ModelCheckpoint(
            filepath=str(MODEL_FILE),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1
        ),

        EarlyStopping(
            monitor="val_loss",
            patience=12,
            mode="min",
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
            verbose=1
        ),

        CSVLogger(
            str(
                RESULT_DIR / "training_history.csv"
            )
        )
    ]

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print("\nStarting EEGNet training...")

    start = time.perf_counter()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=2
    )

    training_seconds = (
        time.perf_counter() - start
    )

    # Load best checkpoint.
    model = tf.keras.models.load_model(
        MODEL_FILE
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    probabilities = model.predict(
        X_val,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_val,
        predictions
    )

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=np.arange(N_CLASSES)
    )

    report = classification_report(
        y_val,
        predictions,
        labels=np.arange(N_CLASSES),
        target_names=CLASSES,
        zero_division=0
    )

    print("\n" + "=" * 70)
    print("EEGNET VALIDATION RESULTS")
    print("=" * 70)

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy * 100:.2f}%"
    )
    print(f"Macro F1-score: {macro_f1 * 100:.2f}%")

    print("\nCONFUSION MATRIX")
    print(cm)

    print("\nCLASSIFICATION REPORT")
    print(report)

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    with open(
        RESULT_DIR / "validation_metrics.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "model",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "training_seconds",
            "epochs_completed"
        ])

        writer.writerow([
            "EEGNet",
            accuracy,
            balanced_accuracy,
            macro_f1,
            training_seconds,
            len(history.history["loss"])
        ])

    # --------------------------------------------------------
    # SAVE CONFUSION MATRIX
    # --------------------------------------------------------

    with open(
        RESULT_DIR / "confusion_matrix.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            ["Actual/Predicted"] + CLASSES
        )

        for name, row in zip(CLASSES, cm):
            writer.writerow(
                [name] + row.tolist()
            )

    # --------------------------------------------------------
    # SAVE PREDICTIONS AND PROBABILITIES
    # --------------------------------------------------------

    with open(
        RESULT_DIR / "validation_predictions.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "subject",
            "actual",
            "predicted",
            "p_left_hand",
            "p_right_hand",
            "p_both_hands",
            "p_both_feet"
        ])

        for i in range(len(y_val)):

            writer.writerow([
                val_ids[i],
                CLASSES[y_val[i]],
                CLASSES[predictions[i]],
                *probabilities[i].tolist()
            ])

    with open(
        RESULT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    # --------------------------------------------------------
    # SAVE EXPERIMENT METADATA
    # --------------------------------------------------------

    metadata = {
        "model": "EEGNet",
        "seed": SEED,
        "input_shape": [
            N_CHANNELS,
            N_SAMPLES,
            1
        ],
        "classes": CLASSES,
        "training_subjects": train_subjects,
        "validation_subjects": validation_subjects,
        "test_participants_evaluated": False,
        "epochs_requested": EPOCHS,
        "epochs_completed": len(
            history.history["loss"]
        ),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "normalization": "Training-only per-channel z-score",
        "checkpoint_selection": "Minimum validation loss",
        "model_parameters": model.count_params()
    }

    with open(
        RESULT_DIR / "experiment_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 70)
    print("EEGNET TRAINING COMPLETED")
    print("=" * 70)

    print("Model:", MODEL_FILE)
    print("Normalization:", NORMALIZATION_FILE)
    print("Results:", RESULT_DIR)

    print(
        "\nTest participants were not loaded or evaluated."
    )


if __name__ == "__main__":
    main()
