
from pathlib import Path
import csv
import json
import random
import time
import gc

import numpy as np
import tensorflow as tf

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
    Layer,
    Conv2D,
    BatchNormalization,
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
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# 2. CUSTOM SHALLOW CONVNET ACTIVATION LAYERS
# ============================================================

@tf.keras.utils.register_keras_serializable(
    package="NeuroDecode"
)
class Square(Layer):

    def call(self, inputs):
        return tf.square(inputs)


@tf.keras.utils.register_keras_serializable(
    package="NeuroDecode"
)
class LogActivation(Layer):

    def call(self, inputs):
        return tf.math.log(
            tf.maximum(inputs, 1e-6)
        )


# ============================================================
# 3. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "subjects"
SPLIT_FILE = ROOT / "reports" / "subject_splits.csv"

MODEL_DIR = ROOT / "models" / "ShallowConvNet"
RESULT_DIR = ROOT / "results" / "ShallowConvNet"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "shallowconvnet_exp1.keras"

NORMALIZATION_FILE = (
    MODEL_DIR / "shallowconvnet_normalization.npz"
)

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

SAMPLE_RATE = 128

EPOCHS = 80
BATCH_SIZE = 32
LEARNING_RATE = 0.001

DROPOUT_RATE = 0.5


# ============================================================
# 4. LOAD PARTICIPANT SPLITS
# ============================================================

def load_splits():

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Split file not found: {SPLIT_FILE}"
        )

    with open(
        SPLIT_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(
            "Participant split manifest is empty."
        )

    required_columns = {
        "subject",
        "split"
    }

    if not required_columns.issubset(rows[0].keys()):
        raise ValueError(
            "Expected CSV columns: subject, split."
        )

    split_map = {}

    for row in rows:

        subject = row["subject"].strip()
        split = row["split"].strip().lower()

        if subject in split_map:
            raise ValueError(
                f"Duplicate participant: {subject}"
            )

        split_map[subject] = split

    train_subjects = sorted([
        subject
        for subject, split in split_map.items()
        if split == "train"
    ])

    validation_subjects = sorted([
        subject
        for subject, split in split_map.items()
        if split in ("validation", "val")
    ])

    test_subjects = sorted([
        subject
        for subject, split in split_map.items()
        if split == "test"
    ])

    if (
        len(train_subjects) != 76
        or len(validation_subjects) != 16
        or len(test_subjects) != 17
    ):
        raise ValueError(
            f"Unexpected participant split sizes:\n"
            f"Train: {len(train_subjects)}\n"
            f"Validation: {len(validation_subjects)}\n"
            f"Test: {len(test_subjects)}"
        )

    if (
        set(train_subjects) & set(validation_subjects)
        or set(train_subjects) & set(test_subjects)
        or set(validation_subjects) & set(test_subjects)
    ):
        raise ValueError(
            "Participant overlap detected."
        )

    print("\nPARTICIPANT SPLITS")
    print("Training:", len(train_subjects))
    print("Validation:", len(validation_subjects))
    print("Test:", len(test_subjects))

    return train_subjects, validation_subjects


# ============================================================
# 5. LOAD SUBJECT EEG DATA
# ============================================================

def load_subjects(subjects, split_name):

    X_parts = []
    y_parts = []
    subject_parts = []

    reference_channels = None

    print(f"\nLoading {split_name} data...")

    for index, subject in enumerate(
        subjects,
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
                "sampling_rate",
                "subject_ids"
            ]

            for key in required_keys:

                if key not in data:
                    raise KeyError(
                        f"{key} missing from {file_path}"
                    )

            X = np.asarray(
                data["X"],
                dtype=np.float32
            )

            y = data["y"].astype(str)

            subject_ids = data[
                "subject_ids"
            ].astype(str)

            sampling_rate = float(
                data["sampling_rate"]
            )

            if X.ndim != 3:
                raise ValueError(
                    f"Invalid EEG dimensions: {subject}"
                )

            if X.shape[1:] != (
                N_CHANNELS,
                N_SAMPLES
            ):
                raise ValueError(
                    f"Unexpected EEG shape for {subject}: "
                    f"{X.shape}"
                )

            if not np.isclose(
                sampling_rate,
                SAMPLE_RATE
            ):
                raise ValueError(
                    f"Unexpected sampling rate: {subject}"
                )

            if len(X) != len(y):
                raise ValueError(
                    f"EEG and label count mismatch: {subject}"
                )

            if not np.all(subject_ids == subject):
                raise ValueError(
                    f"Subject ID mismatch: {subject}"
                )

            if not np.isfinite(X).all():
                raise ValueError(
                    f"Non-finite EEG values: {subject}"
                )

            if not set(np.unique(y)).issubset(
                set(CLASSES)
            ):
                raise ValueError(
                    f"Unexpected labels: {subject}"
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

            y_encoded = np.array([
                CLASS_TO_INDEX[label]
                for label in y
            ], dtype=np.int64)

            X_parts.append(X)
            y_parts.append(y_encoded)

            subject_parts.extend(
                [subject] * len(y_encoded)
            )

        if index % 10 == 0:
            print(
                f"Loaded {index}/{len(subjects)} participants"
            )

    X = np.concatenate(
        X_parts,
        axis=0
    )

    y = np.concatenate(
        y_parts,
        axis=0
    )

    subject_ids = np.asarray(
        subject_parts
    )

    del X_parts
    del y_parts
    del subject_parts

    gc.collect()

    print(
        f"{split_name} EEG shape: {X.shape}"
    )

    return (
        X,
        y,
        subject_ids,
        reference_channels
    )


# ============================================================
# 6. SHALLOW CONVNET ARCHITECTURE
# ============================================================

def build_shallowconvnet():

    inputs = Input(
        shape=(
            N_CHANNELS,
            N_SAMPLES,
            1
        ),
        name="eeg_input"
    )

    # Temporal convolution
    x = Conv2D(
        filters=40,
        kernel_size=(1, 25),
        strides=(1, 1),
        padding="valid",
        use_bias=False,
        name="temporal_convolution"
    )(inputs)

    # Spatial convolution
    x = Conv2D(
        filters=40,
        kernel_size=(N_CHANNELS, 1),
        strides=(1, 1),
        padding="valid",
        use_bias=False,
        kernel_constraint=max_norm(2.0),
        name="spatial_convolution"
    )(x)

    x = BatchNormalization(
        name="batch_normalization"
    )(x)

    # Squaring nonlinearity
    x = Square(
        name="square_activation"
    )(x)

    # Temporal average pooling
    x = AveragePooling2D(
        pool_size=(1, 75),
        strides=(1, 15),
        padding="valid",
        name="temporal_average_pooling"
    )(x)

    # Logarithmic nonlinearity
    x = LogActivation(
        name="log_activation"
    )(x)

    x = Dropout(
        DROPOUT_RATE,
        name="dropout"
    )(x)

    x = Flatten(
        name="flatten"
    )(x)

    outputs = Dense(
        N_CLASSES,
        activation="softmax",
        kernel_constraint=max_norm(0.5),
        name="classification_output"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="ShallowConvNet"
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
# 7. CSV SAVING HELPER
# ============================================================

def save_csv(
    file_path,
    headers,
    rows
):

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(headers)

        writer.writerows(rows)


# ============================================================
# 8. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 70)
    print("SHALLOW CONVNET - EEG MOTOR IMAGERY")
    print("=" * 70)

    # --------------------------------------------------------
    # Participant splits
    # --------------------------------------------------------

    train_subjects, validation_subjects = (
        load_splits()
    )

    # --------------------------------------------------------
    # Load training data
    # --------------------------------------------------------

    X_train, y_train, train_ids, train_channels = (
        load_subjects(
            train_subjects,
            "TRAINING"
        )
    )

    # --------------------------------------------------------
    # Load validation data
    # --------------------------------------------------------

    X_val, y_val, val_ids, val_channels = (
        load_subjects(
            validation_subjects,
            "VALIDATION"
        )
    )

    if (
        train_channels is not None
        and val_channels is not None
        and train_channels != val_channels
    ):
        raise ValueError(
            "Training and validation channel order differs."
        )

    if set(np.unique(y_train)) != set(range(N_CLASSES)):
        raise ValueError(
            "Training data does not contain all four classes."
        )

    if set(np.unique(y_val)) != set(range(N_CLASSES)):
        raise ValueError(
            "Validation data does not contain all four classes."
        )

    # --------------------------------------------------------
    # Training-only normalization
    # --------------------------------------------------------

    print("\nTRAINING-ONLY NORMALIZATION")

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

    std = np.maximum(
        std,
        1e-6
    )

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

    X_train = (
        X_train - mean
    ) / std

    X_val = (
        X_val - mean
    ) / std

    if (
        not np.isfinite(X_train).all()
        or not np.isfinite(X_val).all()
    ):
        raise ValueError(
            "Invalid values after normalization."
        )

    # Add the final feature dimension.
    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    # --------------------------------------------------------
    # Class weights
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

    print("\nCLASS WEIGHTS")
    print(class_weights)

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_shallowconvnet()

    print("\nMODEL SUMMARY")

    model.summary()

    # --------------------------------------------------------
    # Callbacks
    # --------------------------------------------------------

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
    # Train
    # --------------------------------------------------------

    print("\nSTARTING SHALLOW CONVNET TRAINING")

    start_time = time.perf_counter()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(
            X_val,
            y_val
        ),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=2
    )

    training_seconds = (
        time.perf_counter() - start_time
    )

    # Load the best saved checkpoint.
    model = tf.keras.models.load_model(
        MODEL_FILE
    )

    # --------------------------------------------------------
    # Validation prediction
    # --------------------------------------------------------

    print("\nRUNNING VALIDATION PREDICTIONS")

    probabilities = model.predict(
        X_val,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_val,
        predictions
    )

    macro_precision = precision_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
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

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SHALLOW CONVNET VALIDATION RESULTS")
    print("=" * 70)

    print(
        f"Accuracy: {accuracy * 100:.2f}%"
    )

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
        f"Training time: "
        f"{training_seconds:.2f} seconds"
    )

    print("\nCONFUSION MATRIX")
    print(cm)

    print("\nCLASSIFICATION REPORT")
    print(report)

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    save_csv(
        RESULT_DIR / "validation_metrics.csv",
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "training_seconds",
            "epochs_completed"
        ],
        [[
            "ShallowConvNet",
            accuracy,
            balanced_accuracy,
            macro_precision,
            macro_recall,
            macro_f1,
            training_seconds,
            len(history.history["loss"])
        ]]
    )

    # --------------------------------------------------------
    # Save confusion matrix
    # --------------------------------------------------------

    save_csv(
        RESULT_DIR / "confusion_matrix.csv",
        ["Actual/Predicted"] + CLASSES,
        [
            [class_name] + row.tolist()
            for class_name, row in zip(
                CLASSES,
                cm
            )
        ]
    )

    # --------------------------------------------------------
    # Save predictions and probabilities
    # --------------------------------------------------------

    prediction_rows = []

    for index in range(len(y_val)):

        prediction_rows.append([
            val_ids[index],
            CLASSES[y_val[index]],
            CLASSES[predictions[index]],
            *probabilities[index].tolist()
        ])

    save_csv(
        RESULT_DIR / "validation_predictions.csv",
        [
            "subject",
            "actual",
            "predicted",
            "p_left_hand",
            "p_right_hand",
            "p_both_hands",
            "p_both_feet"
        ],
        prediction_rows
    )

    # --------------------------------------------------------
    # Save classification report
    # --------------------------------------------------------

    with open(
        RESULT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    # --------------------------------------------------------
    # Save experiment metadata
    # --------------------------------------------------------

    metadata = {

        "model": "ShallowConvNet",

        "seed": SEED,

        "sampling_rate": SAMPLE_RATE,

        "classes": CLASSES,

        "input_shape": [
            N_CHANNELS,
            N_SAMPLES,
            1
        ],

        "training_subjects": train_subjects,

        "validation_subjects": validation_subjects,

        "test_participants_evaluated": False,

        "epochs_requested": EPOCHS,

        "epochs_completed": len(
            history.history["loss"]
        ),

        "batch_size": BATCH_SIZE,

        "learning_rate": LEARNING_RATE,

        "dropout_rate": DROPOUT_RATE,

        "normalization": (
            "Training-only per-channel z-score"
        ),

        "checkpoint_selection": (
            "Minimum validation loss"
        ),

        "model_parameters": model.count_params()
    }

    with open(
        RESULT_DIR / "experiment_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SHALLOW CONVNET TRAINING COMPLETED")
    print("=" * 70)

    print("Model:", MODEL_FILE)

    print(
        "Normalization:",
        NORMALIZATION_FILE
    )

    print(
        "Results:",
        RESULT_DIR
    )

    print(
        "\nTest participants were not loaded or evaluated."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
