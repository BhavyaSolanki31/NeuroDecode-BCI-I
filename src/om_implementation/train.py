
"""
NeuroDecode-BCI
Om's Final Model Training Pipeline
ShallowConvNet V2B
"""

import json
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

from .config import (
    SEED,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    NUM_CLASSES,
    CLASS_NAMES,
    MODEL_DIR,
    RESULT_DIR,
    CONFIG_PATH,
    MODEL_NAME,
)

from .data_loader import load_split
from .preprocessing import preprocess_splits
from .model import build_model


def main():

    print("\n========== OM MODEL TRAINING ==========")

    # 1. Reproducibility
    tf.keras.utils.set_random_seed(SEED)

    # 2. Load raw datasets and labels
    print("\nLoading EEG datasets...")

    X_train_raw, y_train = load_split("train")
    X_val_raw, y_val = load_split("validation")
    X_test_raw, y_test = load_split("test")

    print("\nRAW DATA SUMMARY")
    print("Training:", X_train_raw.shape)
    print("Validation:", X_val_raw.shape)
    print("Testing:", X_test_raw.shape)

    # 3. Validate labels
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)
    y_test = np.asarray(y_test, dtype=np.int64)

    for name, labels in [
        ("Training", y_train),
        ("Validation", y_val),
        ("Testing", y_test)
    ]:
        if not np.all(np.isin(labels, np.arange(NUM_CLASSES))):
            raise ValueError(f"Invalid labels found in {name} dataset.")

    # 4. Preprocess EEG datasets
    print("\nStarting EEG preprocessing...")

    X_train, X_val, X_test, stats = preprocess_splits(
        X_train_raw,
        X_val_raw,
        X_test_raw
    )

    print("\nPREPROCESSING COMPLETED")

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    # 5. Dataset validation
    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_test) == len(y_test)

    assert X_train.shape[1:] == X_val.shape[1:]
    assert X_train.shape[1:] == X_test.shape[1:]

    print("\nFINAL DATASET SUMMARY")
    print("Training samples:", len(y_train))
    print("Validation samples:", len(y_val))
    print("Testing samples:", len(y_test))

    print("\nTraining class distribution:")
    print(np.unique(y_train, return_counts=True))

    # 6. Calculate class weights using training labels only
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=y_train
    )

    class_weights = {
        i: float(weights[i])
        for i in range(NUM_CLASSES)
    }

    print("\nClass weights:", class_weights)

    # 7. Build ShallowConvNet V2B
    print("\nBuilding ShallowConvNet V2B...")

    model = build_model()
    model.summary()

    # 8. Training callbacks
    best_path = MODEL_DIR / "om_shallowconvnet_best.keras"

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=6,
            min_lr=1e-6,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            str(RESULT_DIR / "training_history.csv")
        )
    ]

    # 9. Start model training
    print("\n========== STARTING TRAINING ==========")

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

    # 10. Save final model
    final_path = MODEL_DIR / "om_final_model.keras"

    model.save(str(final_path))

    print("\nBest model saved:", best_path)
    print("Final model saved:", final_path)

    # 11. Evaluate on untouched test participants
    print("\n========== TEST EVALUATION ==========")

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=1
    )

    predictions = model.predict(X_test, verbose=1)
    y_pred = np.argmax(predictions, axis=1)

    test_balanced_accuracy = balanced_accuracy_score(
        y_test, y_pred
    )

    test_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")

    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        target_names=CLASS_NAMES,
        zero_division=0
    )

    print(report)

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, y_pred))

    # 12. Save predictions
    predictions_df = pd.DataFrame({
        "actual_label": y_test,
        "predicted_label": y_pred,
        "actual_class": [CLASS_NAMES[i] for i in y_test],
        "predicted_class": [CLASS_NAMES[i] for i in y_pred]
    })

    predictions_df.to_csv(
        RESULT_DIR / "predictions.csv",
        index=False
    )

    # 13. Save evaluation metrics
    metrics = {
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "balanced_accuracy": float(test_balanced_accuracy),
        "macro_f1": float(test_f1),
        "best_validation_accuracy": float(
            max(history.history["val_accuracy"])
        ),
        "best_validation_loss": float(
            min(history.history["val_loss"])
        )
    }

    pd.DataFrame([metrics]).to_csv(
        RESULT_DIR / "evaluation_metrics.csv",
        index=False
    )

    # 14. Save training configuration
    training_config = {
        "model": MODEL_NAME,
        "seed": SEED,
        "epochs_requested": EPOCHS,
        "epochs_completed": len(history.history["loss"]),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "classes": CLASS_NAMES,
        "training_samples": len(y_train),
        "validation_samples": len(y_val),
        "test_samples": len(y_test),
        **metrics
    }

    with open(CONFIG_PATH, "w") as f:
        json.dump(training_config, f, indent=4)

    # 15. Final summary
    print("\n========== TRAINING COMPLETED ==========")

    print("Model:", MODEL_NAME)
    print("Best model:", best_path)
    print("Final model:", final_path)

    print("\nBEST VALIDATION ACCURACY:",
          metrics["best_validation_accuracy"])

    print("TEST ACCURACY:", test_accuracy)
    print("BALANCED ACCURACY:", test_balanced_accuracy)
    print("MACRO F1:", test_f1)

    print("\nAll results saved successfully.")


if __name__ == "__main__":
    main()
