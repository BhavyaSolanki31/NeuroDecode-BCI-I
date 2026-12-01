
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from .config import CLASS_NAMES
from .data_loader import load_split
from .preprocessing import (
    load_normalization,
    apply_normalization
)


# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models" / "om"
RESULT_DIR = PROJECT_ROOT / "results" / "om"
REPORT_DIR = PROJECT_ROOT / "reports" / "om"

BEST_MODEL = MODEL_DIR / "om_shallowconvnet_best.keras"
FINAL_MODEL = MODEL_DIR / "om_final_model.keras"

NORMALIZATION_FILE = MODEL_DIR / "normalization_stats.json"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. INPUT VALIDATION
# =====================================================

def validate_eeg_input(eeg_data, model):
    """
    Validate EEG input according to the loaded model's
    expected input dimensions.
    """

    eeg_data = np.asarray(eeg_data, dtype=np.float32)

    if eeg_data.size == 0:
        raise ValueError("EEG input cannot be empty.")

    if not np.isfinite(eeg_data).all():
        raise ValueError(
            "EEG input contains NaN or infinite values."
        )

    expected_shape = tuple(model.input_shape[1:])

    # Single EEG trial
    if eeg_data.shape == expected_shape:
        eeg_data = np.expand_dims(eeg_data, axis=0)

    # Batch of EEG trials
    elif eeg_data.ndim != len(expected_shape) + 1:
        raise ValueError(
            f"Expected one trial with shape {expected_shape} "
            f"or a batch with shape (N, {expected_shape}), "
            f"but received {eeg_data.shape}."
        )

    # Check each fixed model dimension
    actual_shape = eeg_data.shape[1:]

    for actual, expected in zip(actual_shape, expected_shape):
        if expected is not None and actual != expected:
            raise ValueError(
                f"Incorrect EEG dimensions. Expected "
                f"{expected_shape}, received {actual_shape}."
            )

    return eeg_data


# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

def load_predictor(model_path=None):
    """
    Load the best available trained model and
    training-only normalization parameters.
    """

    if model_path is None:

        if BEST_MODEL.exists():
            model_path = BEST_MODEL

        elif FINAL_MODEL.exists():
            model_path = FINAL_MODEL

        else:
            raise FileNotFoundError(
                "No trained model found in models/om."
            )

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    print("Loading trained model...")

    model = tf.keras.models.load_model(model_path)

    print("Loading normalization parameters...")

    stats = load_normalization()

    if stats is None:
        raise ValueError(
            "Normalization parameters could not be loaded."
        )

    print("Model loaded successfully.")
    print("Model:", model_path)
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)

    return model, stats


# =====================================================
# 4. REUSABLE EEG PREDICTION FUNCTION
# =====================================================

def predict_eeg(eeg_data, model=None, stats=None):
    """
    Predict motor imagery classes from EEG data.

    Input:
        Single trial or batch of EEG trials.

    Output:
        Predicted class, confidence and class probabilities.

    Normalization:
        Uses saved training-only normalization parameters.
    """

    # Load model and normalization if not supplied
    if model is None and stats is None:

        model, stats = load_predictor()

    elif model is None or stats is None:

        raise ValueError(
            "Provide both model and stats, or neither."
        )

    # Validate EEG input
    eeg_data = validate_eeg_input(
        eeg_data,
        model
    )

    # Apply training-time normalization
    normalized_data = apply_normalization(
        eeg_data,
        stats,
        "Inference data"
    )

    normalized_data = np.asarray(
        normalized_data,
        dtype=np.float32
    )

    if not np.isfinite(normalized_data).all():
        raise ValueError(
            "Normalized EEG data contains invalid values."
        )

    # Generate predictions
    probabilities = model.predict(
        normalized_data,
        batch_size=32,
        verbose=0
    )

    if probabilities.ndim != 2:
        raise ValueError(
            "Model must return a 2D probability array."
        )

    if probabilities.shape[1] != len(CLASS_NAMES):
        raise ValueError(
            "Model output classes do not match CLASS_NAMES."
        )

    # Convert probabilities into class predictions
    predicted_indices = np.argmax(
        probabilities,
        axis=1
    )

    confidences = np.max(
        probabilities,
        axis=1
    )

    results = []

    for i, predicted_index in enumerate(predicted_indices):

        result = {
            "predicted_index": int(predicted_index),

            "predicted_class": CLASS_NAMES[
                int(predicted_index)
            ],

            "confidence": float(confidences[i]),

            "probabilities": {
                CLASS_NAMES[j]: float(probabilities[i][j])
                for j in range(len(CLASS_NAMES))
            }
        }

        results.append(result)

    # Return a dictionary for one trial
    if len(results) == 1:
        return results[0]

    return results


# =====================================================
# 5. SAVE INFERENCE RESULTS
# =====================================================

def save_inference_results(
    predictions,
    output_path=None
):
    """
    Save prediction results to a CSV file.
    """

    if output_path is None:
        output_path = (
            RESULT_DIR / "inference_predictions.csv"
        )

    df = pd.DataFrame(predictions)

    df.to_csv(
        output_path,
        index=False
    )

    print("Predictions saved:", output_path)


# =====================================================
# 6. MAIN TEST EVALUATION PIPELINE
# =====================================================

def main():

    print("\n======================================")
    print("       OM MODEL EVALUATION")
    print("======================================")

    # -------------------------------------
    # Load best trained model
    # -------------------------------------

    model, stats = load_predictor()

    # -------------------------------------
    # Load untouched test dataset
    # -------------------------------------

    print("\nLoading untouched test dataset...")

    X_test, y_test = load_split("test")

    X_test = validate_eeg_input(
        X_test,
        model
    )

    y_test = np.asarray(y_test)

    if y_test.ndim > 1:
        y_test = np.argmax(
            y_test,
            axis=1
        )

    y_test = y_test.astype(int)

    if len(X_test) != len(y_test):
        raise ValueError(
            "Test EEG samples and labels have different lengths."
        )

    if np.any(y_test < 0) or np.any(
        y_test >= len(CLASS_NAMES)
    ):
        raise ValueError(
            "Test labels contain invalid class indices."
        )

    print("Test input shape:", X_test.shape)
    print("Test labels shape:", y_test.shape)

    # -------------------------------------
    # Generate predictions
    # -------------------------------------

    print("\nGenerating predictions...")

    prediction_results = predict_eeg(
        X_test,
        model=model,
        stats=stats
    )

    y_pred = np.array([
        item["predicted_index"]
        for item in prediction_results
    ])

    confidence = np.array([
        item["confidence"]
        for item in prediction_results
    ])

    # -------------------------------------
    # Calculate evaluation metrics
    # -------------------------------------

    print("\nCalculating evaluation metrics...")

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    balanced_acc = balanced_accuracy_score(
        y_test,
        y_pred
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=list(range(len(CLASS_NAMES)))
    )

    # -------------------------------------
    # Save detailed predictions
    # -------------------------------------

    predictions_df = pd.DataFrame({

        "actual_label": y_test,

        "predicted_label": y_pred,

        "actual_class": [
            CLASS_NAMES[i] for i in y_test
        ],

        "predicted_class": [
            CLASS_NAMES[i] for i in y_pred
        ],

        "confidence": confidence,

        "correct": y_test == y_pred
    })

    predictions_df.to_csv(
        RESULT_DIR / "inference_predictions.csv",
        index=False
    )

    # -------------------------------------
    # Save confusion matrix
    # -------------------------------------

    confusion_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    confusion_df.to_csv(
        RESULT_DIR / "inference_confusion_matrix.csv"
    )

    # -------------------------------------
    # Save classification report
    # -------------------------------------

    with open(
        RESULT_DIR / "inference_classification_report.json",
        "w"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # -------------------------------------
    # Save final metrics
    # -------------------------------------

    metrics = {

        "model": model.name,

        "checkpoint": str(BEST_MODEL if BEST_MODEL.exists()
                          else FINAL_MODEL),

        "test_samples": int(len(y_test)),

        "test_accuracy": float(accuracy),

        "balanced_accuracy": float(balanced_acc),

        "macro_f1": float(macro_f1),

        "classification_report": report,

        "confusion_matrix": cm.tolist()
    }

    with open(
        RESULT_DIR / "inference_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # -------------------------------------
    # Final summary
    # -------------------------------------

    print("\n======================================")
    print("         FINAL TEST RESULTS")
    print("======================================")

    print(
        f"Test Accuracy: {accuracy * 100:.2f}%"
    )

    print(
        f"Balanced Accuracy: {balanced_acc * 100:.2f}%"
    )

    print(
        f"Macro F1 Score: {macro_f1 * 100:.2f}%"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(cm)

    print("\nSaved files:")

    print(RESULT_DIR / "inference_predictions.csv")

    print(RESULT_DIR / "inference_confusion_matrix.csv")

    print(RESULT_DIR / "inference_classification_report.json")

    print(RESULT_DIR / "inference_metrics.json")

    print("\nInference and evaluation completed successfully.")


# =====================================================
# 7. SCRIPT ENTRY POINT
# =====================================================

if __name__ == "__main__":
    main()
