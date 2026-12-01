
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

from om_implementation.config import CLASS_NAMES
from om_implementation.inference import predict_eeg


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "om"
RESULT_DIR = PROJECT_ROOT / "results" / "om"

CLASS_NAMES = list(CLASS_NAMES)

REPORT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATASET
# ============================================================

def load_evaluation_data(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    with np.load(file_path, allow_pickle=False) as data:

        required_keys = ["X", "y"]

        for key in required_keys:
            if key not in data.files:
                raise ValueError(
                    f"Required key '{key}' missing. "
                    f"Available keys: {data.files}"
                )

        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"]).astype(str)

    if X.ndim != 3 or X.shape[1:] != (64, 513):
        raise ValueError(
            f"Invalid EEG shape: {X.shape}. "
            "Expected (N, 64, 513)."
        )

    if len(X) != len(y):
        raise ValueError(
            "EEG samples and labels have different lengths."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "EEG dataset contains NaN or infinite values."
        )

    unknown_labels = sorted(
        set(y) - set(CLASS_NAMES)
    )

    if unknown_labels:
        raise ValueError(
            f"Unknown labels found: {unknown_labels}"
        )

    return X, y


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

def generate_predictions(X):

    predictions = predict_eeg(X)

    if isinstance(predictions, dict):

        if "predicted_class" not in predictions:
            raise ValueError(
                "Prediction output missing predicted_class."
            )

        predictions = [predictions]

    if not isinstance(predictions, (list, tuple)):
        raise TypeError(
            "Unexpected prediction output type: "
            f"{type(predictions).__name__}"
        )

    if len(predictions) != len(X):
        raise ValueError(
            f"Expected {len(X)} predictions, "
            f"received {len(predictions)}."
        )

    predicted_labels = []
    confidences = []

    for prediction in predictions:

        if not isinstance(prediction, dict):
            raise TypeError(
                "Each prediction must be a dictionary."
            )

        predicted_class = prediction.get("predicted_class")

        if predicted_class not in CLASS_NAMES:
            raise ValueError(
                f"Unknown predicted class: {predicted_class}"
            )

        predicted_labels.append(predicted_class)

        confidences.append(
            float(prediction.get("confidence", 0.0))
        )

    return np.asarray(predicted_labels), np.asarray(confidences)


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(file_path):

    print("\nLoading evaluation dataset...")

    X, y_true = load_evaluation_data(file_path)

    print("EEG shape:", X.shape)
    print("Labels shape:", y_true.shape)
    print("Classes:", CLASS_NAMES)

    print("\nGenerating predictions...")

    y_pred, confidences = generate_predictions(X)

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(y_true, y_pred)

    balanced_accuracy = balanced_accuracy_score(
        y_true, y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_NAMES
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n========== EVALUATION RESULTS ==========")

    print("Evaluation samples:", len(y_true))
    print(f"Accuracy:           {accuracy * 100:.2f}%")
    print(f"Balanced Accuracy:  {balanced_accuracy * 100:.2f}%")
    print(f"Macro Precision:    {precision * 100:.2f}%")
    print(f"Macro Recall:       {recall * 100:.2f}%")
    print(f"Macro F1 Score:     {macro_f1 * 100:.2f}%")
    print(
        f"Average Confidence: {np.mean(confidences) * 100:.2f}%"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=CLASS_NAMES,
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(cm)

    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    results_df = pd.DataFrame({
        "trial": np.arange(1, len(y_true) + 1),
        "actual_class": y_true,
        "predicted_class": y_pred,
        "correct": y_true == y_pred,
        "confidence": confidences
    })

    predictions_path = RESULT_DIR / "evaluation_predictions.csv"

    results_df.to_csv(
        predictions_path,
        index=False
    )

    # --------------------------------------------------------
    # SAVE CONFUSION MATRIX
    # --------------------------------------------------------

    cm_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    cm_path = RESULT_DIR / "confusion_matrix.csv"

    cm_df.to_csv(cm_path)

    # --------------------------------------------------------
    # SAVE CLASSIFICATION REPORT
    # --------------------------------------------------------

    report_path = REPORT_DIR / "classification_report.json"

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    metrics = {
        "evaluation_file": str(file_path),
        "evaluation_samples": int(len(y_true)),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "average_confidence": float(np.mean(confidences))
    }

    metrics_path = REPORT_DIR / "evaluation_metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nEvaluation files saved successfully.")
    print("Predictions:", predictions_path)
    print("Confusion Matrix:", cm_path)
    print("Classification Report:", report_path)
    print("Metrics:", metrics_path)

    return metrics


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate NeuroDecode EEG model."
    )

    parser.add_argument(
        "--file",
        required=True,
        help="Path to the processed EEG NPZ file."
    )

    args = parser.parse_args()

    evaluate_model(args.file)
