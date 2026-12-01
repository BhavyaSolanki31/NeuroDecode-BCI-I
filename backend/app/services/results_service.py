
import csv
import json
from pathlib import Path

from backend.app.core.config import PROJECT_ROOT

RESULTS_FILE = PROJECT_ROOT / "results" / "om" / "inference_metrics.json"

TRAINING_HISTORY_FILE = (
    PROJECT_ROOT / "results" / "om" / "training_history.csv"
)


def load_evaluation_results():
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation results not found: {RESULTS_FILE}"
        )

    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def load_validation_metrics():
    results = load_evaluation_results()
    report = results["classification_report"]
    macro_avg = report["macro avg"]

    return {
        "accuracy_percent": round(results["test_accuracy"] * 100, 2),
        "balanced_accuracy_percent": round(
            results["balanced_accuracy"] * 100, 2
        ),
        "macro_precision_percent": round(
            macro_avg["precision"] * 100, 2
        ),
        "macro_recall_percent": round(
            macro_avg["recall"] * 100, 2
        ),
        "macro_f1_percent": round(
            results["macro_f1"] * 100, 2
        ),
    }


def load_confusion_matrix():
    results = load_evaluation_results()

    return {
        "class_names": [
            "left_hand",
            "right_hand",
            "both_hands",
            "both_feet",
        ],
        "matrix": results["confusion_matrix"],
    }


def load_full_classification_report():
    results = load_evaluation_results()
    report = results["classification_report"]

    class_names = [
        "left_hand",
        "right_hand",
        "both_hands",
        "both_feet",
    ]

    return {
        name: {
            "precision": round(report[name]["precision"] * 100, 2),
            "recall": round(report[name]["recall"] * 100, 2),
            "f1_score": round(report[name]["f1-score"] * 100, 2),
            "support": int(report[name]["support"]),
        }
        for name in class_names
    }


def load_training_history():
    """Load training and validation metrics recorded at each epoch."""

    if not TRAINING_HISTORY_FILE.exists():
        raise FileNotFoundError(
            f"Training history not found: {TRAINING_HISTORY_FILE}"
        )

    history = []

    with open(
        TRAINING_HISTORY_FILE,
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)

        required_columns = {
            "epoch",
            "accuracy",
            "val_accuracy",
            "loss",
            "val_loss",
        }

        if not reader.fieldnames or not required_columns.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                "Training history CSV is missing required columns."
            )

        for row in reader:
            history.append({
                "epoch": int(row["epoch"]),
                "training_accuracy": round(
                    float(row["accuracy"]) * 100, 2
                ),
                "validation_accuracy": round(
                    float(row["val_accuracy"]) * 100, 2
                ),
                "training_loss": round(float(row["loss"]), 4),
                "validation_loss": round(float(row["val_loss"]), 4),
            })

    if not history:
        raise ValueError("Training history CSV contains no records.")

    best_training = max(
        history, key=lambda item: item["training_accuracy"]
    )
    best_validation = max(
        history, key=lambda item: item["validation_accuracy"]
    )
    latest = history[-1]

    return {
        "total_epochs": len(history),
        "final_training_accuracy": latest["training_accuracy"],
        "final_validation_accuracy": latest["validation_accuracy"],
        "best_training_accuracy": best_training["training_accuracy"],
        "best_training_epoch": best_training["epoch"],
        "best_validation_accuracy": best_validation["validation_accuracy"],
        "best_validation_epoch": best_validation["epoch"],
        "history": history,
    }
