
import json
from pathlib import Path

from backend.app.core.config import PROJECT_ROOT

RESULTS_FILE = PROJECT_ROOT / "results" / "om" / "inference_metrics.json"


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
