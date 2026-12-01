
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOG_DIR = PROJECT_ROOT / "results" / "om" / "test_subject_logs"
RESULT_DIR = PROJECT_ROOT / "results" / "om"
REPORT_DIR = PROJECT_ROOT / "reports" / "om"

CLASS_NAMES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet",
]

EXPECTED_SUBJECTS = [
    "S009", "S013", "S014", "S015", "S020",
    "S023", "S036", "S037", "S042", "S048",
    "S054", "S065", "S066", "S067", "S078",
    "S094", "S098",
]


# --------------------------------------------------
# EXTRACT METRICS FROM LOG
# --------------------------------------------------

def extract_metric(text, metric):

    pattern = (
        rf"{re.escape(metric)}\s*:\s*([\d.]+)\s*%?"
    )

    match = re.search(
        pattern,
        text,
        re.IGNORECASE
    )

    if match:
        return float(match.group(1))

    return None


# --------------------------------------------------
# EXTRACT NUMPY-STYLE CONFUSION MATRIX
# --------------------------------------------------

def extract_confusion_matrix(text):

    match = re.search(
        r"Confusion Matrix:\s*(\[\[.*?\]\])",
        text,
        re.DOTALL | re.IGNORECASE,
    )

    if not match:
        raise ValueError(
            "Confusion matrix not found in evaluation log"
        )

    matrix_text = match.group(1)

    # Supports both comma-separated and NumPy-style matrices
    numbers = np.fromstring(
        matrix_text.replace("[", " ").replace("]", " "),
        sep=" ",
        dtype=int,
    )

    if numbers.size != 16:
        raise ValueError(
            f"Expected 16 values in 4x4 confusion matrix, "
            f"but found {numbers.size}"
        )

    matrix = numbers.reshape(4, 4)

    if np.any(matrix < 0):
        raise ValueError("Confusion matrix contains negative values")

    return matrix


# --------------------------------------------------
# MAIN AGGREGATION
# --------------------------------------------------

def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nSearching test-subject evaluation logs...")

    subject_rows = []
    matrices = []
    missing_subjects = []
    failed_subjects = []

    for subject in EXPECTED_SUBJECTS:

        log_path = LOG_DIR / f"{subject}_evaluation.log"

        if not log_path.exists():

            missing_subjects.append(subject)

            print(f"Missing log: {subject}")

            continue

        try:

            text = log_path.read_text(
                encoding="utf-8",
                errors="replace"
            )

            matrix = extract_confusion_matrix(text)

            if matrix.sum() == 0:
                raise ValueError("Empty confusion matrix")

            matrices.append(matrix)

            total_samples = int(matrix.sum())

            subject_accuracy = (
                np.trace(matrix) / total_samples
            ) * 100

            balanced = extract_metric(
                text,
                "Balanced Accuracy"
            )

            macro_f1 = extract_metric(
                text,
                "Macro F1 Score"
            )

            subject_rows.append({

                "subject": subject,

                "samples": total_samples,

                "accuracy_percent": round(
                    subject_accuracy, 2
                ),

                "balanced_accuracy_percent": balanced,

                "macro_f1_percent": macro_f1,

            })

            print(
                f"Processed {subject}: "
                f"{subject_accuracy:.2f}%"
            )

        except Exception as error:

            failed_subjects.append({
                "subject": subject,
                "error": str(error),
            })

            print(
                f"Failed {subject}: {error}"
            )

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    if missing_subjects or failed_subjects:

        print("\nAggregation stopped.")

        print("Missing subjects:", missing_subjects)

        print("Failed subjects:", failed_subjects)

        raise RuntimeError(
            "All 17 test-subject logs must be valid "
            "before calculating final metrics."
        )

    if len(matrices) != len(EXPECTED_SUBJECTS):

        raise RuntimeError(
            "Not all expected test subjects were processed."
        )

    # --------------------------------------------------
    # COMBINE CONFUSION MATRICES
    # --------------------------------------------------

    combined_matrix = np.sum(
        matrices,
        axis=0
    )

    y_true = []
    y_pred = []

    for actual_class in range(4):

        for predicted_class in range(4):

            count = int(
                combined_matrix[
                    actual_class,
                    predicted_class
                ]
            )

            y_true.extend(
                [actual_class] * count
            )

            y_pred.extend(
                [predicted_class] * count
            )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # --------------------------------------------------
    # OVERALL METRICS
    # --------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    # --------------------------------------------------
    # SUBJECT-WISE CSV
    # --------------------------------------------------

    subject_df = pd.DataFrame(
        subject_rows
    )

    subject_df.to_csv(
        RESULT_DIR / "subject_wise_test_metrics.csv",
        index=False
    )

    # --------------------------------------------------
    # COMBINED CONFUSION MATRIX
    # --------------------------------------------------

    confusion_df = pd.DataFrame(
        combined_matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    confusion_df.to_csv(
        RESULT_DIR / "combined_test_confusion_matrix.csv"
    )

    # --------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        zero_division=0
    )

    # --------------------------------------------------
    # SAVE METRICS JSON
    # --------------------------------------------------

    metrics = {

        "evaluation_type": (
            "combined_held_out_test_subjects"
        ),

        "number_of_subjects": len(subject_rows),

        "total_test_samples": int(len(y_true)),

        "accuracy_percent": round(
            accuracy * 100, 2
        ),

        "balanced_accuracy_percent": round(
            balanced_accuracy * 100, 2
        ),

        "macro_precision_percent": round(
            macro_precision * 100, 2
        ),

        "macro_recall_percent": round(
            macro_recall * 100, 2
        ),

        "macro_f1_percent": round(
            macro_f1 * 100, 2
        ),

        "class_names": CLASS_NAMES,

        "confusion_matrix": (
            combined_matrix.tolist()
        ),

    }

    with open(
        REPORT_DIR / "combined_test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # --------------------------------------------------
    # SAVE TEXT REPORT
    # --------------------------------------------------

    with open(
        REPORT_DIR / "combined_test_classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "COMBINED HELD-OUT TEST RESULTS\n\n"
        )

        file.write(
            json.dumps(metrics, indent=4)
        )

        file.write(
            "\n\nCLASSIFICATION REPORT\n\n"
        )

        file.write(report)

    # --------------------------------------------------
    # DISPLAY FINAL RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 48)

    print("COMBINED HELD-OUT TEST RESULTS")

    print("=" * 48)

    print(
        "Test subjects:",
        len(subject_rows)
    )

    print(
        "Total test samples:",
        len(y_true)
    )

    print(
        f"Accuracy: {accuracy * 100:.2f}%"
    )

    print(
        f"Balanced Accuracy: "
        f"{balanced_accuracy * 100:.2f}%"
    )

    print(
        f"Macro Precision: "
        f"{macro_precision * 100:.2f}%"
    )

    print(
        f"Macro Recall: "
        f"{macro_recall * 100:.2f}%"
    )

    print(
        f"Macro F1 Score: "
        f"{macro_f1 * 100:.2f}%"
    )

    print("\nCombined Confusion Matrix:")

    print(combined_matrix)

    print("\nClassification Report:")

    print(report)

    print("\nSaved files:")

    print(
        RESULT_DIR / "subject_wise_test_metrics.csv"
    )

    print(
        RESULT_DIR / "combined_test_confusion_matrix.csv"
    )

    print(
        REPORT_DIR / "combined_test_metrics.json"
    )

    print(
        REPORT_DIR / "combined_test_classification_report.txt"
    )

    print("\nAggregation completed successfully!")


if __name__ == "__main__":

    main()

