
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = REPORTS_DIR / "all_models_comparison.csv"
OUTPUT_CHART = REPORTS_DIR / "model_accuracy_comparison.png"
OUTPUT_F1_CHART = REPORTS_DIR / "model_f1_comparison.png"


# ============================================================
# 2. MODELS TO COMPARE
# ============================================================

MODELS = {
    "CSP + LDA": "CSP_LDA",
    "CSP + SVM": "CSP_SVM",
    "CNN": "CNN",
    "FBCSP": "FBCSP",
    "EEGNet": "EEGNet",
    "ShallowConvNet": "ShallowConvNet",
    "CNN-GRU": "CNN_GRU"
}


# ============================================================
# 3. METRIC COLUMN ALIASES
# ============================================================

ALIASES = {
    "accuracy": [
        "accuracy",
        "val_accuracy",
        "validation_accuracy"
    ],
    "balanced_accuracy": [
        "balanced_accuracy",
        "balanced_acc",
        "val_balanced_accuracy"
    ],
    "macro_precision": [
        "macro_precision",
        "precision_macro"
    ],
    "macro_recall": [
        "macro_recall",
        "recall_macro"
    ],
    "macro_f1": [
        "macro_f1",
        "macro_f1_score",
        "f1_macro",
        "f1_score"
    ]
}


# ============================================================
# 4. METRIC EXTRACTION
# ============================================================

def find_metric(row, columns, possible_names):

    for name in possible_names:

        if name in columns:

            value = pd.to_numeric(
                row[name],
                errors="coerce"
            )

            if pd.notna(value):
                return float(value)

    return None


def convert_to_percentage(value):

    if value is None:
        return None

    if 0 <= value <= 1.5:
        return value * 100

    return value


# ============================================================
# 5. READ MODEL RESULTS
# ============================================================

def read_model_results():

    records = []
    missing_files = []

    print("\nREADING MODEL RESULTS")
    print("=" * 75)

    for model_name, folder_name in MODELS.items():

        metrics_file = (
            RESULTS_DIR
            / folder_name
            / "validation_metrics.csv"
        )

        if not metrics_file.exists():

            print(
                f"MISSING: {model_name} -> {metrics_file}"
            )

            missing_files.append(model_name)
            continue

        try:

            df = pd.read_csv(metrics_file)

            if df.empty:
                print(f"EMPTY FILE: {model_name}")
                missing_files.append(model_name)
                continue

            df.columns = [
                str(column).strip().lower()
                for column in df.columns
            ]

            row = df.iloc[0]

            result = {
                "Model": model_name
            }

            for metric_name, aliases in ALIASES.items():

                value = find_metric(
                    row,
                    df.columns,
                    aliases
                )

                result[metric_name] = (
                    convert_to_percentage(value)
                )

            result["Source_File"] = str(metrics_file)

            records.append(result)

            print(f"LOADED: {model_name}")

        except Exception as error:

            print(
                f"ERROR reading {model_name}: {error}"
            )

            missing_files.append(model_name)

    return records, missing_files


# ============================================================
# 6. CREATE COMPARISON TABLE
# ============================================================

def create_comparison(records):

    if not records:
        raise RuntimeError(
            "No model metrics were successfully loaded."
        )

    df = pd.DataFrame(records)

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ]

    # Rank by macro F1, then balanced accuracy.
    df = df.sort_values(
        by=[
            "macro_f1",
            "balanced_accuracy"
        ],
        ascending=False,
        na_position="last"
    ).reset_index(drop=True)

    df.insert(
        0,
        "Rank",
        range(1, len(df) + 1)
    )

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        float_format="%.4f"
    )

    print("\n" + "=" * 90)
    print("UNIFIED MODEL VALIDATION COMPARISON")
    print("=" * 90)

    display_columns = [
        "Rank",
        "Model",
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ]

    print(
        df[display_columns].to_string(
            index=False,
            formatters={
                column: (
                    lambda value:
                    "N/A" if pd.isna(value)
                    else f"{value:.2f}%"
                )
                for column in metric_columns
            }
        )
    )

    print("\nComparison CSV saved:")
    print(OUTPUT_CSV)

    return df


# ============================================================
# 7. ACCURACY COMPARISON CHART
# ============================================================

def create_accuracy_chart(df):

    plot_df = df.dropna(
        subset=["accuracy"]
    ).copy()

    if plot_df.empty:
        print("No accuracy values available for chart.")
        return

    plt.figure(figsize=(11, 6))

    plt.bar(
        plot_df["Model"],
        plot_df["accuracy"]
    )

    plt.title(
        "EEG Motor Imagery - Validation Accuracy"
    )

    plt.xlabel("Model")
    plt.ylabel("Accuracy (%)")

    plt.ylim(0, 100)
    plt.xticks(rotation=35, ha="right")

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_CHART,
        dpi=300
    )

    plt.close()

    print("\nAccuracy chart saved:")
    print(OUTPUT_CHART)


# ============================================================
# 8. MACRO F1 COMPARISON CHART
# ============================================================

def create_f1_chart(df):

    plot_df = df.dropna(
        subset=["macro_f1"]
    ).copy()

    if plot_df.empty:
        print("No macro F1 values available for chart.")
        return

    plt.figure(figsize=(11, 6))

    plt.bar(
        plot_df["Model"],
        plot_df["macro_f1"]
    )

    plt.title(
        "EEG Motor Imagery - Validation Macro F1"
    )

    plt.xlabel("Model")
    plt.ylabel("Macro F1 (%)")

    plt.ylim(0, 100)
    plt.xticks(rotation=35, ha="right")

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_F1_CHART,
        dpi=300
    )

    plt.close()

    print("\nMacro F1 chart saved:")
    print(OUTPUT_F1_CHART)


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("NEURODECODE-BCI MODEL COMPARISON")
    print("=" * 75)

    records, missing_files = read_model_results()

    if not records:

        print("\nNo valid model results found.")
        return

    df = create_comparison(records)

    create_accuracy_chart(df)
    create_f1_chart(df)

    print("\nMISSING OR UNREADABLE MODEL RESULTS")

    if missing_files:
        for model in missing_files:
            print("-", model)
    else:
        print("None")

    print("\nIMPORTANT:")
    print(
        "These are validation results, not final test results."
    )

    print(
        "Test participants have not been evaluated."
    )

    print("\nCOMPARISON COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
