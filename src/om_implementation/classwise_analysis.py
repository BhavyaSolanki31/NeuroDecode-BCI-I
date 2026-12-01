
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report

RESULT_DIR = Path("results/om")
REPORT_DIR = Path("reports/om")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    RESULT_DIR / "inference_predictions.csv"
)

y_true = df["actual_label"]
y_pred = df["predicted_label"]

class_names = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet"
]

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3],
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

result = pd.DataFrame(report).transpose()

result.to_csv(
    REPORT_DIR / "om_classwise_analysis.csv"
)

print("\n===== OM CLASS-WISE ANALYSIS =====")
print(result)

print("\nSaved: reports/om/om_classwise_analysis.csv")

