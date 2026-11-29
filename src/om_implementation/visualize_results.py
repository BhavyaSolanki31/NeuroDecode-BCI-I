
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# =====================================
# PATHS
# =====================================

RESULT_DIR = Path("results/om")
REPORT_DIR = Path("reports/om")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = RESULT_DIR / "training_history.csv"
CM_FILE = RESULT_DIR / "inference_confusion_matrix.csv"
METRICS_FILE = RESULT_DIR / "inference_metrics.json"

CLASS_NAMES = [
    "Left Hand",
    "Right Hand",
    "Both Hands",
    "Both Feet"
]


# =====================================
# 1. TRAINING HISTORY
# =====================================

print("Loading training history...")

history = pd.read_csv(HISTORY_FILE)

print("Available columns:", history.columns.tolist())

# Accuracy graph
plt.figure(figsize=(9, 5))

plt.plot(
    history["accuracy"] * 100,
    label="Training Accuracy"
)

plt.plot(
    history["val_accuracy"] * 100,
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Om - Training vs Validation Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "om_accuracy_graph.png",
    dpi=300
)

plt.close()


# =====================================
# 2. LOSS GRAPH
# =====================================

plt.figure(figsize=(9, 5))

plt.plot(
    history["loss"],
    label="Training Loss"
)

plt.plot(
    history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Om - Training vs Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "om_loss_graph.png",
    dpi=300
)

plt.close()


# =====================================
# 3. CONFUSION MATRIX
# =====================================

print("Creating confusion matrix...")

cm = pd.read_csv(
    CM_FILE,
    index_col=0
).values

plt.figure(figsize=(8, 6))

plt.imshow(cm, interpolation="nearest")

plt.title("Om - Test Confusion Matrix")
plt.colorbar()

positions = np.arange(len(CLASS_NAMES))

plt.xticks(positions, CLASS_NAMES, rotation=20)
plt.yticks(positions, CLASS_NAMES)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "om_confusion_matrix.png",
    dpi=300
)

plt.close()


# =====================================
# 4. PERFORMANCE SUMMARY
# =====================================

with open(METRICS_FILE, "r") as f:
    metrics = json.load(f)

summary = {
    "Test Accuracy (%)": metrics["test_accuracy"] * 100,
    "Balanced Accuracy (%)": metrics["balanced_accuracy"] * 100,
    "Macro F1 (%)": metrics["macro_f1"] * 100,
    "Test Samples": metrics["test_samples"]
}

summary_df = pd.DataFrame(
    list(summary.items()),
    columns=["Metric", "Value"]
)

summary_df.to_csv(
    REPORT_DIR / "om_performance_summary.csv",
    index=False
)

print("\n========== VISUALIZATION COMPLETED ==========")

print(summary_df)

print("\nSaved files in:", REPORT_DIR)
