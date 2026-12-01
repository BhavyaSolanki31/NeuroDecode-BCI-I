from pathlib import Path
import random
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset paths
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "files" / "subjects_4_40Hz"
SPLIT_FILE = PROJECT_ROOT / "data" / "raw" / "files" / "subject_splits_4_40Hz.csv"

# Output directories
MODEL_DIR = PROJECT_ROOT / "models" / "om"
RESULT_DIR = PROJECT_ROOT / "results" / "om"
REPORT_DIR = PROJECT_ROOT / "reports" / "om"

for directory in [MODEL_DIR, RESULT_DIR, REPORT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Dataset configuration
NUM_SUBJECTS = 109
NUM_CHANNELS = 64
NUM_CLASSES = 4
SAMPLE_RATE = 128
NUM_SAMPLES = 513

INPUT_SHAPE = (NUM_CHANNELS, NUM_SAMPLES)

CLASS_NAMES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet",
]

# Subject-wise split
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

SPLIT_COLUMN = "split"
SUBJECT_COLUMN = "subject"

# Preprocessing
NORMALIZE = True
NORMALIZATION_EPSILON = 1e-8

# Model configuration
MODEL_NAME = "ShallowConvNet_V2B"
BATCH_SIZE = 32
EPOCHS = 120
LEARNING_RATE = 0.0005
NUM_WORKERS = 1

# Output files
MODEL_PATH = MODEL_DIR / "om_final_model.keras"
CONFIG_PATH = MODEL_DIR / "model_config.json"
HISTORY_PATH = RESULT_DIR / "training_history.csv"
METRICS_PATH = RESULT_DIR / "evaluation_metrics.csv"
PREDICTIONS_PATH = RESULT_DIR / "predictions.csv"

# Validation
assert NUM_CLASSES == len(CLASS_NAMES)
assert abs(TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO - 1.0) < 1e-6
assert INPUT_SHAPE == (64, 513)

print("Om Configuration Loaded Successfully")
print("Dataset:", DATA_DIR)
print("Split file:", SPLIT_FILE)
print("Model:", MODEL_NAME)
print("Input shape:", INPUT_SHAPE)
print("Classes:", CLASS_NAMES)