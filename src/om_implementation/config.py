
"""
NeuroDecode-BCI-I
Om's Machine Learning Implementation
Central configuration file
"""

from pathlib import Path
import random
import numpy as np
import tensorflow as tf

# --------------------------------------------------
# 1. PROJECT DIRECTORIES
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "subjects_4_40Hz"

SPLIT_FILE = PROJECT_ROOT / "reports" / "subject_splits.csv"

MODEL_DIR = PROJECT_ROOT / "models" / "om"

RESULT_DIR = PROJECT_ROOT / "results" / "om"

REPORT_DIR = PROJECT_ROOT / "reports" / "om"

# Create output directories
for directory in [MODEL_DIR, RESULT_DIR, REPORT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. REPRODUCIBILITY
# --------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# --------------------------------------------------
# 3. DATASET CONFIGURATION
# --------------------------------------------------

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
    "both_feet"
]


# --------------------------------------------------
# 4. SUBJECT-WISE DATA SPLIT
# --------------------------------------------------

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

SPLIT_COLUMN = "split"
SUBJECT_COLUMN = "subject"


# --------------------------------------------------
# 5. PREPROCESSING
# --------------------------------------------------

NORMALIZE = True

# Statistics must be calculated using training data only.
NORMALIZATION_EPSILON = 1e-8


# --------------------------------------------------
# 6. MODEL CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "ShallowConvNet_V2B"

BATCH_SIZE = 32

EPOCHS = 120

LEARNING_RATE = 0.0005

NUM_WORKERS = 1


# --------------------------------------------------
# 7. OUTPUT FILES
# --------------------------------------------------

MODEL_PATH = MODEL_DIR / "om_final_model.keras"

CONFIG_PATH = MODEL_DIR / "model_config.json"

HISTORY_PATH = RESULT_DIR / "training_history.csv"

METRICS_PATH = RESULT_DIR / "evaluation_metrics.csv"

PREDICTIONS_PATH = RESULT_DIR / "predictions.csv"


# --------------------------------------------------
# 8. VALIDATION
# --------------------------------------------------

assert NUM_CLASSES == len(CLASS_NAMES)

assert TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO == 1.0

assert INPUT_SHAPE == (64, 513)

print("Om Configuration Loaded Successfully")
print("Dataset:", DATA_DIR)
print("Split file:", SPLIT_FILE)
print("Model:", MODEL_NAME)
print("Input shape:", INPUT_SHAPE)
print("Classes:", CLASS_NAMES)
