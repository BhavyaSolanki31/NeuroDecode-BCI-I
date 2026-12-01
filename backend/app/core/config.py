from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Backend configuration
PROJECT_NAME = "NeuroDecode BCI Backend"
VERSION = "1.0.0"
API_PREFIX = "/api"

# EEG configuration
EEG_CHANNELS = 64
EEG_SAMPLES = 513
NUM_CLASSES = 4

CLASS_NAMES = [
    "left_hand",
    "right_hand",
    "both_hands",
    "both_feet",
]

# API settings
HOST = "127.0.0.1"
PORT = 8000