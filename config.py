"""
Configuration for the house price prediction project.
Update paths and feature lists here if you use a different Kaggle dataset.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Default dataset path (you can change this or override it via the UI)
DEFAULT_DATA_PATH = BASE_DIR / "data.csv"

# Where to save trained model and preprocessing pipeline
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# Target column in your dataset
TARGET_COLUMN = "price"

# Minimal feature set: total square feet (cleaned) and BHK, plus location
NUMERIC_FEATURES = [
    "total_sqft_clean",
    "bhk",
]

CATEGORICAL_FEATURES = [
    "location",
]


