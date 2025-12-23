import json
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    PREPROCESSOR_PATH,
    TARGET_COLUMN,
)


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Please download the Kaggle/Bengaluru house price dataset and save it as data.csv."
        )
    df = pd.read_csv(path)
    return df


def _parse_total_sqft(value) -> float:
    """
    Convert the total_sqft field to a numeric value.
    Handles ranges like '1200 - 1500' by taking the mean.
    Returns NaN when it cannot parse.
    """
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if "-" in text:
        parts = text.split("-")
        try:
            nums = [float(p) for p in parts]
            return float(np.mean(nums))
        except ValueError:
            return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Clean and prepare the dataset.
    Uses only total_sqft_clean, bhk, and location as features.
    """
    required_raw = [
        "total_sqft",
        "size",
        "location",
        TARGET_COLUMN,
    ]
    missing_raw = [col for col in required_raw if col not in df.columns]
    if missing_raw:
        raise ValueError(
            f"The dataset is missing required columns: {missing_raw}. "
            "Please adjust config.py or use a compatible dataset."
        )

    df = df.copy()

    # Clean total_sqft
    df["total_sqft_clean"] = df["total_sqft"].apply(_parse_total_sqft)

    # Derive bhk from size (e.g., "2 BHK" or "4 Bedroom")
    def _parse_bhk(text) -> float:
        if pd.isna(text):
            return np.nan
        parts = str(text).split()
        try:
            return float(parts[0])
        except (ValueError, IndexError):
            return np.nan

    df["bhk"] = df["size"].apply(_parse_bhk)

    # Target
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")
    y = df[TARGET_COLUMN]

    # Filter out rows with missing critical values
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    df_features = df[feature_cols].copy()
    mask = ~y.isna()
    for col in NUMERIC_FEATURES:
        mask &= ~df_features[col].isna()

    df_features = df_features[mask]
    y = y[mask]

    return df_features, y


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def build_model() -> RandomForestRegressor:
    # A reasonably strong baseline model; parameters can be tuned later
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    return model


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
) -> None:
    print(f"Loading data from {data_path}...")
    df = load_data(data_path)

    print("Preparing features...")
    X, y = prepare_features(df)

    print("Splitting train/validation...")
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Building pipeline...")
    preprocessor = build_preprocessor()
    model = build_model()

    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    print("Training model...")
    clf.fit(X_train, y_train)

    print("Evaluating on validation set...")
    y_pred = clf.predict(X_valid)

    mae = mean_absolute_error(y_valid, y_pred)
    rmse = mean_squared_error(y_valid, y_pred, squared=False)
    r2 = r2_score(y_valid, y_pred)

    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
    }

    print("Metrics:", metrics)

    # Persist model and preprocessing separately for flexibility in the UI
    print(f"Saving artifacts to {ARTIFACTS_DIR}...")
    joblib.dump(clf.named_steps["model"], MODEL_PATH)
    joblib.dump(clf.named_steps["preprocessor"], PREPROCESSOR_PATH)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete.")


if __name__ == "__main__":
    train_and_evaluate()


