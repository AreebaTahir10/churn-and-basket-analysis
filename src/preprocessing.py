"""
Telco Customer Churn — data loading and preprocessing.

Uses sklearn ColumnTransformer and Pipeline for encoding and scaling.
Engineered features (binning, ratios) are created before the transformer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Paths and column names
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "Telco-Customer-Churn.csv"
FALLBACK_DATA_PATH = PROJECT_ROOT / "Telco-Customer-Churn.csv"
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

# Raw columns expected from CSV / Streamlit forms (before engineering)
INPUT_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

# Engineered columns added by engineer_features()
ENGINEERED_NUMERIC = ["AvgChargePerMonth", "TenureToChargesRatio"]
ENGINEERED_CATEGORICAL = ["tenure_bin", "MonthlyCharges_bin", "TotalCharges_bin"]

# All columns fed into ColumnTransformer (after engineering)
NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    *ENGINEERED_NUMERIC,
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
    *ENGINEERED_CATEGORICAL,
]

# Backward-compatible aliases used elsewhere
LABEL_ENCODE_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]
ONE_HOT_FEATURES = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]


def get_input_feature_columns() -> list[str]:
    """Columns supplied by the user / raw dataset (pre-engineering)."""
    return INPUT_FEATURES.copy()


def get_model_feature_columns() -> list[str]:
    """Full feature set after engineering (for pipeline fitting)."""
    return INPUT_FEATURES + ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL


def resolve_data_path(data_path: Path | str | None = None) -> Path:
    """Return the CSV path to use (explicit path, data/, or project root)."""
    if data_path is not None:
        return Path(data_path)

    if DEFAULT_DATA_PATH.exists():
        return DEFAULT_DATA_PATH
    return FALLBACK_DATA_PATH


def load_dataset(data_path: Path | str | None = None) -> pd.DataFrame:
    """Load Telco-Customer-Churn.csv into a DataFrame."""
    path = resolve_data_path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix missing / invalid values.

    TotalCharges is stored as text; new customers may have blank values.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    for column in df.columns:
        if df[column].isna().any():
            if pd.api.types.is_numeric_dtype(df[column]):
                df[column] = df[column].fillna(df[column].median())
            else:
                df[column] = df[column].fillna(df[column].mode().iloc[0])

    return df


def handle_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows and duplicate customer IDs."""
    df = df.copy()
    df = df.drop_duplicates()
    if ID_COLUMN in df.columns:
        df = df.drop_duplicates(subset=[ID_COLUMN], keep="first")
    return df.reset_index(drop=True)


def encode_target(y: pd.Series) -> pd.Series:
    """Map Churn Yes/No to 1/0."""
    mapping = {"Yes": 1, "No": 0}
    encoded = y.map(mapping)
    if encoded.isna().any():
        raise ValueError(f"Unexpected Churn values: {y.unique().tolist()}")
    return encoded.astype(int)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Run all cleaning steps in order."""
    df = handle_missing_values(df)
    df = handle_duplicates(df)
    return df


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """
  Create binned and ratio features to improve separability.

    - tenure_bin / MonthlyCharges_bin / TotalCharges_bin: meaningful bins
    - AvgChargePerMonth: spend velocity
    - TenureToChargesRatio: monthly vs lifetime spend pattern
    """
    X = X.copy()

    tenure = X["tenure"].astype(float).clip(lower=0)
    monthly = X["MonthlyCharges"].astype(float).clip(lower=0)
    total = X["TotalCharges"].astype(float).clip(lower=0)

    X["AvgChargePerMonth"] = total / np.maximum(tenure, 1.0)
    X["TenureToChargesRatio"] = monthly / np.maximum(X["AvgChargePerMonth"], 1e-3)

    X["tenure_bin"] = pd.cut(
        tenure,
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"],
    ).astype(str)

    X["MonthlyCharges_bin"] = pd.cut(
        monthly,
        bins=[-np.inf, 35, 65, 90, np.inf],
        labels=["low", "medium", "high", "very_high"],
    ).astype(str)

    X["TotalCharges_bin"] = pd.cut(
        total,
        bins=[-np.inf, 500, 2000, 4000, np.inf],
        labels=["low", "medium", "high", "very_high"],
    ).astype(str)

    return X


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features (X) and target (y); drop ID column."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    y = encode_target(df[TARGET_COLUMN])
    X = df.drop(columns=[TARGET_COLUMN])

    if ID_COLUMN in X.columns:
        X = X.drop(columns=[ID_COLUMN])

    X = engineer_features(X)
    return X, y


def build_column_transformer() -> ColumnTransformer:
    """
    Apply scaling to numerics and one-hot encoding to all categoricals.

    OneHotEncoder(handle_unknown='ignore') handles unseen categories at inference.
    StandardScaler is required for SVM convergence and stability.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_preprocessing_pipeline() -> Pipeline:
    """Sklearn Pipeline that only runs preprocessing (no model yet)."""
    return Pipeline(
        steps=[
            ("preprocessor", build_column_transformer()),
        ]
    )


def stratified_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data with stratified sampling on the target."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def prepare_train_test_data(
    data_path: Path | str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    End-to-end: load, clean, split, and return a fitted preprocessing pipeline.

    Returns a dict with X_train, X_test, y_train, y_test, pipeline, and raw splits.
    """
    df = load_dataset(data_path)
    df = clean_dataset(df)
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    pipeline = build_preprocessing_pipeline()
    X_train_processed = pipeline.fit_transform(X_train, y_train)
    X_test_processed = pipeline.transform(X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_processed": X_train_processed,
        "X_test_processed": X_test_processed,
        "pipeline": pipeline,
    }


if __name__ == "__main__":
    result = prepare_train_test_data()
    print("Training samples:", len(result["y_train"]))
    print("Test samples:", len(result["y_test"]))
    print("Processed train shape:", result["X_train_processed"].shape)
