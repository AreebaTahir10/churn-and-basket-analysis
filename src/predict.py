"""
Churn prediction utilities for saved models and Streamlit.

Loads pretrained pipelines from saved_models/, preprocesses user input,
and returns churn label with probabilities.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .preprocessing import (
    CATEGORICAL_FEATURES,
    ID_COLUMN,
    INPUT_FEATURES,
    PROJECT_ROOT,
    TARGET_COLUMN,
    clean_dataset,
    engineer_features,
    get_input_feature_columns,
    handle_missing_values,
    load_dataset,
)
from .optimized_models import TunedChurnClassifier
from .raw_experiments import RuleBasedChurnClassifier

SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
DEFAULT_MODEL_PATH = SAVED_MODELS_DIR / "best_churn_model.joblib"
BEST_MODEL_INFO_PATH = (
    PROJECT_ROOT / "outputs" / "optimized_results" / "optimized_best_model.json"
)

FEATURE_COLUMNS = get_input_feature_columns()
CHURN_LABELS = {0: "No", 1: "Yes"}


def get_feature_columns() -> list[str]:
    """Return ordered raw input columns expected before feature engineering."""
    return get_input_feature_columns()


@lru_cache(maxsize=1)
def get_field_options() -> dict[str, list[Any]]:
    """
    Categorical options for Streamlit select boxes.

    Built from the training dataset when available.
    """
    defaults: dict[str, list[Any]] = {
        "gender": ["Female", "Male"],
        "SeniorCitizen": [0, 1],
        "Partner": ["Yes", "No"],
        "Dependents": ["Yes", "No"],
        "PhoneService": ["Yes", "No"],
        "MultipleLines": ["Yes", "No", "No phone service"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["Yes", "No", "No internet service"],
        "OnlineBackup": ["Yes", "No", "No internet service"],
        "DeviceProtection": ["Yes", "No", "No internet service"],
        "TechSupport": ["Yes", "No", "No internet service"],
        "StreamingTV": ["Yes", "No", "No internet service"],
        "StreamingMovies": ["Yes", "No", "No internet service"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["Yes", "No"],
        "PaymentMethod": [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    }

    try:
        df = clean_dataset(load_dataset())
        for column in CATEGORICAL_FEATURES:
            if column in df.columns and column in INPUT_FEATURES:
                defaults[column] = sorted(df[column].dropna().unique().tolist())
    except FileNotFoundError:
        pass

    return defaults


def get_streamlit_input_schema() -> list[dict[str, Any]]:
    """
    Field metadata for building Streamlit forms.

    Each item: name, label, input_type, options (if any), default.
    """
    options = get_field_options()
    schema = [
        {
            "name": "gender",
            "label": "Gender",
            "input_type": "select",
            "options": options["gender"],
            "default": options["gender"][0],
        },
        {
            "name": "SeniorCitizen",
            "label": "Senior Citizen",
            "input_type": "select",
            "options": options["SeniorCitizen"],
            "default": 0,
        },
        {
            "name": "Partner",
            "label": "Partner",
            "input_type": "select",
            "options": options["Partner"],
            "default": "No",
        },
        {
            "name": "Dependents",
            "label": "Dependents",
            "input_type": "select",
            "options": options["Dependents"],
            "default": "No",
        },
        {
            "name": "tenure",
            "label": "Tenure (months)",
            "input_type": "number",
            "min_value": 0,
            "max_value": 100,
            "default": 12,
        },
        {
            "name": "PhoneService",
            "label": "Phone Service",
            "input_type": "select",
            "options": options["PhoneService"],
            "default": "Yes",
        },
        {
            "name": "MultipleLines",
            "label": "Multiple Lines",
            "input_type": "select",
            "options": options["MultipleLines"],
            "default": "No",
        },
        {
            "name": "InternetService",
            "label": "Internet Service",
            "input_type": "select",
            "options": options["InternetService"],
            "default": "DSL",
        },
        {
            "name": "OnlineSecurity",
            "label": "Online Security",
            "input_type": "select",
            "options": options["OnlineSecurity"],
            "default": "No",
        },
        {
            "name": "OnlineBackup",
            "label": "Online Backup",
            "input_type": "select",
            "options": options["OnlineBackup"],
            "default": "No",
        },
        {
            "name": "DeviceProtection",
            "label": "Device Protection",
            "input_type": "select",
            "options": options["DeviceProtection"],
            "default": "No",
        },
        {
            "name": "TechSupport",
            "label": "Tech Support",
            "input_type": "select",
            "options": options["TechSupport"],
            "default": "No",
        },
        {
            "name": "StreamingTV",
            "label": "Streaming TV",
            "input_type": "select",
            "options": options["StreamingTV"],
            "default": "No",
        },
        {
            "name": "StreamingMovies",
            "label": "Streaming Movies",
            "input_type": "select",
            "options": options["StreamingMovies"],
            "default": "No",
        },
        {
            "name": "Contract",
            "label": "Contract",
            "input_type": "select",
            "options": options["Contract"],
            "default": "Month-to-month",
        },
        {
            "name": "PaperlessBilling",
            "label": "Paperless Billing",
            "input_type": "select",
            "options": options["PaperlessBilling"],
            "default": "Yes",
        },
        {
            "name": "PaymentMethod",
            "label": "Payment Method",
            "input_type": "select",
            "options": options["PaymentMethod"],
            "default": "Electronic check",
        },
        {
            "name": "MonthlyCharges",
            "label": "Monthly Charges",
            "input_type": "number",
            "min_value": 0.0,
            "max_value": 200.0,
            "default": 70.0,
        },
        {
            "name": "TotalCharges",
            "label": "Total Charges",
            "input_type": "number",
            "min_value": 0.0,
            "max_value": 10000.0,
            "default": 100.0,
        },
    ]
    return schema


def list_available_models() -> list[Path]:
    """List joblib files in saved_models/."""
    if not SAVED_MODELS_DIR.exists():
        return []
    return sorted(SAVED_MODELS_DIR.glob("*.joblib"))


def load_best_model_info() -> dict | None:
    """Load metadata for the best saved model."""
    if not BEST_MODEL_INFO_PATH.exists():
        return None
    return json.loads(BEST_MODEL_INFO_PATH.read_text(encoding="utf-8"))


def load_pretrained_model(model_path: Path | str | None = None):
    """
    Load a joblib model from saved_models/.

    Defaults to best_churn_model.joblib.
    """
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}. Run python -m src.optimized_models first."
        )
    return joblib.load(path)


def _is_rule_based_model(model) -> bool:
    if isinstance(model, TunedChurnClassifier):
        return _is_rule_based_model(model.pipeline)
    if isinstance(model, RuleBasedChurnClassifier):
        return True
    if hasattr(model, "named_steps"):
        classifier = model.named_steps.get("classifier")
        return isinstance(classifier, RuleBasedChurnClassifier)
    return False


def preprocess_input(
    user_input: dict[str, Any] | pd.Series | pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert user input to a one-row DataFrame with correct columns and cleaning.

    Accepts a dict (Streamlit form), Series, or DataFrame.
    """
    if isinstance(user_input, dict):
        df = pd.DataFrame([user_input])
    elif isinstance(user_input, pd.Series):
        df = pd.DataFrame([user_input.to_dict()])
    else:
        df = user_input.copy()
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

    # Drop columns not used for prediction
    for col in (TARGET_COLUMN, ID_COLUMN):
        if col in df.columns:
            df = df.drop(columns=[col])

    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    df = df[FEATURE_COLUMNS]
    df = handle_missing_values(df)

    # Match training dtypes
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df["tenure"] = df["tenure"].astype(int)
    df["MonthlyCharges"] = df["MonthlyCharges"].astype(float)
    df["TotalCharges"] = df["TotalCharges"].astype(float)

    return engineer_features(df)


def _resolve_estimator(model):
    """Unwrap TunedChurnClassifier if present."""
    if isinstance(model, TunedChurnClassifier):
        return model
    return model


def _get_probabilities(model, features: pd.DataFrame) -> tuple[float, float]:
    """Return (P(No churn), P(Churn))."""
    model = _resolve_estimator(model)

    if _is_rule_based_model(model):
        pred = int(model.predict(features)[0])
        if pred == 1:
            return 0.0, 1.0
        return 1.0, 0.0

    if isinstance(model, TunedChurnClassifier):
        proba = model.predict_proba(features)[0]
        return float(proba[0]), float(proba[1])

    if not hasattr(model, "predict_proba"):
        raise AttributeError("Loaded model does not support probability estimates.")

    proba = model.predict_proba(features)[0]
    classes = list(model.classes_)
    prob_map = {int(cls): float(p) for cls, p in zip(classes, proba)}
    return prob_map.get(0, 0.0), prob_map.get(1, 0.0)


def predict_churn(
    user_input: dict[str, Any] | pd.Series | pd.DataFrame,
    model_path: Path | str | None = None,
    model=None,
) -> dict[str, Any]:
    """
    Predict customer churn from user input.

    Returns
    -------
    dict with keys:
        - prediction: "Yes" or "No"
        - prediction_code: 1 (churn) or 0 (no churn)
        - probability_no_churn, probability_churn, confidence
        - model_path, model_name (if metadata available)
    """
    features = preprocess_input(user_input)

    if model is None:
        path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        model = load_pretrained_model(path)
    else:
        path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

    prob_no, prob_yes = _get_probabilities(model, features)
    # Derive prediction from argmax of probabilities so the label and confidence
    # are always consistent for ALL models (including SVM RBF and Polynomial
    # whose predict() threshold may diverge from predict_proba argmax).
    pred_code = 1 if prob_yes > prob_no else 0
    confidence = prob_yes if pred_code == 1 else prob_no

    info = load_best_model_info()
    model_name = info.get("model") if info and path.name == "best_churn_model.joblib" else path.stem

    return {
        "prediction": CHURN_LABELS[pred_code],
        "prediction_code": pred_code,
        "churn": CHURN_LABELS[pred_code],
        "probability_no_churn": round(prob_no, 4),
        "probability_churn": round(prob_yes, 4),
        "confidence": round(confidence, 4),
        "model_path": str(path),
        "model_name": model_name,
    }


def predict_churn_batch(
    user_inputs: pd.DataFrame,
    model_path: Path | str | None = None,
    model=None,
) -> pd.DataFrame:
    """Predict churn for multiple rows."""
    if model is None:
        model = load_pretrained_model(model_path)

    features = preprocess_input(user_inputs)
    codes = model.predict(features)

    results = []
    for i in range(len(features)):
        row = features.iloc[[i]]
        code = int(codes[i])
        prob_no, prob_yes = _get_probabilities(model, row)
        results.append(
            {
                "prediction": CHURN_LABELS[code],
                "prediction_code": code,
                "probability_no_churn": round(prob_no, 4),
                "probability_churn": round(prob_yes, 4),
                "confidence": round(prob_yes if code == 1 else prob_no, 4),
            }
        )

    return pd.DataFrame(results)


def get_example_input() -> dict[str, Any]:
    """Sample customer record for Streamlit demo defaults."""
    try:
        df = clean_dataset(load_dataset())
        if TARGET_COLUMN in df.columns:
            sample = df.drop(columns=[TARGET_COLUMN])
        else:
            sample = df
        if ID_COLUMN in sample.columns:
            sample = sample.drop(columns=[ID_COLUMN])
        return sample.iloc[0][FEATURE_COLUMNS].to_dict()
    except FileNotFoundError:
        schema = get_streamlit_input_schema()
        return {field["name"]: field["default"] for field in schema}


if __name__ == "__main__":
    example = get_example_input()
    result = predict_churn(example)
    print("Example prediction:")
    for key, value in result.items():
        print(f"  {key}: {value}")
