"""
Reusable model evaluation utilities for churn classification experiments.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .preprocessing import PROJECT_ROOT

METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1_score"]
CLASS_LABELS = ["No Churn", "Churn"]


def compute_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Return accuracy, precision, recall, and F1 for binary churn labels."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def get_confusion_matrix(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """Compute a 2x2 confusion matrix."""
    return confusion_matrix(y_true, y_pred)


def get_classification_report_text(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> str:
    """Format sklearn classification report as text."""
    return classification_report(
        y_true,
        y_pred,
        target_names=["No Churn (0)", "Churn (1)"],
        zero_division=0,
    )


def confusion_matrix_to_dataframe(cm: np.ndarray) -> pd.DataFrame:
    """Convert confusion matrix array to a labeled DataFrame."""
    return pd.DataFrame(
        cm,
        index=[f"Actual {label}" for label in CLASS_LABELS],
        columns=[f"Pred {label}" for label in CLASS_LABELS],
    )


def evaluate_model(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
) -> dict:
    """
    Full evaluation record for one model.

    Returns dict with metrics, confusion matrix, report, and predictions.
    """
    metrics = compute_metrics(y_true, y_pred)
    cm = get_confusion_matrix(y_true, y_pred)
    report = get_classification_report_text(y_true, y_pred)

    return {
        "model": model_name,
        "metrics": metrics,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_pred": y_pred,
    }


def evaluate_classifier(
    model,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    model_name: str,
) -> dict:
    """Predict with a fitted estimator and return an evaluation record."""
    y_pred = model.predict(X_test)
    return evaluate_model(y_test, y_pred, model_name=model_name)


def results_to_comparison_table(results: list[dict]) -> pd.DataFrame:
    """Build a comparison table from a list of evaluation result dicts."""
    rows = []
    for result in results:
        row = {"model": result["model"], **result["metrics"]}
        if "is_best" in result:
            row["is_best"] = result["is_best"]
        if "best_cv_score" in result:
            row["best_cv_f1"] = result["best_cv_score"]
        rows.append(row)

    return pd.DataFrame(rows)


def save_comparison_table(
    comparison_df: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Save comparison table to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(path, index=False)
    return path


def load_comparison_table(path: Path | str) -> pd.DataFrame:
    """Load a model comparison CSV."""
    return pd.read_csv(path)


def identify_best_model(
    comparison_df: pd.DataFrame,
    metric: str = "f1_score",
) -> str:
    """Return the model name with the highest value for the given metric."""
    if metric not in comparison_df.columns:
        raise ValueError(f"Metric '{metric}' not in comparison table.")
    idx = comparison_df[metric].idxmax()
    return str(comparison_df.loc[idx, "model"])


def mark_best_model(
    comparison_df: pd.DataFrame,
    metric: str = "f1_score",
) -> pd.DataFrame:
    """Add or update is_best column based on the chosen metric."""
    df = comparison_df.copy()
    best_name = identify_best_model(df, metric=metric)
    df["is_best"] = df["model"] == best_name
    return df


def save_evaluation_bundle(
    result: dict,
    output_dir: Path | str,
    prefix: str = "",
) -> dict[str, Path]:
    """Save metrics CSV, confusion matrix CSV, and classification report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    slug = result["model"].lower().replace(" ", "_").replace("-", "_")
    file_prefix = f"{prefix}_{slug}" if prefix else slug

    metrics_path = output_dir / f"{file_prefix}_metrics.csv"
    pd.DataFrame([{"model": result["model"], **result["metrics"]}]).to_csv(
        metrics_path,
        index=False,
    )

    cm_path = output_dir / f"{file_prefix}_confusion_matrix.csv"
    confusion_matrix_to_dataframe(result["confusion_matrix"]).to_csv(cm_path)

    report_path = output_dir / f"{file_prefix}_classification_report.txt"
    report_path.write_text(
        f"Model: {result['model']}\n\n{result['classification_report']}",
        encoding="utf-8",
    )

    return {
        "metrics": metrics_path,
        "confusion_matrix": cm_path,
        "classification_report": report_path,
    }


def evaluate_results_summary(results: list[dict]) -> pd.DataFrame:
    """Shortcut: comparison table with best model flagged by F1."""
    comparison_df = results_to_comparison_table(results)
    return mark_best_model(comparison_df, metric="f1_score")


def load_results_from_comparison_csv(
    comparison_path: Path | str,
    results_dir: Path | str | None = None,
    prefix: str = "optimized",
) -> list[dict]:
    """
    Rebuild minimal result dicts from saved CSV artifacts.

    Useful for regenerating plots without retraining.
    """
    comparison_path = Path(comparison_path)
    results_dir = Path(results_dir) if results_dir else comparison_path.parent
    comparison_df = load_comparison_table(comparison_path)

    results = []
    for _, row in comparison_df.iterrows():
        model_name = row["model"]
        slug = model_name.lower().replace(" ", "_").replace("-", "_")
        cm_path = results_dir / f"{prefix}_{slug}_confusion_matrix.csv"

        metrics = {col: float(row[col]) for col in METRIC_COLUMNS if col in row}
        cm = pd.read_csv(cm_path, index_col=0).values if cm_path.exists() else None

        result = {
            "model": model_name,
            "metrics": metrics,
            "is_best": bool(row.get("is_best", False)),
        }
        if cm is not None:
            result["confusion_matrix"] = cm
        results.append(result)

    return results
