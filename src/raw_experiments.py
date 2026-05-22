"""
Baseline (raw) churn classification experiments.

Trains models with default settings on the standard preprocessing pipeline.
No hyperparameter tuning or preprocessing optimization.

Outputs go to outputs/raw_results/ and outputs/plots/ (raw_* files).
These artifacts are for notebooks/reports only — NOT for the Streamlit dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from .evaluate import compute_metrics, evaluate_model
from .preprocessing import PROJECT_ROOT, prepare_train_test_data

# Output locations (report / notebook only)
RAW_RESULTS_DIR = PROJECT_ROOT / "outputs" / "raw_results"
RAW_PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"

RANDOM_STATE = 42


class RuleBasedChurnClassifier(BaseEstimator, ClassifierMixin):
    """
    Simple if-then rules on raw Telco columns (no learning / tuning).

    Scores each customer; predicts churn (1) when score >= threshold.
    """

    def __init__(self, threshold: int = 3):
        self.threshold = threshold

    def fit(self, X, y=None):
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        score = np.zeros(len(X), dtype=int)

        score += (X["Contract"] == "Month-to-month").astype(int) * 2
        score += (X["tenure"] < 12).astype(int) * 2
        score += (X["PaymentMethod"] == "Electronic check").astype(int) * 1
        score += (X["InternetService"] == "Fiber optic").astype(int) * 1
        score += (X["Contract"] == "Two year").astype(int) * -3
        score += (X["Partner"] == "No").astype(int) * 1

        return (score >= self.threshold).astype(int)


def get_raw_models() -> dict[str, object]:
    """Return model instances with fixed (non-optimized) hyperparameters."""
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Rule-Based Classifier": RuleBasedChurnClassifier(),
        "SVM Linear": SVC(kernel="linear", random_state=RANDOM_STATE),
        "SVM RBF": SVC(kernel="rbf", random_state=RANDOM_STATE),
        "SVM Polynomial": SVC(
            kernel="poly",
            degree=3,
            random_state=RANDOM_STATE,
        ),
    }


def _slugify(model_name: str) -> str:
    return model_name.lower().replace(" ", "_").replace("-", "_")


def evaluate_predictions(
    model_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict:
    """Backward-compatible wrapper around evaluate.evaluate_model."""
    return evaluate_model(y_true, y_pred, model_name=model_name)


def train_and_evaluate_model(
    model_name: str,
    model,
    data: dict,
) -> dict:
    """Fit one model and evaluate on the test set."""
    if model_name == "Rule-Based Classifier":
        model.fit(data["X_train"], data["y_train"])
        y_pred = model.predict(data["X_test"])
    else:
        model.fit(data["X_train_processed"], data["y_train"])
        y_pred = model.predict(data["X_test_processed"])

    return evaluate_predictions(model_name, data["y_test"], y_pred)


def plot_confusion_matrix(
    result: dict,
    output_path: Path,
) -> None:
    """Save a confusion matrix heatmap for one model."""
    cm = result["confusion_matrix"]
    labels = ["No Churn", "Churn"]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {result['model']} (Raw Experiment)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(
    comparison_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Bar chart comparing accuracy, precision, recall, and F1 across models."""
    plot_df = comparison_df.set_index("model")
    metrics = ["accuracy", "precision", "recall", "f1_score"]

    fig, ax = plt.subplots(figsize=(12, 6))
    plot_df[metrics].plot(kind="bar", ax=ax, width=0.8)
    ax.set_title("Raw Experiment — Model Comparison (No Tuning)")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Metric")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_model_results(result: dict, results_dir: Path) -> None:
    """Write per-model CSV/text files."""
    slug = _slugify(result["model"])
    metrics = result["metrics"]

    pd.DataFrame([{"model": result["model"], **metrics}]).to_csv(
        results_dir / f"raw_{slug}_metrics.csv",
        index=False,
    )

    cm_df = pd.DataFrame(
        result["confusion_matrix"],
        index=["Actual No Churn", "Actual Churn"],
        columns=["Pred No Churn", "Pred Churn"],
    )
    cm_df.to_csv(results_dir / f"raw_{slug}_confusion_matrix.csv")

    report_path = results_dir / f"raw_{slug}_classification_report.txt"
    report_path.write_text(
        f"Model: {result['model']}\n\n{result['classification_report']}",
        encoding="utf-8",
    )


def save_comparison_table(
    all_results: list[dict],
    results_dir: Path,
) -> pd.DataFrame:
    """Save a single comparison table for all models."""
    rows = []
    for result in all_results:
        rows.append({"model": result["model"], **result["metrics"]})

    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(results_dir / "raw_model_comparison.csv", index=False)
    return comparison_df


def save_summary_json(all_results: list[dict], results_dir: Path) -> None:
    """Save machine-readable summary (metrics only)."""
    summary = []
    for result in all_results:
        summary.append(
            {
                "model": result["model"],
                **result["metrics"],
                "confusion_matrix": result["confusion_matrix"].tolist(),
            }
        )

    path = results_dir / "raw_experiments_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_raw_experiments(
    data_path: Path | str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Train all raw models, evaluate, and save tables/plots.

    Returns dict with comparison_df, all_results, and output paths.
    """
    RAW_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    data = prepare_train_test_data(
        data_path=data_path,
        test_size=test_size,
        random_state=random_state,
    )

    all_results: list[dict] = []

    for model_name, model in get_raw_models().items():
        print(f"Training: {model_name} ...")
        result = train_and_evaluate_model(model_name, model, data)
        all_results.append(result)
        save_model_results(result, RAW_RESULTS_DIR)

        slug = _slugify(model_name)
        plot_confusion_matrix(
            result,
            RAW_PLOTS_DIR / f"raw_confusion_matrix_{slug}.png",
        )

    comparison_df = save_comparison_table(all_results, RAW_RESULTS_DIR)
    save_summary_json(all_results, RAW_RESULTS_DIR)

    combined_report_path = RAW_RESULTS_DIR / "raw_all_classification_reports.txt"
    report_blocks = [
        f"=== {r['model']} ===\n{r['classification_report']}" for r in all_results
    ]
    combined_report_path.write_text("\n\n".join(report_blocks), encoding="utf-8")

    plot_metrics_comparison(
        comparison_df,
        RAW_PLOTS_DIR / "raw_model_metrics_comparison.png",
    )

    print("\nRaw experiments complete.")
    print(f"Results: {RAW_RESULTS_DIR}")
    print(f"Plots:   {RAW_PLOTS_DIR}")
    print("\nComparison table:")
    print(comparison_df.to_string(index=False))

    return {
        "comparison_df": comparison_df,
        "all_results": all_results,
        "results_dir": RAW_RESULTS_DIR,
        "plots_dir": RAW_PLOTS_DIR,
    }


if __name__ == "__main__":
    run_raw_experiments()
