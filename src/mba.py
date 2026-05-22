"""
Market Basket Analysis for groceries transactions.

Implements Apriori and FP-Growth with association rule mining and visualizations.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from .preprocessing import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "groceries.csv"
DEFAULT_TXT_PATH = DATA_DIR / "groceries.txt"
FALLBACK_CSV_PATH = PROJECT_ROOT / "groceries.csv"
FALLBACK_TXT_PATH = PROJECT_ROOT / "groceries.txt"

MBA_RESULTS_DIR = PROJECT_ROOT / "outputs" / "reports"
MBA_PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"

DEFAULT_MIN_SUPPORT = 0.02
DEFAULT_MIN_CONFIDENCE = 0.3


def resolve_groceries_path(data_path: Path | str | None = None) -> Path:
    """Locate groceries file (csv or txt in data/ or project root)."""
    if data_path is not None:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path

    candidates = [
        DEFAULT_DATA_PATH,
        DEFAULT_TXT_PATH,
        FALLBACK_CSV_PATH,
        FALLBACK_TXT_PATH,
    ]
    # Any groceries.* in data/ (e.g. user-renamed files)
    if DATA_DIR.exists():
        candidates.extend(sorted(DATA_DIR.glob("groceries*")))

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Groceries dataset not found. Place groceries.csv or groceries.txt in the data/ folder."
    )


def load_transactions(data_path: Path | str | None = None) -> list[list[str]]:
    """Load comma-separated transactions from csv/txt (one transaction per line)."""
    path = resolve_groceries_path(data_path)
    transactions: list[list[str]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            items = [part.strip() for part in line.split(",")]
            transactions.append(items)

    return transactions


def clean_item(item: str) -> str:
    """Normalize a single product name."""
    return " ".join(item.strip().split())


def clean_transactions(transactions: list[list[str]]) -> list[list[str]]:
    """
    Clean transaction data: strip names, drop empties, remove duplicates per basket.
    """
    cleaned: list[list[str]] = []

    for txn in transactions:
        items = [clean_item(item) for item in txn if clean_item(item)]
        # Preserve order while removing duplicate items in the same basket
        items = list(dict.fromkeys(items))
        if items:
            cleaned.append(items)

    return cleaned


def build_one_hot_matrix(
    transactions: list[list[str]],
) -> tuple[pd.DataFrame, TransactionEncoder]:
    """Convert transaction list to a one-hot encoded DataFrame."""
    encoder = TransactionEncoder()
    matrix = encoder.fit(transactions).transform(transactions)
    df = pd.DataFrame(matrix, columns=encoder.columns_)
    return df, encoder


def mine_frequent_itemsets(
    basket_matrix: pd.DataFrame,
    algorithm: str = "apriori",
    min_support: float = DEFAULT_MIN_SUPPORT,
) -> pd.DataFrame:
    """Run Apriori or FP-Growth to find frequent itemsets."""
    algorithm = algorithm.lower()
    if algorithm == "apriori":
        return apriori(basket_matrix, min_support=min_support, use_colnames=True)
    if algorithm in ("fpgrowth", "fp-growth", "fp_growth"):
        return fpgrowth(basket_matrix, min_support=min_support, use_colnames=True)
    raise ValueError("algorithm must be 'apriori' or 'fpgrowth'")


def generate_association_rules(
    frequent_itemsets: pd.DataFrame,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> pd.DataFrame:
    """Build association rules from frequent itemsets (empty-safe)."""
    if frequent_itemsets.empty:
        return _empty_rules_dataframe()

    try:
        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence,
        )
    except (ValueError, KeyError, IndexError):
        return _empty_rules_dataframe()

    if rules.empty:
        return _empty_rules_dataframe()
    return rules.sort_values("lift", ascending=False).reset_index(drop=True)


def _empty_rules_dataframe() -> pd.DataFrame:
    """Return an empty rules table with expected mlxtend columns."""
    columns = [
        "antecedents",
        "consequents",
        "antecedent support",
        "consequent support",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
    ]
    return pd.DataFrame(columns=columns)


def get_top_rules_by_lift(
    rules: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return top-N rules ranked by lift."""
    if rules.empty:
        return rules.copy()
    return rules.sort_values("lift", ascending=False).head(top_n).reset_index(drop=True)


def _itemsets_for_display(frequent_itemsets: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Format frequent itemsets for CSV export and charts."""
    if frequent_itemsets.empty:
        return pd.DataFrame(columns=["itemset", "length", "support"])

    display = frequent_itemsets.copy()
    display["itemset"] = display["itemsets"].apply(
        lambda x: ", ".join(sorted(x)) if hasattr(x, "__iter__") else str(x)
    )
    display["length"] = display["itemsets"].apply(len)
    display = display.rename(columns={"support": "support"})
    display = display.sort_values("support", ascending=False).head(top_n)
    return display[["itemset", "length", "support"]].reset_index(drop=True)


def _rules_for_display(rules: pd.DataFrame) -> pd.DataFrame:
    """Flatten frozenset columns for readable CSV output."""
    if rules.empty:
        return rules.copy()

    display = rules.copy()
    display["antecedents"] = display["antecedents"].apply(
        lambda x: ", ".join(sorted(x))
    )
    display["consequents"] = display["consequents"].apply(
        lambda x: ", ".join(sorted(x))
    )
    return display


def run_algorithm(
    basket_matrix: pd.DataFrame,
    algorithm: str,
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict:
    """Run one MBA algorithm and collect metrics."""
    start = time.perf_counter()
    try:
        frequent_itemsets = mine_frequent_itemsets(
            basket_matrix,
            algorithm=algorithm,
            min_support=min_support,
        )
    except (ValueError, MemoryError) as exc:
        raise RuntimeError(
            "Frequent itemset mining failed. Try lowering minimum support."
        ) from exc

    itemset_time = time.perf_counter() - start

    rule_start = time.perf_counter()
    rules = generate_association_rules(frequent_itemsets, min_confidence=min_confidence)
    rule_time = time.perf_counter() - rule_start
    total_runtime = time.perf_counter() - start

    top_rules = get_top_rules_by_lift(rules, top_n=10)

    return {
        "algorithm": algorithm,
        "frequent_itemsets": frequent_itemsets,
        "rules": rules,
        "top_rules": top_rules,
        "runtime_seconds": total_runtime,
        "itemset_runtime_seconds": itemset_time,
        "rule_runtime_seconds": rule_time,
        "total_frequent_itemsets": len(frequent_itemsets),
        "total_rules": len(rules),
        "min_support": min_support,
        "min_confidence": min_confidence,
    }


def compare_apriori_fpgrowth(
    basket_matrix: pd.DataFrame,
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict:
    """Run both algorithms on the same matrix and return comparison summary."""
    apriori_result = run_algorithm(
        basket_matrix, "apriori", min_support, min_confidence
    )
    fpgrowth_result = run_algorithm(
        basket_matrix, "fpgrowth", min_support, min_confidence
    )

    comparison = pd.DataFrame(
        [
            {
                "algorithm": "Apriori",
                "runtime_seconds": apriori_result["runtime_seconds"],
                "total_frequent_itemsets": apriori_result["total_frequent_itemsets"],
                "total_rules": apriori_result["total_rules"],
            },
            {
                "algorithm": "FP-Growth",
                "runtime_seconds": fpgrowth_result["runtime_seconds"],
                "total_frequent_itemsets": fpgrowth_result["total_frequent_itemsets"],
                "total_rules": fpgrowth_result["total_rules"],
            },
        ]
    )

    return {
        "apriori": apriori_result,
        "fpgrowth": fpgrowth_result,
        "comparison": comparison,
    }


def save_algorithm_outputs(result: dict, output_dir: Path | str) -> dict[str, Path]:
    """Save itemsets, rules, top rules, and summary JSON for one algorithm."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    slug = result["algorithm"].lower().replace("-", "_")
    paths: dict[str, Path] = {}

    itemsets_display = _itemsets_for_display(
        result["frequent_itemsets"], top_n=len(result["frequent_itemsets"])
    )
    paths["frequent_itemsets"] = output_dir / f"mba_{slug}_frequent_itemsets.csv"
    itemsets_display.to_csv(paths["frequent_itemsets"], index=False)

    rules_display = _rules_for_display(result["rules"])
    paths["rules"] = output_dir / f"mba_{slug}_rules.csv"
    rules_display.to_csv(paths["rules"], index=False)

    paths["top_rules"] = output_dir / f"mba_{slug}_top10_rules_by_lift.csv"
    _rules_for_display(result["top_rules"]).to_csv(paths["top_rules"], index=False)

    summary = {
        "algorithm": result["algorithm"],
        "runtime_seconds": result["runtime_seconds"],
        "itemset_runtime_seconds": result["itemset_runtime_seconds"],
        "rule_runtime_seconds": result["rule_runtime_seconds"],
        "total_frequent_itemsets": result["total_frequent_itemsets"],
        "total_rules": result["total_rules"],
        "min_support": result["min_support"],
        "min_confidence": result["min_confidence"],
    }
    paths["summary"] = output_dir / f"mba_{slug}_summary.json"
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return paths


# -----------------------------------------------------------------------------
# Visualizations
# -----------------------------------------------------------------------------


def _ensure_plot_dir() -> Path:
    MBA_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    return MBA_PLOTS_DIR


def plot_top_frequent_itemsets(
    result: dict,
    top_n: int = 10,
    output_path: Path | str | None = None,
) -> Path | None:
    """Bar chart of top frequent itemsets by support."""
    _ensure_plot_dir()
    slug = result["algorithm"].lower().replace("-", "_")
    path = Path(output_path) if output_path else MBA_PLOTS_DIR / (
        f"mba_{slug}_top_itemsets.png"
    )

    top_itemsets = _itemsets_for_display(result["frequent_itemsets"], top_n=top_n)
    if top_itemsets.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(
            0.5,
            0.5,
            "No frequent itemsets found.\nTry lowering min_support.",
            ha="center",
            va="center",
        )
        ax.axis("off")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=top_itemsets,
        y="itemset",
        x="support",
        hue="itemset",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title(f"Top {top_n} Frequent Itemsets — {result['algorithm'].title()}")
    ax.set_xlabel("Support")
    ax.set_ylabel("Itemset")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_support_confidence_scatter(
    result: dict,
    output_path: Path | str | None = None,
) -> Path | None:
    """Scatter plot of support vs confidence colored by lift."""
    _ensure_plot_dir()
    slug = result["algorithm"].lower().replace("-", "_")
    path = Path(output_path) if output_path else MBA_PLOTS_DIR / (
        f"mba_{slug}_support_confidence.png"
    )

    rules = result["rules"]
    fig, ax = plt.subplots(figsize=(8, 6))

    if rules.empty:
        ax.text(
            0.5,
            0.5,
            "No association rules found.\nTry lowering min_support or min_confidence.",
            ha="center",
            va="center",
        )
        ax.set_xlabel("Support")
        ax.set_ylabel("Confidence")
        ax.axis("off")
    else:
        scatter = ax.scatter(
            rules["support"],
            rules["confidence"],
            c=rules["lift"],
            cmap="plasma",
            alpha=0.7,
            edgecolors="k",
            linewidths=0.3,
        )
        plt.colorbar(scatter, ax=ax, label="Lift")
        ax.set_xlabel("Support")
        ax.set_ylabel("Confidence")
        ax.set_title(f"Support vs Confidence — {result['algorithm'].title()}")

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_runtime_comparison(
    comparison_df: pd.DataFrame,
    output_path: Path | str | None = None,
) -> Path:
    """Bar chart comparing Apriori and FP-Growth runtime."""
    _ensure_plot_dir()
    path = Path(output_path) if output_path else MBA_PLOTS_DIR / "mba_runtime_comparison.png"

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(
        data=comparison_df,
        x="algorithm",
        y="runtime_seconds",
        hue="algorithm",
        palette=["#3498db", "#e74c3c"],
        legend=False,
        ax=ax,
    )
    ax.set_title("MBA Runtime Comparison")
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Runtime (seconds)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_algorithm_comparison(
    comparison_df: pd.DataFrame,
    output_path: Path | str | None = None,
) -> Path:
    """Grouped chart: runtime, itemsets, and rules for both algorithms."""
    _ensure_plot_dir()
    path = Path(output_path) if output_path else MBA_PLOTS_DIR / (
        "mba_apriori_vs_fpgrowth_comparison.png"
    )

    plot_df = comparison_df.melt(
        id_vars="algorithm",
        value_vars=["runtime_seconds", "total_frequent_itemsets", "total_rules"],
        var_name="metric",
        value_name="value",
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=plot_df, x="metric", y="value", hue="algorithm", ax=ax)
    ax.set_title("Apriori vs FP-Growth — Runtime and Output Counts")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Value")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_mba_visualizations(
    apriori_result: dict,
    fpgrowth_result: dict,
    comparison_df: pd.DataFrame,
) -> dict[str, Path | None]:
    """Create all MBA charts and return their paths."""
    paths = {
        "apriori_itemsets": plot_top_frequent_itemsets(apriori_result),
        "fpgrowth_itemsets": plot_top_frequent_itemsets(fpgrowth_result),
        "apriori_scatter": plot_support_confidence_scatter(apriori_result),
        "fpgrowth_scatter": plot_support_confidence_scatter(fpgrowth_result),
        "runtime": plot_runtime_comparison(comparison_df),
        "comparison": plot_algorithm_comparison(comparison_df),
    }
    return paths


def run_market_basket_analysis(
    data_path: Path | str | None = None,
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict:
    """
    Full MBA workflow: load, clean, mine with both algorithms, save outputs and plots.
    """
    MBA_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_plot_dir()

    raw_txn = load_transactions(data_path)
    transactions = clean_transactions(raw_txn)
    basket_matrix, _encoder = build_one_hot_matrix(transactions)

    results = compare_apriori_fpgrowth(
        basket_matrix,
        min_support=min_support,
        min_confidence=min_confidence,
    )

    apriori_paths = save_algorithm_outputs(results["apriori"], MBA_RESULTS_DIR)
    fpgrowth_paths = save_algorithm_outputs(results["fpgrowth"], MBA_RESULTS_DIR)
    results["comparison"].to_csv(
        MBA_RESULTS_DIR / "mba_algorithm_comparison.csv",
        index=False,
    )

    plot_paths = generate_mba_visualizations(
        results["apriori"],
        results["fpgrowth"],
        results["comparison"],
    )

    print("Market Basket Analysis complete.")
    print(f"Transactions: {len(transactions)} | Items: {basket_matrix.shape[1]}")
    print(f"min_support={min_support} | min_confidence={min_confidence}")
    print("\nComparison:")
    print(results["comparison"].to_string(index=False))
    print(f"\nResults: {MBA_RESULTS_DIR}")
    print(f"Plots:   {MBA_PLOTS_DIR}")

    return {
        "transactions": transactions,
        "basket_matrix": basket_matrix,
        "apriori": results["apriori"],
        "fpgrowth": results["fpgrowth"],
        "comparison": results["comparison"],
        "saved_paths": {"apriori": apriori_paths, "fpgrowth": fpgrowth_paths},
        "plot_paths": plot_paths,
    }


if __name__ == "__main__":
    run_market_basket_analysis(
        min_support=DEFAULT_MIN_SUPPORT,
        min_confidence=DEFAULT_MIN_CONFIDENCE,
    )
