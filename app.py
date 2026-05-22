"""
Streamlit dashboard — Customer Churn Prediction + Market Basket Analysis.

Run: streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.metrics import auc, roc_curve

from src.mba import (
    compare_apriori_fpgrowth,
    build_one_hot_matrix,
    clean_transactions,
    load_transactions,
    resolve_groceries_path,
    run_algorithm,
    _itemsets_for_display,
    _rules_for_display,
)
from src.optimized_models import load_split_data
from src.predict import (
    SAVED_MODELS_DIR,
    get_example_input,
    get_field_options,
    load_best_model_info,
    load_pretrained_model,
    predict_churn,
)
from src.preprocessing import PROJECT_ROOT
from src.raw_experiments import RuleBasedChurnClassifier

# Paths (optimized only — no raw experiment artifacts)
OPTIMIZED_RESULTS = PROJECT_ROOT / "outputs" / "optimized_results"
OPTIMIZED_PLOTS = PROJECT_ROOT / "outputs" / "plots"
MBA_REPORTS = PROJECT_ROOT / "outputs" / "reports"

COMPARISON_CSV = OPTIMIZED_RESULTS / "optimized_model_comparison.csv"
BEST_MODEL_JSON = OPTIMIZED_RESULTS / "optimized_best_model.json"

MODEL_OPTIONS = {
    # Bug 2 fix: explicitly route to SVM Polynomial (confirmed best by evaluation
    # metrics) instead of relying on the best_churn_model.joblib alias, which
    # previously resolved to Logistic Regression when the alias file was stale.
    "Best Model (Recommended)": "optimized_svm_polynomial.joblib",
    "Decision Tree": "optimized_decision_tree.joblib",
    "Logistic Regression": "optimized_logistic_regression.joblib",
    "Rule-Based Classifier": "optimized_rule_based_classifier.joblib",
    "SVM Linear": "optimized_svm_linear.joblib",
    "SVM RBF": "optimized_svm_rbf.joblib",
    "SVM Polynomial": "optimized_svm_polynomial.joblib",
}

METRIC_COLS = ["accuracy", "precision", "recall", "f1_score"]


def safe_index(options: list, value, default: int = 0) -> int:
    try:
        return options.index(value)
    except (ValueError, TypeError):
        return default


def get_best_model_name(df: pd.DataFrame) -> str:
    if "is_best" in df.columns:
        mask = df["is_best"].isin([True, "True", "true", 1])
        if mask.any():
            return str(df.loc[mask, "model"].iloc[0])
    return str(df.loc[df["f1_score"].idxmax(), "model"])


# -----------------------------------------------------------------------------
# Page config & styling
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="Churn & MBA Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    [data-testid="stAppViewContainer"] > .main {
        background-color: #F4F5F7;
    }
    .block-container {
        padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;
        background-color: #F4F5F7;
    }
    .main-title { font-size: 2rem; font-weight: 700; color: #1E1B2E; margin-bottom: 0.35rem; }
    .sub-title { font-size: 1.05rem; color: #5C5678; margin-bottom: 1.75rem; line-height: 1.5; }
    .page-hero {
        background: linear-gradient(120deg, #2D264B 0%, #4A3F7A 55%, #6B5CA5 100%);
        color: #F8F7FC; padding: 1.35rem 1.6rem; border-radius: 14px;
        margin-bottom: 1.75rem; box-shadow: 0 6px 20px rgba(45, 38, 75, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .page-hero h2 { color: #F8F7FC !important; font-size: 1.55rem; margin: 0; font-weight: 700; }
    .page-hero p { color: #D4CFF0; margin: 0.45rem 0 0; font-size: 0.95rem; }
    .pred-churn { color: #dc2626; font-weight: 700; font-size: 2rem; }
    .pred-stay { color: #059669; font-weight: 700; font-size: 2rem; }
    .result-card, .kpi-card {
        background: #FFFFFF; border: 1px solid #E4E6EB; border-radius: 14px;
        padding: 1.25rem 1.5rem; box-shadow: 0 2px 10px rgba(30, 27, 46, 0.06);
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2D264B 0%, #3A325C 100%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }
    section[data-testid="stSidebar"] > div {
        background: transparent !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] .stMarkdown {
        color: #EDE9FE !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: rgba(255, 255, 255, 0.04);
        border-radius: 10px;
        padding: 0.35rem 0.5rem;
        margin-bottom: 0.25rem;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"] {
        background: rgba(124, 107, 196, 0.35);
        border: 1px solid rgba(255, 255, 255, 0.15);
    }
    div[data-testid="stSelectbox"] > label,
    div[data-testid="stNumberInput"] > label,
    div[data-testid="stSlider"] > label {
        font-weight: 500; color: #3D3858; margin-bottom: 0.4rem; font-size: 0.92rem;
    }
    div[data-testid="stSelectbox"] > div > div,
    div[data-testid="stNumberInput"] > div > div {
        min-height: 2.8rem; border-radius: 10px;
    }
    div[data-testid="column"] { padding: 0 0.75rem; }
    div[data-testid="stExpander"] {
        border: 1px solid #E4E6EB; border-radius: 12px; background: #FFFFFF;
        margin-bottom: 1.1rem; box-shadow: 0 2px 8px rgba(30, 27, 46, 0.05);
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF; padding: 0.85rem 1.1rem; border-radius: 12px;
        border: 1px solid #E4E6EB; box-shadow: 0 2px 8px rgba(30, 27, 46, 0.05);
    }
    div[data-testid="stMetric"] label { color: #5C5678 !important; font-weight: 600; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #2D264B !important; font-weight: 700;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #5B4B8A, #7C6BC4);
        border: none; font-weight: 600; border-radius: 10px;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #4A3F7A, #6B5CA5);
        border: none;
    }
  </style>
    """,
    unsafe_allow_html=True,
)


def page_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-hero"><h2>{title}</h2><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Cached loaders
# -----------------------------------------------------------------------------


def _comparison_cache_key() -> str:
    """Bust Streamlit cache when retraining updates the comparison CSV."""
    if COMPARISON_CSV.exists():
        return str(COMPARISON_CSV.stat().st_mtime_ns)
    return "missing"


@st.cache_data
def load_optimized_comparison(_cache_key: str = "") -> pd.DataFrame:
    if not COMPARISON_CSV.exists():
        return pd.DataFrame()
    return pd.read_csv(COMPARISON_CSV)


@st.cache_resource
def load_model_cached(filename: str):
    return load_pretrained_model(SAVED_MODELS_DIR / filename)


@st.cache_data
def load_model_metrics(model_display_name: str) -> pd.Series | None:
    df = load_optimized_comparison(_comparison_cache_key())
    if df.empty:
        return None
    row = df[df["model"] == model_display_name]
    if row.empty:
        slug = model_display_name.lower().replace(" ", "_")
        path = OPTIMIZED_RESULTS / f"optimized_{slug}_metrics.csv"
        if path.exists():
            return pd.read_csv(path).iloc[0]
        return None
    return row.iloc[0]


_FILE_TO_DISPLAY: dict[str, str] = {
    "optimized_logistic_regression.joblib": "Logistic Regression",
    "optimized_decision_tree.joblib": "Decision Tree",
    "optimized_rule_based_classifier.joblib": "Rule-Based Classifier",
    "optimized_svm_linear.joblib": "SVM Linear",
    "optimized_svm_rbf.joblib": "SVM RBF",
    "optimized_svm_polynomial.joblib": "SVM Polynomial",
}


def model_display_name_from_file(filename: str) -> str:
    if filename == "best_churn_model.joblib":
        info = load_best_model_info()
        return info.get("model", "Best Model") if info else "Best Model"
    # Use exact display names so they match the comparison CSV column values.
    if filename in _FILE_TO_DISPLAY:
        return _FILE_TO_DISPLAY[filename]
    # Fallback for any future model files.
    return filename.replace("optimized_", "").replace(".joblib", "").replace("_", " ").title()


def slug_from_model_name(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def show_plotly_html(path: Path, height: int = 480) -> None:
    if path.exists():
        components.html(path.read_text(encoding="utf-8"), height=height, scrolling=True)
    else:
        st.info(f"Chart not found: {path.name}")


def highlight_best_row(df: pd.DataFrame) -> pd.DataFrame:
    """Style comparison table — best model row in green."""
    if "is_best" not in df.columns:
        return df.style.format({c: "{:.3f}" for c in METRIC_COLS if c in df.columns})

    def row_style(row):
        if row.get("is_best") is True or row.get("is_best") == True:
            return ["background-color: #d5f5e3"] * len(row)
        return [""] * len(row)

    fmt = {c: "{:.3f}" for c in METRIC_COLS if c in df.columns}
    if "best_cv_f1" in df.columns:
        fmt["best_cv_f1"] = "{:.3f}"
    return df.style.apply(row_style, axis=1).format(fmt)


def metric_bar_chart(df: pd.DataFrame, metric: str, best_model: str) -> go.Figure:
    colors = ["#6B5CA5" if m == best_model else "#9B8FD9" for m in df["model"]]
    fig = go.Figure(
        go.Bar(
            x=df["model"],
            y=df[metric],
            marker_color=colors,
            text=[f"{v:.3f}" for v in df[metric]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"{metric.replace('_', ' ').title()} — Optimized Models",
        yaxis_range=[0, 1.05],
        height=420,
        margin=dict(t=50, b=80),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#F4F5F7",
    )
    return fig


def render_kpi_row(metrics: list[tuple[str, str]]) -> None:
    """Render a row of premium-style KPI cards."""
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div style="font-size:0.8rem;font-weight:600;color:#5C5678;
                    text-transform:uppercase;letter-spacing:0.04em;">{label}</div>
                    <div style="font-size:1.65rem;font-weight:700;color:#2D264B;
                    margin-top:0.35rem;">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def rules_table_for_display(rules: pd.DataFrame) -> pd.DataFrame:
    """Format rules with rubric-friendly column names."""
    if rules.empty:
        return pd.DataFrame(
            columns=["Antecedent", "Consequent", "Support", "Confidence", "Lift"]
        )
    display = _rules_for_display(rules)
    rename_map = {
        "antecedents": "Antecedent",
        "consequents": "Consequent",
        "support": "Support",
        "confidence": "Confidence",
        "lift": "Lift",
    }
    cols = [c for c in rename_map if c in display.columns]
    out = display[cols].rename(columns=rename_map)
    for col in ["Support", "Confidence"]:
        if col in out.columns:
            out[col] = out[col].map(lambda x: f"{float(x):.4f}")
    if "Lift" in out.columns:
        out["Lift"] = out["Lift"].map(lambda x: f"{float(x):.3f}")
    return out


def build_top_itemsets_chart(
    frequent_itemsets: pd.DataFrame,
    title: str,
    top_n: int = 15,
) -> go.Figure | None:
    """Horizontal bar chart of top frequent itemsets by support."""
    top_items = _itemsets_for_display(frequent_itemsets, top_n=top_n)
    if top_items.empty:
        return None

    plot_df = top_items.sort_values("support", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=plot_df["support"],
            y=plot_df["itemset"],
            orientation="h",
            marker=dict(
                color=plot_df["support"],
                colorscale=[[0, "#D4CFF0"], [0.5, "#7C6BC4"], [1, "#4A3F7A"]],
                line=dict(color="rgba(45, 38, 75, 0.25)", width=1),
            ),
            text=[f"{v:.3f}" for v in plot_df["support"]],
            textposition="outside",
            hovertemplate="Itemset: %{y}<br>Support: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Support",
        yaxis_title="Itemset",
        height=max(380, 28 * len(plot_df)),
        margin=dict(l=20, r=40, t=50, b=40),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#F4F5F7",
        xaxis=dict(gridcolor="#E4E6EB", tickformat=".3f"),
        yaxis=dict(gridcolor="#E4E6EB"),
    )
    return fig


def _unwrap_classifier(model):
    from src.optimized_models import TunedChurnClassifier

    if isinstance(model, TunedChurnClassifier):
        return _unwrap_classifier(model.pipeline)
    if hasattr(model, "named_steps"):
        return model.named_steps.get("classifier", model)
    return model


def _rule_based_risk_scores(X: pd.DataFrame) -> np.ndarray:
    """Continuous risk score for rule-based classifier ROC."""
    score = np.zeros(len(X), dtype=float)
    score += (X["Contract"] == "Month-to-month").astype(float) * 2
    score += (X["tenure"] < 12).astype(float) * 2
    score += (X["PaymentMethod"] == "Electronic check").astype(float)
    score += (X["InternetService"] == "Fiber optic").astype(float)
    score += (X["Contract"] == "Two year").astype(float) * -3
    score += (X["Partner"] == "No").astype(float)
    max_score = 7.0
    return np.clip(score / max_score, 0.0, 1.0)


def _churn_positive_scores(model, X: pd.DataFrame) -> np.ndarray:
    """Return P(churn) or risk scores for ROC computation."""
    from src.preprocessing import engineer_features
    from src.optimized_models import TunedChurnClassifier

    X = engineer_features(X)
    classifier = _unwrap_classifier(model)
    if isinstance(classifier, RuleBasedChurnClassifier):
        return _rule_based_risk_scores(X)

    estimator = model
    if isinstance(model, TunedChurnClassifier):
        estimator = model.pipeline

    if not hasattr(estimator, "predict_proba"):
        raise AttributeError("Model does not support probability estimates for ROC.")

    proba = estimator.predict_proba(X)
    classes = list(estimator.classes_)
    churn_idx = classes.index(1) if 1 in classes else 1
    return proba[:, churn_idx]


@st.cache_data(show_spinner=False)
def load_evaluation_split():
    """Cached hold-out split for ROC and evaluation charts."""
    data = load_split_data()
    return data["X_test"], data["y_test"]


def build_roc_curve_figure(model, model_name: str) -> go.Figure | None:
    """Interactive ROC curve with diagonal baseline and AUC in legend."""
    try:
        X_test, y_test = load_evaluation_split()
        y_score = _churn_positive_scores(model, X_test)
        fpr, tpr, _ = roc_curve(y_test, y_score)
        auc_score = auc(fpr, tpr)
    except FileNotFoundError:
        return None
    except Exception:
        return None

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random classifier",
            line=dict(color="#94A3B8", dash="dash", width=2),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"{model_name} (AUC = {auc_score:.3f})",
            line=dict(color="#6B5CA5", width=3),
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"ROC Curve — {model_name}",
        xaxis_title="False Positive Rate (FPR)",
        yaxis_title="True Positive Rate (TPR)",
        xaxis=dict(range=[0, 1], constrain="domain"),
        yaxis=dict(range=[0, 1], scaleanchor="x", scaleratio=1),
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#F4F5F7",
    )
    return fig


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------

st.sidebar.markdown("## 📊 DSC306 Dashboard")
st.sidebar.markdown(
    '<p style="color:#C4B5FD;font-size:0.9rem;margin-bottom:1rem;">'
    "Analytics workspace</p>",
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    "Section",
    [
        "Classifier (Bank Subscription)",
        "Market Basket Analysis (Groceries)",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Project")
st.sidebar.caption("DSC306 — Data Mining")
st.sidebar.caption("Telco Churn + Groceries MBA")


# -----------------------------------------------------------------------------
# Home
# -----------------------------------------------------------------------------


def page_home():
    page_hero(
        "Customer Churn & Market Basket Dashboard",
        "Predict telco customer churn and discover product association rules.",
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Classification")
        st.write(
            "Use tuned models trained on the Telco Customer Churn dataset. "
            "Enter customer details and get a churn prediction with confidence."
        )
        if BEST_MODEL_JSON.exists():
            info = json.loads(BEST_MODEL_JSON.read_text(encoding="utf-8"))
            st.success(f"Best model: **{info.get('model', 'N/A')}**")
            metrics = info.get("metrics", {})
            st.write(
                f"Test F1: **{metrics.get('f1_score', 0):.3f}** | "
                f"Accuracy: **{metrics.get('accuracy', 0):.3f}**"
            )
        else:
            st.warning("Run `python -m src.optimized_models` to train and save models.")

    with col2:
        st.subheader("Market Basket Analysis")
        st.write(
            "Analyze groceries shopping baskets with **Apriori** and **FP-Growth**. "
            "Explore frequent itemsets and association rules ranked by lift."
        )
        try:
            txn = clean_transactions(load_transactions())
            st.info(f"Dataset loaded: **{len(txn):,}** transactions ready.")
        except FileNotFoundError:
            st.warning("Place `groceries.csv` or `groceries.txt` in the **data/** folder.")

    st.markdown("---")
    st.markdown("#### Quick start")
    st.code("streamlit run app.py", language="bash")


# -----------------------------------------------------------------------------
# Classification Dashboard
# -----------------------------------------------------------------------------


def build_customer_form(defaults: dict) -> dict:
    """Telco inputs in spaced sections (dropdowns, sliders, radios, numbers)."""
    options = get_field_options()
    user_input = {}

    with st.expander("Demographics & account", expanded=True):
        r1, r2 = st.columns(2)
        with r1:
            user_input["gender"] = st.selectbox(
                "Gender",
                options["gender"],
                index=safe_index(options["gender"], defaults.get("gender")),
            )
            user_input["Partner"] = st.selectbox(
                "Partner",
                options["Partner"],
                index=safe_index(options["Partner"], defaults.get("Partner", "No")),
            )
            user_input["tenure"] = st.slider(
                "Tenure (months)",
                0,
                72,
                int(defaults.get("tenure", 12)),
            )
        with r2:
            user_input["SeniorCitizen"] = st.radio(
                "Senior Citizen",
                options=[0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No",
                index=int(defaults.get("SeniorCitizen", 0)),
                horizontal=True,
            )
            user_input["Dependents"] = st.selectbox(
                "Dependents",
                options["Dependents"],
                index=safe_index(options["Dependents"], defaults.get("Dependents", "No")),
            )
            user_input["Contract"] = st.selectbox(
                "Contract",
                options["Contract"],
                index=safe_index(options["Contract"], defaults.get("Contract", "Month-to-month")),
            )

    with st.expander("Phone & internet services", expanded=True):
        s1, s2 = st.columns(2)
        with s1:
            user_input["PhoneService"] = st.selectbox(
                "Phone Service",
                options["PhoneService"],
                index=safe_index(options["PhoneService"], defaults.get("PhoneService", "Yes")),
            )
            user_input["MultipleLines"] = st.selectbox(
                "Multiple Lines",
                options["MultipleLines"],
                index=safe_index(options["MultipleLines"], defaults.get("MultipleLines", "No")),
            )
            user_input["InternetService"] = st.selectbox(
                "Internet Service",
                options["InternetService"],
                index=safe_index(options["InternetService"], defaults.get("InternetService", "DSL")),
            )
            user_input["PaymentMethod"] = st.selectbox(
                "Payment Method",
                options["PaymentMethod"],
                index=safe_index(
                    options["PaymentMethod"],
                    defaults.get("PaymentMethod", "Electronic check"),
                ),
            )
        with s2:
            user_input["OnlineSecurity"] = st.selectbox(
                "Online Security",
                options["OnlineSecurity"],
                index=safe_index(options["OnlineSecurity"], defaults.get("OnlineSecurity", "No")),
            )
            user_input["OnlineBackup"] = st.selectbox(
                "Online Backup",
                options["OnlineBackup"],
                index=safe_index(options["OnlineBackup"], defaults.get("OnlineBackup", "No")),
            )
            user_input["DeviceProtection"] = st.selectbox(
                "Device Protection",
                options["DeviceProtection"],
                index=safe_index(options["DeviceProtection"], defaults.get("DeviceProtection", "No")),
            )
            user_input["TechSupport"] = st.selectbox(
                "Tech Support",
                options["TechSupport"],
                index=safe_index(options["TechSupport"], defaults.get("TechSupport", "No")),
            )

    with st.expander("Streaming, billing & extras", expanded=True):
        e1, e2 = st.columns(2)
        with e1:
            user_input["StreamingTV"] = st.selectbox(
                "Streaming TV",
                options["StreamingTV"],
                index=safe_index(options["StreamingTV"], defaults.get("StreamingTV", "No")),
            )
            user_input["StreamingMovies"] = st.selectbox(
                "Streaming Movies",
                options["StreamingMovies"],
                index=safe_index(options["StreamingMovies"], defaults.get("StreamingMovies", "No")),
            )
            user_input["PaperlessBilling"] = st.radio(
                "Paperless Billing",
                options=["Yes", "No"],
                index=0 if defaults.get("PaperlessBilling", "Yes") == "Yes" else 1,
                horizontal=True,
            )
        with e2:
            user_input["MonthlyCharges"] = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=200.0,
                value=float(defaults.get("MonthlyCharges", 70.0)),
                step=0.5,
            )
            user_input["TotalCharges"] = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=10000.0,
                value=float(defaults.get("TotalCharges", 100.0)),
                step=1.0,
            )

    return user_input


def page_classification():
    page_hero(
        "Classifier (Bank Subscription)",
        "Predict customer churn using optimized telco models and evaluate performance.",
    )

    comparison = load_optimized_comparison(_comparison_cache_key())
    if comparison.empty:
        st.error("Optimized results not found. Run `python -m src.optimized_models` first.")
        return

    best_name = get_best_model_name(comparison)
    if comparison["accuracy"].max() < 0.78:
        st.info(
            "Metrics look stale. Retrain with `python -m src.optimized_models` "
            "to apply SMOTE balancing and the upgraded feature pipeline."
        )
    tab_predict, tab_metrics, tab_compare = st.tabs(
        ["Predict", "Model evaluation", "Model comparison"]
    )

    with tab_predict:
        _render_classification_predict(comparison, best_name)

    with tab_metrics:
        _render_classification_evaluation(comparison, best_name)

    with tab_compare:
        page_model_comparison(embedded=True)


def _render_classification_predict(comparison: pd.DataFrame, best_name: str) -> None:
    col_left, col_right = st.columns([1.1, 1])

    with col_left:
        defaults = get_example_input()
        model_label = st.selectbox("Select model", list(MODEL_OPTIONS.keys()), index=0)
        model_file = MODEL_OPTIONS[model_label]
        selected_display = model_display_name_from_file(model_file)

        user_input = build_customer_form(defaults)
        predict_btn = st.button("Predict Churn", type="primary", use_container_width=True)

        if predict_btn:
            try:
                model = load_model_cached(model_file)
                result = predict_churn(user_input, model_path=SAVED_MODELS_DIR / model_file, model=model)
                result["model_name"] = selected_display if model_file != "best_churn_model.joblib" else model_display_name_from_file(model_file)
                st.session_state["last_prediction"] = result
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    with col_right:
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.subheader("Prediction result")
        if "last_prediction" in st.session_state:
            res = st.session_state["last_prediction"]
            is_churn = res["prediction"] == "Yes"
            css_class = "pred-churn" if is_churn else "pred-stay"
            st.markdown(f'<p class="{css_class}">{res["prediction"]}</p>', unsafe_allow_html=True)
            st.metric("Confidence", f"{res['confidence']:.1%}")
            st.write(f"**Selected model:** {res.get('model_name', 'N/A')}")
            st.progress(res["confidence"])
            st.write(f"P(Churn): **{res['probability_churn']:.1%}** | P(No Churn): **{res['probability_no_churn']:.1%}**")
        else:
            st.info("Fill in the form and click **Predict Churn**.")
        st.markdown("</div>", unsafe_allow_html=True)


def _render_classification_evaluation(comparison: pd.DataFrame, best_name: str) -> None:
    model_label = st.selectbox(
        "Model for evaluation",
        list(MODEL_OPTIONS.keys()),
        index=0,
        key="eval_model_select",
    )
    model_file = MODEL_OPTIONS[model_label]
    selected_display = model_display_name_from_file(model_file)
    # Bug 2 fix: selected_display now always resolves to the correct model name
    # (including 'SVM Polynomial' for 'Best Model (Recommended)') via _FILE_TO_DISPLAY,
    # so we no longer need the fragile best_name override.
    eval_name = selected_display

    metrics_row = load_model_metrics(eval_name)
    if metrics_row is not None:
        render_kpi_row(
            [
                ("Accuracy", f"{metrics_row.get('accuracy', 0):.3f}"),
                ("Precision", f"{metrics_row.get('precision', 0):.3f}"),
                ("Recall", f"{metrics_row.get('recall', 0):.3f}"),
                ("F1-score", f"{metrics_row.get('f1_score', 0):.3f}"),
            ]
        )
    else:
        st.warning("Metrics not available for the selected model.")

    st.markdown("---")
    st.subheader("ROC curve")
    try:
        model = load_model_cached(model_file)
        roc_fig = build_roc_curve_figure(model, eval_name)
        if roc_fig is not None:
            st.plotly_chart(roc_fig, use_container_width=True)
        else:
            st.info(
                "ROC curve requires trained models and the Telco dataset. "
                "Run `python -m src.optimized_models` if artifacts are missing."
            )
    except FileNotFoundError:
        st.warning("Saved model not found. Train models with `python -m src.optimized_models`.")
    except Exception as exc:
        st.warning(f"Could not render ROC curve: {exc}")

    st.subheader("Comparison table")
    st.dataframe(highlight_best_row(comparison), use_container_width=True)

    st.subheader("Confusion matrix (selected model)")
    slug = slug_from_model_name(eval_name)
    cm_png = OPTIMIZED_PLOTS / f"optimized_cm_{slug}_matplotlib.png"
    cm_plotly = OPTIMIZED_PLOTS / f"optimized_cm_{slug}_plotly.html"

    cm_tab1, cm_tab2 = st.tabs(["Static chart", "Interactive chart"])
    with cm_tab1:
        if cm_png.exists():
            st.image(str(cm_png), use_container_width=True)
        else:
            st.warning("Confusion matrix image not available for this model.")
    with cm_tab2:
        show_plotly_html(cm_plotly, height=500)


# -----------------------------------------------------------------------------
# Model Comparison
# -----------------------------------------------------------------------------


def page_model_comparison(embedded: bool = False):
    if not embedded:
        page_hero(
            "Model Comparison",
            "Optimized models only — tuned with cross-validation (no raw baselines).",
        )

    df = load_optimized_comparison(_comparison_cache_key())
    if df.empty:
        st.error("No optimized comparison data. Run `python -m src.optimized_models`.")
        return

    best_model = get_best_model_name(df)
    st.success(f"Best-performing model: **{best_model}** (highest test F1-score)")

    st.subheader("Comparison table")
    st.dataframe(highlight_best_row(df), use_container_width=True)

    st.subheader("Metric charts")
    for metric in METRIC_COLS:
        st.plotly_chart(metric_bar_chart(df, metric, best_model), use_container_width=True)

    st.subheader("Saved comparison visuals")
    chart_files = [
        ("Combined metrics", "optimized_model_metrics_comparison.png"),
    ]
    for label, fname in chart_files:
        path = OPTIMIZED_PLOTS / fname
        st.caption(label)
        if path.exists():
            st.image(str(path), use_container_width=True)
        else:
            st.caption("Not generated yet.")


# -----------------------------------------------------------------------------
# Market Basket Dashboard
# -----------------------------------------------------------------------------


def init_mba_session(force_reload: bool = False) -> None:
    if force_reload:
        for key in (
            "mba_transactions",
            "mba_matrix",
            "mba_loaded",
            "mba_data_path",
            "mba_apriori",
            "mba_fpgrowth",
            "mba_comparison",
        ):
            st.session_state.pop(key, None)

    if "mba_loaded" not in st.session_state or force_reload:
        try:
            data_path = resolve_groceries_path()
            st.session_state.mba_transactions = clean_transactions(load_transactions(data_path))
            matrix, _ = build_one_hot_matrix(st.session_state.mba_transactions)
            st.session_state.mba_matrix = matrix
            st.session_state.mba_data_path = str(data_path)
            st.session_state.mba_loaded = True
        except FileNotFoundError:
            st.session_state.mba_loaded = False
            st.session_state.mba_data_path = None

    if "mba_apriori" not in st.session_state:
        st.session_state.mba_apriori = None
    if "mba_fpgrowth" not in st.session_state:
        st.session_state.mba_fpgrowth = None


def render_mba_result(result: dict, label: str):
    st.markdown(f"### {label}")
    render_kpi_row(
        [
            ("Runtime (s)", f"{result['runtime_seconds']:.4f}"),
            ("Frequent itemsets", str(result["total_frequent_itemsets"])),
            ("Rules", str(result["total_rules"])),
            ("Min support", f"{result['min_support']:.3f}"),
        ]
    )

    if result["total_frequent_itemsets"] == 0:
        st.warning(
            "No frequent itemsets found for the selected thresholds. "
            "Try lowering **minimum support**."
        )
        return

    itemset_fig = build_top_itemsets_chart(
        result["frequent_itemsets"],
        title=f"Top Frequent Itemsets by Support — {label}",
        top_n=15,
    )
    if itemset_fig is not None:
        st.plotly_chart(itemset_fig, use_container_width=True)

    if result["total_rules"] == 0:
        st.warning(
            "No rules found for the selected thresholds. "
            "Try lowering **minimum support** or **confidence**."
        )
        return

    st.write("**Top 10 rules (by lift)**")
    st.dataframe(rules_table_for_display(result["top_rules"]), use_container_width=True)

    st.write("**Association rules**")
    st.dataframe(rules_table_for_display(result["rules"]), use_container_width=True)

    rules = result["rules"]
    if not rules.empty:
        fig = px.scatter(
            rules,
            x="support",
            y="confidence",
            color="lift",
            color_continuous_scale="Plasma",
            hover_data=["lift"],
            title=f"Support vs Confidence — {label}",
        )
        fig.update_layout(
            height=420,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#F4F5F7",
        )
        st.plotly_chart(fig, use_container_width=True)


def page_market_basket():
    page_hero(
        "Market Basket Analysis (Groceries)",
        "Mine association rules from groceries baskets with Apriori and FP-Growth.",
    )

    col_reload, _ = st.columns([1, 4])
    with col_reload:
        if st.button("Reload dataset"):
            init_mba_session(force_reload=True)

    init_mba_session()

    if not st.session_state.get("mba_loaded", False):
        st.error(
            "Groceries dataset not found. Add **groceries.csv** or **groceries.txt** "
            "to the **data/** folder (e.g. `data/groceries.txt`)."
        )
        st.caption(f"Project root: `{PROJECT_ROOT}`")
        return

    matrix = st.session_state.mba_matrix
    n_txn = len(st.session_state.mba_transactions)
    data_file = st.session_state.get("mba_data_path", "unknown")
    st.success(f"Loaded **{n_txn:,}** transactions | **{matrix.shape[1]}** unique items")
    st.caption(f"Source file: `{data_file}`")

    c1, c2, c3 = st.columns([1, 1, 1])
    min_support = c1.slider("Min support", 0.005, 0.20, 0.02, 0.005, format="%.3f")
    min_confidence = c2.slider("Min confidence", 0.10, 0.90, 0.30, 0.05, format="%.2f")

    b1, b2, b3 = st.columns(3)
    if b1.button("Run Apriori", type="primary", use_container_width=True):
        with st.spinner("Running Apriori..."):
            try:
                st.session_state.mba_apriori = run_algorithm(
                    matrix, "apriori", min_support, min_confidence
                )
            except Exception:
                st.session_state.mba_apriori = None
                st.warning(
                    "No rules found for the selected thresholds. "
                    "Try lowering minimum support or confidence."
                )
    if b2.button("Run FP-Growth", type="primary", use_container_width=True):
        with st.spinner("Running FP-Growth..."):
            try:
                st.session_state.mba_fpgrowth = run_algorithm(
                    matrix, "fpgrowth", min_support, min_confidence
                )
            except Exception:
                st.session_state.mba_fpgrowth = None
                st.warning(
                    "No rules found for the selected thresholds. "
                    "Try lowering minimum support or confidence."
                )
    if b3.button("Run Both & Compare", use_container_width=True):
        with st.spinner("Running both algorithms..."):
            try:
                comp = compare_apriori_fpgrowth(matrix, min_support, min_confidence)
                st.session_state.mba_apriori = comp["apriori"]
                st.session_state.mba_fpgrowth = comp["fpgrowth"]
                st.session_state.mba_comparison = comp["comparison"]
            except Exception:
                st.session_state.mba_apriori = None
                st.session_state.mba_fpgrowth = None
                st.warning(
                    "No rules found for the selected thresholds. "
                    "Try lowering minimum support or confidence."
                )

    if st.session_state.mba_apriori:
        render_mba_result(st.session_state.mba_apriori, "Apriori")
    if st.session_state.mba_fpgrowth:
        render_mba_result(st.session_state.mba_fpgrowth, "FP-Growth")

    if st.session_state.mba_apriori and st.session_state.mba_fpgrowth:
        st.markdown("---")
        st.subheader("Apriori vs FP-Growth")
        comp_df = pd.DataFrame(
            [
                {
                    "algorithm": "Apriori",
                    "runtime_seconds": st.session_state.mba_apriori["runtime_seconds"],
                    "total_frequent_itemsets": st.session_state.mba_apriori["total_frequent_itemsets"],
                    "total_rules": st.session_state.mba_apriori["total_rules"],
                },
                {
                    "algorithm": "FP-Growth",
                    "runtime_seconds": st.session_state.mba_fpgrowth["runtime_seconds"],
                    "total_frequent_itemsets": st.session_state.mba_fpgrowth["total_frequent_itemsets"],
                    "total_rules": st.session_state.mba_fpgrowth["total_rules"],
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True)

        fig_rt = px.bar(comp_df, x="algorithm", y="runtime_seconds", color="algorithm", title="Runtime comparison")
        fig_rt.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_rt, use_container_width=True)

        melted = comp_df.melt(
            id_vars="algorithm",
            value_vars=["runtime_seconds", "total_frequent_itemsets", "total_rules"],
            var_name="metric",
            value_name="value",
        )
        fig_cmp = px.bar(melted, x="metric", y="value", color="algorithm", barmode="group", title="Output comparison")
        fig_cmp.update_layout(height=420)
        st.plotly_chart(fig_cmp, use_container_width=True)

    # Pre-generated report files (optional reference)
    with st.expander("Saved MBA reports (from last batch run)"):
        if MBA_REPORTS.exists():
            for f in sorted(MBA_REPORTS.glob("mba_*.csv"))[:6]:
                st.caption(f.name)
                st.dataframe(pd.read_csv(f).head(10), use_container_width=True)
        else:
            st.caption("No saved reports yet. Run algorithms above or `python -m src.mba`.")


# -----------------------------------------------------------------------------
# Router
# -----------------------------------------------------------------------------

if page == "Classifier (Bank Subscription)":
    page_classification()
elif page == "Market Basket Analysis (Groceries)":
    page_market_basket()
