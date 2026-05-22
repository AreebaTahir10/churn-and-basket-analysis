# 🧠 DM Terminal — Data Mining Pipeline

> **DSC306 — Data Mining | Pair Project**
> An end-to-end data mining system covering classification and association rule mining, deployed as an interactive Streamlit dashboard.

---

## 👥 Team

| Name | GitHub |
|------|--------|
| Areeba Tahir | [@AreebaTahir10](https://github.com/AreebaTahir10) |
| Partner Name | @partner-username |

---

## 📌 Project Overview

DM Terminal tackles two distinct data mining problems in one unified pipeline:

1. **Telecom Customer Churn Prediction** — classify whether a customer will churn using 6 supervised learning models with full preprocessing, SMOTE balancing, and threshold tuning
2. **Market Basket Analysis** — discover frequent itemsets and association rules from grocery transactions using Apriori and FP-Growth algorithms

---

## 🗂️ Project Structure

```
dm terminal/
│
├── app.py                      # Streamlit dashboard entry point
├── requirements.txt
│
├── data/
│   ├── Telco-Customer-Churn.csv   # IBM Telco dataset (7,043 customers)
│   └── groceries.txt              # Grocery transactions dataset
│
├── src/
│   ├── preprocessing.py        # Data cleaning, feature engineering, pipelines
│   ├── raw_experiments.py      # Baseline models (no tuning)
│   ├── optimized_models.py     # SMOTE + GridSearchCV + threshold tuning
│   ├── mba.py                  # Apriori & FP-Growth implementation
│   ├── evaluate.py             # Metrics, confusion matrices, reports
│   ├── predict.py              # Inference pipeline
│   ├── visualizations.py       # Matplotlib / Seaborn / Plotly charts
│   └── utils.py                # Shared helpers
│
├── notebooks/
│   ├── telco_customer_churn.ipynb  # EDA & classification experiments
│   └── groceries_mba.ipynb         # Market basket analysis exploration
│
├── saved_models/
│   ├── best_churn_model.joblib     # Best model (SVM Polynomial)
│   └── optimized_*.joblib          # All 6 tuned models
│
└── outputs/
    ├── optimized_results/      # Metrics CSVs, classification reports
    ├── raw_results/            # Baseline model results
    ├── plots/                  # All generated charts (PNG + HTML)
    └── reports/                # MBA rules, itemsets, summaries
```

---

## 🔬 Part 1 — Telecom Customer Churn Prediction

### Dataset
- **Source:** IBM Telco Customer Churn dataset
- **Size:** 7,043 customers × 21 features
- **Target:** `Churn` (Yes / No) → binary classification

### Feature Engineering
| Feature | Description |
|---|---|
| `AvgChargePerMonth` | Total charges ÷ tenure (spend velocity) |
| `TenureToChargesRatio` | Monthly vs lifetime spend pattern |
| `tenure_bin` | Tenure grouped into 4 bands (0–12, 13–24, 25–48, 49–72 months) |
| `MonthlyCharges_bin` | Low / Medium / High / Very High |
| `TotalCharges_bin` | Low / Medium / High / Very High |

### Preprocessing Pipeline
- Missing value imputation (median for numeric, mode for categorical)
- Duplicate removal
- `StandardScaler` on numeric features
- `OneHotEncoder` on categorical features
- **SMOTE** oversampling to handle class imbalance (optimised models only)
- Custom **decision threshold tuning** per model to maximise F1

### Models & Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **SVM Polynomial** ✅ | **83.5%** | **82.0%** | **81.5%** | **0.817** |
| SVM RBF | 82.9% | 81.0% | 78.3% | 0.796 |
| Logistic Regression | 82.4% | 81.0% | 78.6% | 0.798 |
| Decision Tree | 81.1% | 79.6% | 78.6% | 0.791 |
| Rule-Based Classifier | 80.5% | 78.9% | 79.1% | 0.790 |
| SVM Linear | 79.4% | 75.8% | 82.1% | 0.788 |

> **Best Model: SVM Polynomial** — CV F1 = 0.812, Decision Threshold = 0.79

---

## 🛒 Part 2 — Market Basket Analysis

### Dataset
- **Source:** Groceries transaction dataset
- **Format:** Plain text, one transaction per line
- **Default settings:** min support = 0.02, min confidence = 0.3

### Algorithms Implemented

| Algorithm | Approach | Speed |
|---|---|---|
| **Apriori** | Breadth-first candidate generation | Slower on large datasets |
| **FP-Growth** | Compressed FP-tree structure | Significantly faster |

Both algorithms produce identical association rules — FP-Growth consistently outperforms Apriori in runtime, making it the preferred choice at scale.

### Key Outputs
- Frequent itemsets with support scores
- Association rules ranked by **lift**, confidence, and support
- Runtime comparison between Apriori and FP-Growth
- Top-10 rules by lift saved to `outputs/reports/`

---

## 🖥️ Streamlit Dashboard

The dashboard has three main sections:

- **Churn Predictor** — input customer details, get live churn probability from the best saved model
- **Model Performance** — compare raw vs optimised results, view confusion matrices, classification reports, and metric charts
- **Market Basket Analysis** — run Apriori or FP-Growth interactively, adjust support/confidence thresholds, explore rules and itemsets

### Run locally

```bash
# 1. Clone the repo
git clone https://github.com/AreebaTahir10/dsc306-data-mining.git
cd "dsc306-data-mining/dm terminal"

# 2. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the dashboard
streamlit run app.py
```

---

## 🛠️ Tech Stack

| Category | Libraries |
|---|---|
| Dashboard | Streamlit 1.44 |
| ML & Preprocessing | Scikit-learn, Imbalanced-learn (SMOTE) |
| Association Mining | MLxtend (Apriori, FP-Growth) |
| Data | Pandas, NumPy, SciPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Model Persistence | Joblib |
| Notebooks | Jupyter, IPyKernel |

---

## 📊 Generated Outputs

All charts and reports are saved automatically under `outputs/`:

- Confusion matrices (Matplotlib, Seaborn, Plotly versions)
- Accuracy / Precision / Recall / F1 comparison charts
- MBA support–confidence scatter plots
- Top itemsets bar charts
- Apriori vs FP-Growth runtime comparison
- Classification reports as `.txt` files
- Model metrics as `.csv` files
- Association rules as `.csv` files ranked by lift

---

## 📋 Requirements

- Python 3.10 – 3.13
- See `requirements.txt` for full pinned dependencies

---

*Built as part of DSC306 — Data Mining coursework.*
