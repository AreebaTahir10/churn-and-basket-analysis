# DSC306 Terminal Project — Report Addition (1 Page)

**Project:** Customer Churn Prediction + Market Basket Analysis Dashboard  
**Stack:** Python, scikit-learn, mlxtend, Streamlit

---

### 1. MBA Dataset and Preprocessing

The **groceries** file has **9,835 transactions** (one basket per line, comma-separated items). We cleaned baskets by stripping names, removing blanks, and deduplicating items in the same purchase. A **one-hot matrix** (9,835 rows × 169 products) was built with mlxtend’s `TransactionEncoder`. Mining used **min_support = 0.02** and **min_confidence = 0.30**.

### 2. Apriori vs FP-Growth

**Apriori** scans the data in passes and builds candidate itemsets level by level. **FP-Growth** compresses transactions into an FP-tree and mines patterns with less repeated scanning, so it is usually faster on bigger data. In our runs both methods found **122 frequent itemsets** and **37 rules**. **FP-Growth was slightly faster** (~0.079s vs ~0.083s for Apriori in the notebook run), with identical outputs.

### 3. Key Rule Findings

Top rules by **lift** showed common combinations such as **whole milk + other vegetables → root vegetables** (lift ≈ 2.84), **root vegetables + whole milk → other vegetables** (lift ≈ 2.45), and **root vegetables → other vegetables** (lift ≈ 2.25). We also saw links between **yogurt, butter, curd**, and **whole milk / vegetables**. These patterns support bundle offers and shelf layout because customers often buy these items together.

### 4. Churn Models and Preprocessing

The **Telco Customer Churn** data (7,043 records) was cleaned (fixed `TotalCharges`, removed duplicates), then encoded with **scaling, label encoding, and one-hot encoding** in a sklearn pipeline. Six models were tested: **Decision Tree, Logistic Regression, Rule-Based Classifier, SVM Linear, SVM RBF, SVM Polynomial**. **Preprocessing and tuning improved performance**: for example, raw Decision Tree F1 ≈ 0.49 vs optimized ≈ 0.61; best overall was **SVM Polynomial** (test accuracy ≈ 0.75, F1 ≈ 0.62) with `class_weight='balanced'`.

### 5. Interface Design

The **Streamlit** app has sidebar pages: **Home**, **Classification Dashboard**, **Model Comparison**, and **Market Basket Dashboard**. Raw experiment outputs stay in notebooks/reports only; the dashboard uses **optimized models** from `saved_models/`. Classification inputs match real Telco fields (dropdowns, sliders, radios, numbers). Users select a model, click **Predict**, and see **churn (Yes/No)** plus **confidence**. The MBA page auto-loads groceries, adjusts support/confidence, and runs **Apriori** or **FP-Growth** with tables and charts.

### 6. Runtime Comparison

| Algorithm | Itemsets | Rules | Runtime (approx.) |
|-----------|----------|-------|-------------------|
| Apriori | 122 | 37 | ~0.08 s |
| FP-Growth | 122 | 37 | **~0.08 s (faster)** |

Optimized churn training (6 models, 5-fold CV) took ~20 minutes once; saved joblib models give fast predictions in the app.

---

**Conclusion:** The project delivers churn prediction and market basket insights in one interface. Preprocessing helped churn accuracy; MBA highlighted realistic grocery pairs; **FP-Growth** matched Apriori’s results with slightly better speed on our data.
