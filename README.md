# CII RT-153 Industrial Rework Analytics & ML Library

An applied machine learning library (`project_package`) built from scratch in NumPy and evaluated on the Construction Industry Institute (CII) Research Team 153 dataset to forecast field rework exposure and guide Quality Control (QC) inspector staffing on capital construction projects.

---

## Business Problem & Engineering Motivation

Field rework—demolishing, modifying, or rebuilding work already installed—routinely consumes **5% to 15%+ of total installed construction cost** on complex industrial facilities (chemical plants, refineries, power generation, and heavy manufacturing). Traditional QA/QC staffing relies on fixed headcount heuristics rather than quantitative risk indicators available at construction mobilization.

Drawing on the empirical benchmark from **CII Research Team 153 (*Field Rework Index: Early Warning for Field Rework and Cost Growth*)**, this project addresses two operational decisions:

1. **Continuous Rework Exposure (`rework_pct`):** Estimating expected field rework as a percentage of total project cost prior to peak field execution.
2. **High-Risk QC Triage (`high_rework`):** Flagging projects projected to exceed the **5.0% rework threshold** so project controls teams can allocate senior QC inspectors and targeted craft surveillance early.

### Dataset & 2026 Cost Normalization (`data/cii_rt153.py`)

* **Scope:** $N = 80$ completed industrial construction projects across 8 facility sectors (`Chemical Plant`, `Oil/Gas`, `Power Plant`, `Paper Plant`, `Food Processing`, `Mfg Facility`, `Steel/Alum`, `Transportation`), pruned to remove single-observation sectors.
* **Inflation Escalation:** Original July 2001 project budgets (`cost_2001`, in $M) are escalated to 2026 USD (`cost_2026`) at a 3.0% annual compound rate ($C_{2026} = C_{2001} \times 1.03^{25} \approx 2.0938 \times C_{2001}$).
* **Predictor Matrix:** Engineering completion fraction at construction start (`engr_val`), domain sector risk multiplier (`sector_risk`), and log-scaled 2026 project budget (`log_cost_2026`).

---

## Applied Benchmark Workflow (`examples/`)

The executed notebook [`examples/01_cii_rt153_rework_benchmark.ipynb`](examples/01_cii_rt153_rework_benchmark.ipynb) runs an end-to-end evaluation across five algorithm families:

* **Rework Regression (`rework_pct`):** Compares Ridge `LinearRegression`, distance-weighted `KNeighborsRegressor`, `DecisionTreeRegressor`, `RandomForestRegressor`, and `MLPRegressor` using out-of-sample RMSE and $R^2$.
* **High-Rework Triage (`rework_pct >= 5.0%`):** Evaluates `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, and `MLPClassifier` on holdout classification accuracy.
* **Portfolio Archetypes & Anomaly Detection:** Uses `PCA` (2D variance projection), `KMeans` ($k=3$ project scale/risk tiers), and `DBSCAN` density clustering to isolate outlier projects.

---

## Quickstart Example

```python
from data.cii_rt153 import load_cii_features_targets
from project_package import LogisticRegression, RandomForestRegressor
from project_package.utils.metrics import accuracy_score, r2_score
from project_package.utils.preprocessing import StandardScaler, train_test_split

# 1. Load CII RT-153 data (2026 USD normalized)
X, y, feature_names = load_cii_features_targets(task="regression")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

# 2. Predict continuous rework percentage
reg = RandomForestRegressor(n_estimators=40, max_depth=5, random_state=42).fit(X_train_s, y_train)
print("Holdout R2:", round(float(r2_score(y_test, reg.predict(X_test_s))), 3))

# 3. Classify high-rework risk (rework_pct >= 5.0%)
X_c, y_c, _ = load_cii_features_targets(task="classification")
Xc_train, Xc_test, yc_train, yc_test = train_test_split(X_c, y_c, test_size=0.25, random_state=42)
scaler_c = StandardScaler().fit(Xc_train)

clf = LogisticRegression(learning_rate=0.1, max_iter=800).fit(scaler_c.transform(Xc_train), yc_train)
print("QC Triage Accuracy:", round(float(accuracy_score(yc_test, clf.predict(scaler_c.transform(Xc_test)))), 3))
```

---

## Installation & Verification

This repository uses [`uv`](https://docs.astral.sh/uv/) for deterministic dependency management:

```bash
# Install package and development dependencies
uv sync --extra dev

# Run the unit test suite (18 tests across all 5 model families)
uv run pytest -v

# Run static code checks
uv run ruff check src tests

# Launch the applied CII RT-153 benchmark notebook
uv run jupyter lab examples/
```

---

## Repository Architecture

```text
cii_rt153_ml_package/
├── README.md
├── pyproject.toml
├── .gitignore
├── src/
│   └── project_package/
│       ├── __init__.py
│       ├── base.py                 # NotFittedError & array validation utilities
│       ├── linear_models/          # LinearRegression (OLS/Ridge), LogisticRegression
│       ├── neighbors/              # KNeighborsRegressor, KNeighborsClassifier
│       ├── neural_networks/        # MLPRegressor, MLPClassifier
│       ├── trees/                  # DecisionTree/RandomForest Regressors & Classifiers
│       ├── unsupervised/           # KMeans, PCA, DBSCAN
│       └── utils/                  # StandardScaler, train_test_split, metrics
├── examples/
│   └── 01_cii_rt153_rework_benchmark.ipynb
├── tests/                          # Pytest unit test suite
├── data/                           # CII RT-153 Appendix F dataset loader & provenance
└── .github/workflows/ci.yml        # Automated Ruff + Pytest CI pipeline
```
