# CII RT-153 Machine Learning Library & QC Staffing Analytics

A from-scratch, NumPy-based machine learning package (`project_package`) paired with applied industrial teaching notebooks analyzing Construction Industry Institute (CII) Research Team 153 field rework and Quality Control (QC) staffing decisions.

## Project Goals

1. **Core ML Algorithms from Scratch (`src/project_package/`):** Implement 10 foundational supervised and unsupervised algorithms using clean, vectorized NumPy operations, explicit fitted state, input validation, and NumPy-style docstrings.
2. **Applied Industrial Analytics (`examples/`):** Apply the package to the 80-project CII RT-153 Appendix F dataset (escalated from July 2001 to 2026 dollars) and benchmark datasets to predict construction rework exposure and discrete inspector staffing requirements.

## Installation & Environment Setup

This repository uses [`uv`](https://docs.astral.sh/uv/) for deterministic dependency management:

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install package + dev tools
uv sync --extra dev
```

*(Note: Generate and commit `uv.lock` locally via `uv lock` before pushing to GitHub.)*

## Running Tests & Linting

```bash
# Run the full unit test suite
uv run pytest -v

# Run static code checks
uv run ruff check src tests
```

## Opening & Executing Notebooks

```bash
uv run jupyter lab examples/
```

## Package Organization

```text
project/
├── README.md
├── pyproject.toml
├── src/
│   └── project_package/
│       ├── __init__.py
│       ├── base.py               # BaseEstimator & validation utilities
│       ├── linear_models/        # LinearRegression, LogisticRegression
│       ├── neural_networks/      # MLPClassifier / MLPRegressor
│       ├── neighbors/            # KNeighborsRegressor, KNeighborsClassifier
│       ├── trees/                # DecisionTreeClassifier, DecisionTreeRegressor
│       ├── ensembles/            # RandomForest & GradientBoosting
│       ├── decomposition/        # PCA
│       └── clustering/           # KMeans, DBSCAN
├── examples/                     # Applied teaching notebooks (.ipynb)
├── tests/                        # Pytest verification suite
├── data/                         # CII RT-153 dataset loader & provenance
└── .github/workflows/ci.yml      # Automated CI pipeline
```

## Notebook-to-Algorithm Mapping

| Algorithm | Package Module | Teaching Notebook |
| :--- | :--- | :--- |
| 1. Linear Regression | `project_package.linear_models.LinearRegression` | `examples/01_cii_rework_regression.ipynb` |
| 2. Logistic Regression | `project_package.linear_models.LogisticRegression` | `examples/02_high_rework_classification.ipynb` |
| 3. Neural Network (MLP) | `project_package.neural_networks.MLPClassifier` | `examples/02_high_rework_classification.ipynb` |
| 4. K-Nearest Neighbors | `project_package.neighbors.KNeighborsRegressor` | `examples/01_cii_rework_regression.ipynb` |
| 5. Decision Trees (CART) | `project_package.trees.DecisionTreeClassifier` | `examples/03_trees_and_ensembles.ipynb` |
| 6. Random Forests | `project_package.ensembles.RandomForestClassifier` | `examples/03_trees_and_ensembles.ipynb` |
| 7. Gradient Boosting | `project_package.ensembles.GradientBoostingRegressor` | `examples/03_trees_and_ensembles.ipynb` |
| 8. PCA | `project_package.decomposition.PCA` | `examples/04_unsupervised_project_clustering.ipynb` |
| 9. K-Means Clustering | `project_package.clustering.KMeans` | `examples/04_unsupervised_project_clustering.ipynb` |
| 10. DBSCAN | `project_package.clustering.DBSCAN` | `examples/04_unsupervised_project_clustering.ipynb` |

## Data Sources & Provenance

See [`data/README.md`](data/README.md) for full provenance of the CII RT-153 (*Field Rework Index: Early Warning for Field Rework and Cost Growth*, Appendix F & Appendix D) dataset, singleton-pruning criteria ($N = 80$), and 2026 inflation escalation methodology.

## Known Limitations

- The CII RT-153 Appendix F dataset contains $N = 80$ industrial projects; consequently, high-variance estimators require regularization (`alpha` in Ridge/LinearRegression, `max_depth` in trees) to prevent overfitting.
- Discipline-level workhour distributions are not recorded per project in Appendix F and are therefore modeled hierarchically using CII Appendix D craft rework weights.
