"""Random Forest Classifier and Regressor built on CART decision trees."""

from __future__ import annotations

import numpy as np

from ..base import NotFittedError, validate_X, validate_X_y
from ..utils.metrics import accuracy_score, r2_score
from .decision_tree import DecisionTreeClassifier, DecisionTreeRegressor


class RandomForestClassifier:
    """Bootstrap-aggregated ensemble of randomized DecisionTreeClassifiers."""

    def __init__(
        self,
        n_estimators: int = 25,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        random_state: int | None = 42,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be >= 1.")
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.bootstrap = bool(bootstrap)
        self.random_state = random_state

        self.estimators_: list[DecisionTreeClassifier] = []
        self.classes_: np.ndarray | None = None
        self.n_features_in_: int | None = None
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForestClassifier:
        """Fit Random Forest classifier on (X, y)."""
        X_arr, y_arr = validate_X_y(X, y, classification=True)
        n_samples, n_features = X_arr.shape
        self.classes_ = np.unique(y_arr)
        self.n_features_in_ = n_features
        self.estimators_ = []

        rng = np.random.default_rng(self.random_state)
        importances = np.zeros(n_features, dtype=float)

        for _ in range(self.n_estimators):
            seed = int(rng.integers(0, 2**31 - 1))
            if self.bootstrap:
                idx = rng.integers(0, n_samples, size=n_samples)
                X_sample, y_sample = X_arr[idx], y_arr[idx]
            else:
                X_sample, y_sample = X_arr, y_arr

            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=seed,
            ).fit(X_sample, y_sample)
            self.estimators_.append(tree)
            assert tree.feature_importances_ is not None
            importances += tree.feature_importances_

        self.feature_importances_ = importances / self.n_estimators
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities averaged across trees."""
        if not self.estimators_ or self.classes_ is None or self.n_features_in_ is None:
            raise NotFittedError("This RandomForestClassifier instance is not fitted yet.")
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_arr.shape[1]}.")

        avg_probs = np.zeros((X_arr.shape[0], self.classes_.size), dtype=float)
        for tree in self.estimators_:
            assert tree.classes_ is not None
            tree_probs = tree.predict_proba(X_arr)
            col_map = np.searchsorted(self.classes_, tree.classes_)
            avg_probs[:, col_map] += tree_probs
        return avg_probs / len(self.estimators_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for rows in X."""
        probs = self.predict_proba(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(probs, axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return mean classification accuracy on (X, y)."""
        _, y_arr = validate_X_y(X, y, classification=True)
        return accuracy_score(y_arr, self.predict(X))


class RandomForestRegressor:
    """Bootstrap-aggregated ensemble of randomized DecisionTreeRegressors."""

    def __init__(
        self,
        n_estimators: int = 25,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = 1.0,
        bootstrap: bool = True,
        random_state: int | None = 42,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be >= 1.")
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.bootstrap = bool(bootstrap)
        self.random_state = random_state

        self.estimators_: list[DecisionTreeRegressor] = []
        self.n_features_in_: int | None = None
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForestRegressor:
        """Fit Random Forest regressor on (X, y)."""
        X_arr, y_arr = validate_X_y(X, y, classification=False)
        n_samples, n_features = X_arr.shape
        self.n_features_in_ = n_features
        self.estimators_ = []

        rng = np.random.default_rng(self.random_state)
        importances = np.zeros(n_features, dtype=float)

        for _ in range(self.n_estimators):
            seed = int(rng.integers(0, 2**31 - 1))
            if self.bootstrap:
                idx = rng.integers(0, n_samples, size=n_samples)
                X_sample, y_sample = X_arr[idx], y_arr[idx]
            else:
                X_sample, y_sample = X_arr, y_arr

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=seed,
            ).fit(X_sample, y_sample)
            self.estimators_.append(tree)
            assert tree.feature_importances_ is not None
            importances += tree.feature_importances_

        self.feature_importances_ = importances / self.n_estimators
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous target values averaged across trees."""
        if not self.estimators_ or self.n_features_in_ is None:
            raise NotFittedError("This RandomForestRegressor instance is not fitted yet.")
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_arr.shape[1]}.")

        preds = np.column_stack([tree.predict(X_arr) for tree in self.estimators_])
        return np.mean(preds, axis=1)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return R^2 coefficient of determination on (X, y)."""
        _, y_arr = validate_X_y(X, y, classification=False)
        return r2_score(y_arr, self.predict(X))
