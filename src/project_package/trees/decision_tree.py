"""CART Decision Tree Classifier and Regressor implemented from scratch in NumPy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..base import NotFittedError, validate_X, validate_X_y
from ..utils.metrics import accuracy_score, r2_score


@dataclass
class _TreeNode:
    """Internal or leaf node of a binary CART decision tree."""

    feature_index: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    value: np.ndarray | float | None = None

    @property
    def is_leaf(self) -> bool:
        return self.feature_index is None


class _BaseDecisionTree:
    """Base CART binary decision tree supporting feature subsampling."""

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        random_state: int | None = 42,
    ) -> None:
        if max_depth is not None and max_depth < 1:
            raise ValueError("max_depth must be >= 1 or None.")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2.")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1.")

        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.random_state = random_state

        self.tree_: _TreeNode | None = None
        self.n_features_in_: int | None = None
        self.feature_importances_: np.ndarray | None = None

    def _resolve_max_features(self, n_features: int, is_classification: bool) -> int:
        mf = self.max_features
        if mf is None:
            return n_features
        if isinstance(mf, str):
            if mf == "sqrt":
                return max(1, int(np.sqrt(n_features)))
            if mf == "log2":
                return max(1, int(np.log2(n_features)))
            raise ValueError("max_features string must be 'sqrt' or 'log2'.")
        if isinstance(mf, float):
            if not (0.0 < mf <= 1.0):
                raise ValueError("max_features float must be in (0.0, 1.0].")
            return max(1, int(np.ceil(mf * n_features)))
        if isinstance(mf, int):
            if not (1 <= mf <= n_features):
                raise ValueError(f"max_features int must be in [1, {n_features}].")
            return mf
        return max(1, int(np.sqrt(n_features))) if is_classification else n_features

    def _impurity(self, y: np.ndarray) -> float:
        raise NotImplementedError

    def _leaf_value(self, y: np.ndarray) -> np.ndarray | float:
        raise NotImplementedError

    def _best_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator,
        n_sub_features: int,
    ) -> tuple[int | None, float | None, float]:
        n_samples, n_features = X.shape
        parent_impurity = self._impurity(y)
        best_gain = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None

        feature_indices = (
            np.arange(n_features)
            if n_sub_features == n_features
            else rng.choice(n_features, size=n_sub_features, replace=False)
        )

        for feat in feature_indices:
            col = X[:, feat]
            unique_vals = np.unique(col)
            if unique_vals.size < 2:
                continue
            thresholds = 0.5 * (unique_vals[:-1] + unique_vals[1:])
            for thresh in thresholds:
                left_mask = col <= thresh
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue

                imp_left = self._impurity(y[left_mask])
                imp_right = self._impurity(y[~left_mask])
                weighted_imp = (n_left * imp_left + n_right * imp_right) / n_samples
                gain = parent_impurity - weighted_imp
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(feat)
                    best_thresh = float(thresh)

        return best_feat, best_thresh, best_gain

    def _build_tree(
        self,
        X: np.ndarray,
        y: np.ndarray,
        depth: int,
        rng: np.random.Generator,
        n_sub_features: int,
        importances: np.ndarray,
    ) -> _TreeNode:
        n_samples = X.shape[0]
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or n_samples < self.min_samples_split
            or self._impurity(y) == 0.0
        ):
            return _TreeNode(value=self._leaf_value(y))

        feat, thresh, gain = self._best_split(X, y, rng, n_sub_features)
        if feat is None or thresh is None:
            return _TreeNode(value=self._leaf_value(y))

        importances[feat] += (n_samples / self._total_samples) * gain
        left_mask = X[:, feat] <= thresh
        left_child = self._build_tree(
            X[left_mask], y[left_mask], depth + 1, rng, n_sub_features, importances
        )
        right_child = self._build_tree(
            X[~left_mask], y[~left_mask], depth + 1, rng, n_sub_features, importances
        )
        return _TreeNode(
            feature_index=feat,
            threshold=thresh,
            left=left_child,
            right=right_child,
        )

    def _predict_row(self, row: np.ndarray, node: _TreeNode) -> np.ndarray | float:
        curr = node
        while not curr.is_leaf:
            assert curr.feature_index is not None and curr.threshold is not None
            if row[curr.feature_index] <= curr.threshold:
                assert curr.left is not None
                curr = curr.left
            else:
                assert curr.right is not None
                curr = curr.right
        assert curr.value is not None
        return curr.value


class DecisionTreeClassifier(_BaseDecisionTree):
    """CART Decision Tree Classifier using Gini impurity."""

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        random_state: int | None = 42,
    ) -> None:
        super().__init__(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
        )
        self.classes_: np.ndarray | None = None

    def _impurity(self, y: np.ndarray) -> float:
        if y.size == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / y.size
        return float(1.0 - np.sum(probs * probs))

    def _leaf_value(self, y: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        counts = np.array([np.sum(y == c) for c in self.classes_], dtype=float)
        return counts / np.sum(counts)

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifier:
        """Fit CART decision tree classifier on (X, y)."""
        X_arr, y_arr = validate_X_y(X, y, classification=True)
        self.classes_ = np.unique(y_arr)
        self.n_features_in_ = X_arr.shape[1]
        self._total_samples = X_arr.shape[0]
        n_sub = self._resolve_max_features(self.n_features_in_, is_classification=True)

        rng = np.random.default_rng(self.random_state)
        importances = np.zeros(self.n_features_in_, dtype=float)
        self.tree_ = self._build_tree(X_arr, y_arr, 0, rng, n_sub, importances)
        total_imp = float(np.sum(importances))
        self.feature_importances_ = importances / total_imp if total_imp > 0 else importances
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for rows in X."""
        if self.tree_ is None or self.classes_ is None or self.n_features_in_ is None:
            raise NotFittedError("This DecisionTreeClassifier instance is not fitted yet.")
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_arr.shape[1]}.")
        return np.vstack([self._predict_row(row, self.tree_) for row in X_arr])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for rows in X."""
        probs = self.predict_proba(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(probs, axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return mean classification accuracy on (X, y)."""
        _, y_arr = validate_X_y(X, y, classification=True)
        return accuracy_score(y_arr, self.predict(X))


class DecisionTreeRegressor(_BaseDecisionTree):
    """CART Decision Tree Regressor minimizing Mean Squared Error (variance)."""

    def _impurity(self, y: np.ndarray) -> float:
        if y.size == 0:
            return 0.0
        return float(np.var(y))

    def _leaf_value(self, y: np.ndarray) -> float:
        return float(np.mean(y))

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeRegressor:
        """Fit CART decision tree regressor on (X, y)."""
        X_arr, y_arr = validate_X_y(X, y, classification=False)
        self.n_features_in_ = X_arr.shape[1]
        self._total_samples = X_arr.shape[0]
        n_sub = self._resolve_max_features(self.n_features_in_, is_classification=False)

        rng = np.random.default_rng(self.random_state)
        importances = np.zeros(self.n_features_in_, dtype=float)
        self.tree_ = self._build_tree(X_arr, y_arr, 0, rng, n_sub, importances)
        total_imp = float(np.sum(importances))
        self.feature_importances_ = importances / total_imp if total_imp > 0 else importances
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous target values for rows in X."""
        if self.tree_ is None or self.n_features_in_ is None:
            raise NotFittedError("This DecisionTreeRegressor instance is not fitted yet.")
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_arr.shape[1]}.")
        return np.array([float(self._predict_row(row, self.tree_)) for row in X_arr], dtype=float)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return R^2 coefficient of determination on (X, y)."""
        _, y_arr = validate_X_y(X, y, classification=False)
        return r2_score(y_arr, self.predict(X))
