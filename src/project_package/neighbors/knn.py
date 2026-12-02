"""Weighted Euclidean K-Nearest Neighbors for regression and classification."""

from __future__ import annotations

import numpy as np

from project_package.base import check_is_fitted, validate_X, validate_X_y
from project_package.utils.metrics import accuracy_score, r2_score


class _BaseKNN:
    r"""Shared weighted Euclidean distance and neighbor lookup engine.

    Supports optional feature weights $W = (w_1, \dots, w_p)$ so domain-normalized
    dimensions (such as engineering maturity, sector rigor, and log-cost) can be
    weighted according to empirical importance:
    $$d(x, x') = \sqrt{\sum_{j=1}^{p} w_j (x_j - x'_j)^2}$$

    Parameters
    ----------
    n_neighbors : int, default=3
        Number of nearest neighbors $K$ to retrieve.
    weights : {"uniform", "distance"}, default="distance"
        Weight function used in prediction. `"distance"` weights neighbors by
        $1 / \max(\epsilon, d_i)$.
    feature_weights : array-like of shape (n_features,) or None, default=None
        Optional non-negative per-feature weights inside the Euclidean metric.
    """

    def __init__(
        self,
        n_neighbors: int = 3,
        weights: str = "distance",
        feature_weights: np.ndarray | list[float] | None = None,
    ) -> None:
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}.")
        if weights not in {"uniform", "distance"}:
            raise ValueError(f"weights must be 'uniform' or 'distance', got {weights!r}.")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.feature_weights = feature_weights

        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.feature_weights_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    def _validate_and_store_training_data(
        self, X: np.ndarray, y: np.ndarray, classification: bool
    ) -> None:
        X_arr, y_arr = validate_X_y(X, y, classification=classification)
        if self.n_neighbors > X_arr.shape[0]:
            raise ValueError(
                f"n_neighbors ({self.n_neighbors}) cannot exceed n_samples ({X_arr.shape[0]})."
            )
        self.n_features_in_ = X_arr.shape[1]
        if self.feature_weights is None:
            self.feature_weights_ = np.ones(self.n_features_in_, dtype=np.float64)
        else:
            fw = np.asarray(self.feature_weights, dtype=np.float64)
            if fw.shape != (self.n_features_in_,):
                raise ValueError(
                    f"feature_weights must have shape ({self.n_features_in_},), got {fw.shape}."
                )
            if np.any(fw < 0.0) or not np.all(np.isfinite(fw)):
                raise ValueError("feature_weights must contain finite non-negative numbers.")
            self.feature_weights_ = fw

        self.X_train_ = X_arr
        self.y_train_ = y_arr

    def kneighbors(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find the K nearest neighbors and weighted Euclidean distances for `X`.

        Parameters
        ----------
        X : np.ndarray of shape (n_queries, n_features)
            Query feature matrix.

        Returns
        -------
        distances : np.ndarray of shape (n_queries, n_neighbors)
            Sorted weighted Euclidean distances to the nearest neighbors.
        indices : np.ndarray of shape (n_queries, n_neighbors)
            Indices of the nearest neighbors in `X_train_`.
        """
        check_is_fitted(self, ["X_train_", "y_train_", "feature_weights_", "n_features_in_"])
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_arr.shape[1]}.")

        # Broadcasted weighted squared Euclidean distance: (n_queries, n_train, n_features)
        diff = X_arr[:, np.newaxis, :] - self.X_train_[np.newaxis, :, :]
        sq_dist = np.sum(self.feature_weights_[np.newaxis, np.newaxis, :] * (diff**2), axis=2)
        dist_matrix = np.sqrt(np.maximum(0.0, sq_dist))

        neighbor_idx = np.argsort(dist_matrix, axis=1)[:, : self.n_neighbors]
        neighbor_dist = np.take_along_axis(dist_matrix, neighbor_idx, axis=1)
        return neighbor_dist, neighbor_idx

    def _compute_neighbor_weights(self, distances: np.ndarray) -> np.ndarray:
        """Convert neighbor distances into normalized row-wise interpolation weights."""
        if self.weights == "uniform":
            return np.full_like(distances, 1.0 / self.n_neighbors, dtype=np.float64)
        inv = 1.0 / np.maximum(1e-4, distances)
        return inv / np.sum(inv, axis=1, keepdims=True)


class KNeighborsRegressor(_BaseKNN):
    """K-Nearest Neighbors regressor with inverse-distance weighting."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNeighborsRegressor:
        """Store training instances and continuous targets."""
        self._validate_and_store_training_data(X, y, classification=False)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous target values for query samples in `X`."""
        distances, indices = self.kneighbors(X)
        weights = self._compute_neighbor_weights(distances)
        neighbor_targets = self.y_train_[indices]
        return np.sum(weights * neighbor_targets, axis=1)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return the coefficient of determination $R^2$ on `(X, y)`."""
        _, y_arr = validate_X_y(X, y, classification=False)
        return r2_score(y_arr, self.predict(X))


class KNeighborsClassifier(_BaseKNN):
    """K-Nearest Neighbors classifier with distance-weighted class voting."""

    def __init__(
        self,
        n_neighbors: int = 3,
        weights: str = "distance",
        feature_weights: np.ndarray | list[float] | None = None,
    ) -> None:
        super().__init__(n_neighbors=n_neighbors, weights=weights, feature_weights=feature_weights)
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNeighborsClassifier:
        """Store training instances and discrete class labels."""
        self._validate_and_store_training_data(X, y, classification=True)
        self.classes_ = np.unique(self.y_train_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probability distribution across `classes_`."""
        check_is_fitted(self, ["classes_"])
        distances, indices = self.kneighbors(X)
        weights = self._compute_neighbor_weights(distances)
        neighbor_labels = self.y_train_[indices]

        proba = np.zeros((X.shape[0], self.classes_.size), dtype=np.float64)
        for cls_idx, cls_val in enumerate(self.classes_):
            mask = (neighbor_labels == cls_val).astype(np.float64)
            proba[:, cls_idx] = np.sum(weights * mask, axis=1)
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict discrete class labels for samples in `X`."""
        proba = self.predict_proba(X)
        best_idx = np.argmax(proba, axis=1)
        return self.classes_[best_idx]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return mean classification accuracy on `(X, y)`."""
        _, y_arr = validate_X_y(X, y, classification=True)
        return accuracy_score(y_arr, self.predict(X))
