"""K-Means Clustering with K-Means++ initialization implemented in NumPy."""

from __future__ import annotations

import numpy as np

from ..base import NotFittedError, validate_X


class KMeans:
    """Lloyd's K-Means clustering algorithm with K-Means++ centroid seeding."""

    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 300,
        tol: float = 1e-4,
        n_init: int = 5,
        random_state: int | None = 42,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1.")
        if tol < 0:
            raise ValueError("tol must be non-negative.")
        if n_init < 1:
            raise ValueError("n_init must be >= 1.")

        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.n_init = int(n_init)
        self.random_state = random_state

        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float | None = None
        self.n_features_in_: int | None = None

    def _init_centroids_plus_plus(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        n_samples, n_features = X.shape
        centers = np.empty((self.n_clusters, n_features), dtype=float)
        first_idx = int(rng.integers(0, n_samples))
        centers[0] = X[first_idx]

        closest_dist_sq = np.sum((X - centers[0]) ** 2, axis=1)
        for c in range(1, self.n_clusters):
            total_dist = float(np.sum(closest_dist_sq))
            if total_dist <= 0.0:
                idx = int(rng.integers(0, n_samples))
            else:
                probs = closest_dist_sq / total_dist
                idx = int(rng.choice(n_samples, p=probs))
            centers[c] = X[idx]
            new_dist_sq = np.sum((X - centers[c]) ** 2, axis=1)
            closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)

        return centers

    def _run_single(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, float]:
        n_samples = X.shape[0]
        centers = self._init_centroids_plus_plus(X, rng)
        labels = np.zeros(n_samples, dtype=int)

        for _ in range(self.max_iter):
            dist_sq = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels = np.argmin(dist_sq, axis=1)

            new_centers = np.empty_like(centers)
            for k in range(self.n_clusters):
                mask = labels == k
                if np.any(mask):
                    new_centers[k] = np.mean(X[mask], axis=0)
                else:
                    new_centers[k] = X[int(rng.integers(0, n_samples))]

            shift = float(np.sqrt(np.sum((new_centers - centers) ** 2)))
            centers = new_centers
            if shift <= self.tol:
                break

        final_dist_sq = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(final_dist_sq, axis=1)
        inertia = float(np.sum(final_dist_sq[np.arange(n_samples), labels]))
        return centers, labels, inertia

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> KMeans:
        """Compute K-Means clustering on X."""
        del y
        X_arr = validate_X(X)
        if X_arr.shape[0] < self.n_clusters:
            raise ValueError(
                f"n_samples={X_arr.shape[0]} must be >= n_clusters={self.n_clusters}."
            )

        self.n_features_in_ = X_arr.shape[1]
        rng = np.random.default_rng(self.random_state)

        best_inertia = np.inf
        best_centers: np.ndarray | None = None
        best_labels: np.ndarray | None = None

        for _ in range(self.n_init):
            centers, labels, inertia = self._run_single(X_arr, rng)
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers
                best_labels = labels

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = float(best_inertia)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform X to a cluster-distance space of shape (n_samples, n_clusters)."""
        if self.cluster_centers_ is None or self.n_features_in_ is None:
            raise NotFittedError("This KMeans instance is not fitted yet.")
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_arr.shape[1]}.")
        return np.sqrt(np.sum((X_arr[:, None, :] - self.cluster_centers_[None, :, :]) ** 2, axis=2))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the closest cluster index for each sample in X."""
        dists = self.transform(X)
        return np.argmin(dists, axis=1)

    def fit_predict(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """Fit K-Means and return cluster labels."""
        self.fit(X, y)
        assert self.labels_ is not None
        return self.labels_
