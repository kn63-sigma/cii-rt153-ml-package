"""Density-Based Spatial Clustering of Applications with Noise (DBSCAN)."""

from __future__ import annotations

from collections import deque

import numpy as np

from ..base import validate_X


class DBSCAN:
    """Density-based clustering identifying core points, borders, and noise (-1)."""

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        if eps <= 0.0:
            raise ValueError("eps must be positive.")
        if min_samples < 1:
            raise ValueError("min_samples must be >= 1.")

        self.eps = float(eps)
        self.min_samples = int(min_samples)

        self.labels_: np.ndarray | None = None
        self.core_sample_indices_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> DBSCAN:
        """Perform DBSCAN clustering from features."""
        del y
        X_arr = validate_X(X)
        n_samples, n_features = X_arr.shape
        self.n_features_in_ = n_features

        diff = X_arr[:, None, :] - X_arr[None, :, :]
        dist_matrix = np.sqrt(np.sum(diff * diff, axis=2))
        neighborhoods = [np.flatnonzero(dist_matrix[i] <= self.eps) for i in range(n_samples)]

        core_mask = np.array(
            [nbrs.size >= self.min_samples for nbrs in neighborhoods], dtype=bool
        )
        self.core_sample_indices_ = np.flatnonzero(core_mask)

        labels = np.full(n_samples, -1, dtype=int)
        visited = np.zeros(n_samples, dtype=bool)
        cluster_id = 0

        for idx in range(n_samples):
            if visited[idx]:
                continue
            visited[idx] = True
            if not core_mask[idx]:
                continue

            labels[idx] = cluster_id
            queue: deque[int] = deque(int(n) for n in neighborhoods[idx] if n != idx)
            while queue:
                neighbor = queue.popleft()
                if not visited[neighbor]:
                    visited[neighbor] = True
                    if core_mask[neighbor]:
                        for next_nbr in neighborhoods[neighbor]:
                            if not visited[next_nbr]:
                                queue.append(int(next_nbr))
                if labels[neighbor] == -1:
                    labels[neighbor] = cluster_id

            cluster_id += 1

        self.labels_ = labels
        return self

    def fit_predict(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """Compute clusters from X and return cluster labels (-1 indicates noise)."""
        self.fit(X, y)
        assert self.labels_ is not None
        return self.labels_
