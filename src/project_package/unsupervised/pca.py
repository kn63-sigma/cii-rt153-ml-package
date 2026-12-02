"""Principal Component Analysis (PCA) via Singular Value Decomposition."""

from __future__ import annotations

import numpy as np

from ..base import NotFittedError, validate_X


class PCA:
    """Linear dimensionality reduction using economy SVD."""

    def __init__(self, n_components: int | float | None = None) -> None:
        if isinstance(n_components, int) and n_components < 1:
            raise ValueError("n_components int must be >= 1.")
        if isinstance(n_components, float) and not (0.0 < n_components <= 1.0):
            raise ValueError("n_components float must be in (0.0, 1.0].")
        self.n_components = n_components

        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.n_components_: int | None = None
        self.n_features_in_: int | None = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> PCA:
        """Fit PCA model with X."""
        del y
        X_arr = validate_X(X)
        n_samples, n_features = X_arr.shape
        if n_samples < 2:
            raise ValueError("PCA requires at least 2 samples.")

        self.n_features_in_ = n_features
        self.mean_ = np.mean(X_arr, axis=0)
        centered = X_arr - self.mean_

        _, singular_vals, vt = np.linalg.svd(centered, full_matrices=False)
        eigvals = (singular_vals**2) / (n_samples - 1)
        total_var = float(np.sum(eigvals))
        ratios = eigvals / total_var if total_var > 0 else np.zeros_like(eigvals)

        if self.n_components is None:
            k = vt.shape[0]
        elif isinstance(self.n_components, float):
            cum_var = np.cumsum(ratios)
            k = int(np.searchsorted(cum_var, self.n_components) + 1)
            k = min(k, vt.shape[0])
        else:
            if self.n_components > vt.shape[0]:
                raise ValueError(
                    f"n_components={self.n_components} exceeds "
                    f"min(n_samples, n_features)={vt.shape[0]}."
                )
            k = int(self.n_components)

        self.n_components_ = k
        self.components_ = vt[:k]
        self.explained_variance_ = eigvals[:k]
        self.explained_variance_ratio_ = ratios[:k]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply dimensionality reduction to X."""
        if self.components_ is None or self.mean_ is None or self.n_features_in_ is None:
            raise NotFittedError("This PCA instance is not fitted yet.")
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_arr.shape[1]}.")
        return (X_arr - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """Fit PCA on X and apply dimensionality reduction."""
        return self.fit(X, y).transform(X)

    def inverse_transform(self, X_transformed: np.ndarray) -> np.ndarray:
        """Transform reduced data back to original feature space."""
        if self.components_ is None or self.mean_ is None or self.n_components_ is None:
            raise NotFittedError("This PCA instance is not fitted yet.")
        Z_arr = validate_X(X_transformed)
        if Z_arr.shape[1] != self.n_components_:
            raise ValueError(f"Expected {self.n_components_} components, got {Z_arr.shape[1]}.")
        return Z_arr @ self.components_ + self.mean_
