"""Leakage-free preprocessing scalers and deterministic data splitting."""

from __future__ import annotations

import numpy as np

from project_package.base import check_is_fitted, validate_X


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int | None = None,
    stratify: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split arrays into reproducible train and test subsets.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Feature matrix.
    y : np.ndarray of shape (n_samples,)
        Target vector.
    test_size : float, default=0.2
        Proportion of dataset to include in the test split in `(0, 1)`.
    random_state : int or None, default=None
        Seed for reproducible shuffling.
    stratify : np.ndarray or None, default=None
        If not None, data is split in a stratified fashion using this as class labels.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        `(X_train, X_test, y_train, y_test)`.
    """
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be strictly between 0 and 1, got {test_size}.")
    X_arr = validate_X(X)
    y_arr = np.asarray(y)
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X and y must have the same number of samples.")

    rng = np.random.default_rng(random_state)
    n_samples = X_arr.shape[0]

    if stratify is not None:
        strat_arr = np.asarray(stratify)
        train_idx_list: list[np.ndarray] = []
        test_idx_list: list[np.ndarray] = []
        for cls in np.unique(strat_arr):
            cls_indices = np.where(strat_arr == cls)[0]
            perm = rng.permutation(cls_indices)
            n_test_cls = max(1, int(round(len(cls_indices) * test_size)))
            test_idx_list.append(perm[:n_test_cls])
            train_idx_list.append(perm[n_test_cls:])
        test_idx = rng.permutation(np.concatenate(test_idx_list))
        train_idx = rng.permutation(np.concatenate(train_idx_list))
    else:
        perm = rng.permutation(n_samples)
        n_test = max(1, int(round(n_samples * test_size)))
        test_idx = perm[:n_test]
        train_idx = perm[n_test:]

    return X_arr[train_idx], X_arr[test_idx], y_arr[train_idx], y_arr[test_idx]


class StandardScaler:
    """Standardize features by removing the mean and scaling to unit variance."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> StandardScaler:
        """Compute mean and standard deviation on training data only."""
        X_arr = validate_X(X)
        self.mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0)
        self.scale_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply standardization using fitted training statistics."""
        check_is_fitted(self, ["mean_", "scale_"])
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(f"Expected {self.mean_.shape[0]} features, got {X_arr.shape[1]}.")
        return (X_arr - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit to `X` and return standardized array."""
        return self.fit(X).transform(X)


class MinMaxScaler:
    """Transform features by scaling each feature to the `[0, 1]` range."""

    def __init__(self) -> None:
        self.data_min_: np.ndarray | None = None
        self.data_max_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> MinMaxScaler:
        """Compute minimum and maximum values on training data only."""
        X_arr = validate_X(X)
        self.data_min_ = np.min(X_arr, axis=0)
        self.data_max_ = np.max(X_arr, axis=0)
        span = self.data_max_ - self.data_min_
        self.scale_ = np.where(span == 0.0, 1.0, span)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Scale features to `[0, 1]` using fitted training bounds."""
        check_is_fitted(self, ["data_min_", "scale_"])
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.data_min_.shape[0]:
            raise ValueError(f"Expected {self.data_min_.shape[0]} features, got {X_arr.shape[1]}.")
        return (X_arr - self.data_min_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit to `X` and return `[0, 1]` scaled array."""
        return self.fit(X).transform(X)
