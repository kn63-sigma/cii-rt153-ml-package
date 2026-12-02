"""Base estimator interfaces and input validation utilities."""

from __future__ import annotations

import numpy as np


class NotFittedError(RuntimeError):
    """Exception raised when `predict` or `transform` is called before `fit`."""


def validate_X(X: np.ndarray | list, allow_1d: bool = False) -> np.ndarray:
    """Validate and convert input feature array to a finite 2D float64 NumPy array.

    Parameters
    ----------
    X : array-like
        Input feature matrix.
    allow_1d : bool, default=False
        Whether to accept a 1D array without raising ValueError.

    Returns
    -------
    np.ndarray
        Validated 2D float64 array.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Input array X must not be empty.")
    if arr.ndim == 1:
        if allow_1d:
            arr = arr.reshape(-1, 1)
        else:
            raise ValueError(f"Expected 2D array for X, got 1D array with shape {arr.shape}.")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got {arr.ndim}D array with shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input array X contains NaN or infinite values.")
    return arr


def validate_X_y(
    X: np.ndarray | list,
    y: np.ndarray | list,
    classification: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate feature matrix X and target vector y for supervised learning.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Training feature matrix.
    y : array-like of shape (n_samples,)
        Target values.
    classification : bool, default=False
        If True, validates that `y` contains at least two distinct classes.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Validated `(X_arr, y_arr)`.
    """
    X_arr = validate_X(X, allow_1d=False)
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError(f"Expected 1D target array y, got shape {y_arr.shape}.")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"Sample count mismatch: X has {X_arr.shape[0]} rows, y has {y_arr.shape[0]}."
        )
    if classification:
        classes = np.unique(y_arr)
        if classes.size < 2:
            raise ValueError("Classification target y must contain at least 2 distinct classes.")
    else:
        y_arr = y_arr.astype(np.float64)
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("Target array y contains NaN or infinite values.")
    return X_arr, y_arr


def check_is_fitted(estimator: object, attributes: list[str]) -> None:
    """Verify that required fitted attributes exist on `estimator`.

    Parameters
    ----------
    estimator : object
        Estimator instance to verify.
    attributes : list[str]
        Attribute names populated during `fit`.
    """
    missing = [attr for attr in attributes if getattr(estimator, attr, None) is None]
    if missing:
        raise NotFittedError(
            f"{estimator.__class__.__name__} is not fitted yet. "
            f"Missing fitted attributes: {missing}. Call 'fit' before using this estimator."
        )
