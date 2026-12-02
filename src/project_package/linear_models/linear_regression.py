"""Ordinary Least Squares and L2-Regularized Ridge Linear Regression."""

from __future__ import annotations

import numpy as np

from project_package.base import check_is_fitted, validate_X, validate_X_y
from project_package.utils.metrics import r2_score


class LinearRegression:
    """Linear least squares regressor with optional L2 (Ridge) regularization.

    Solves the closed-form normal equations:
    $$\\min_{w, b} \frac{1}{2n} \\|Xw + b - y\\|_2^2 + \frac{\alpha}{2} \\|w\\|_2^2$$
    without penalizing the intercept term $b$.

    Parameters
    ----------
    alpha : float, default=0.0
        L2 regularization strength. When `alpha=0.0`, uses pseudoinverse OLS.
    fit_intercept : bool, default=True
        Whether to estimate an intercept term.

    Attributes
    ----------
    coef_ : np.ndarray of shape (n_features,)
        Estimated feature weights.
    intercept_ : float
        Estimated intercept scalar (`0.0` if `fit_intercept=False`).
    n_features_in_ : int
        Number of features observed during `fit`.
    """

    def __init__(self, alpha: float = 0.0, fit_intercept: bool = True) -> None:
        if alpha < 0.0:
            raise ValueError(f"alpha must be non-negative, got {alpha}.")
        self.alpha = float(alpha)
        self.fit_intercept = bool(fit_intercept)
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.n_features_in_: int | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearRegression:
        """Fit linear model to training data `(X, y)`.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training feature matrix.
        y : np.ndarray of shape (n_samples,)
            Continuous target values.

        Returns
        -------
        LinearRegression
            Fitted estimator instance.
        """
        X_arr, y_arr = validate_X_y(X, y, classification=False)
        n_samples, n_features = X_arr.shape
        self.n_features_in_ = n_features

        if self.fit_intercept:
            X_aug = np.column_stack([np.ones(n_samples, dtype=np.float64), X_arr])
            reg = np.eye(n_features + 1, dtype=np.float64) * (self.alpha * n_samples)
            reg[0, 0] = 0.0  # Do not regularize intercept
        else:
            X_aug = X_arr
            reg = np.eye(n_features, dtype=np.float64) * (self.alpha * n_samples)

        if self.alpha == 0.0:
            params = np.linalg.pinv(X_aug) @ y_arr
        else:
            gram = X_aug.T @ X_aug + reg
            params = np.linalg.solve(gram, X_aug.T @ y_arr)

        if self.fit_intercept:
            self.intercept_ = float(params[0])
            self.coef_ = params[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = params

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous target values for samples in `X`.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Query feature matrix.

        Returns
        -------
        np.ndarray of shape (n_samples,)
            Predicted target values.
        """
        check_is_fitted(self, ["coef_", "intercept_", "n_features_in_"])
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_arr.shape[1]}.")
        return X_arr @ self.coef_ + self.intercept_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return the coefficient of determination $R^2$ on `(X, y)`."""
        _, y_arr = validate_X_y(X, y, classification=False)
        return r2_score(y_arr, self.predict(X))
