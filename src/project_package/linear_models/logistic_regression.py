"""Binary Logistic Regression with L2 regularization."""

from __future__ import annotations

import numpy as np

from ..base import NotFittedError, validate_X, validate_X_y
from ..utils.metrics import accuracy_score


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid activation."""
    z_clip = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


class LogisticRegression:
    """Binary L2-regularized Logistic Regression trained via batch gradient descent.

    Minimizes binary cross-entropy loss:
    $$J(w, b) = -\\frac{1}{n} \\sum_{i=1}^{n} \\left[y_i \\log(\\hat{p}_i)
        + (1 - y_i)\\log(1 - \\hat{p}_i)\\right] + \\frac{\\alpha}{2} \\|w\\|_2^2$$
    """

    def __init__(
        self,
        alpha: float = 0.0,
        learning_rate: float = 0.1,
        max_iter: int = 2000,
        tol: float = 1e-6,
    ) -> None:
        if alpha < 0:
            raise ValueError("alpha must be non-negative.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1.")

        self.alpha = float(alpha)
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.classes_: np.ndarray | None = None
        self.loss_history_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegression:
        """Fit binary logistic regression model using gradient descent."""
        X_arr, y_arr = validate_X_y(X, y, classification=True)
        classes = np.unique(y_arr)
        if classes.size != 2:
            raise ValueError(
                "LogisticRegression supports binary classification only; "
                f"got {classes.size} classes."
            )

        self.classes_ = classes
        y_bin = (y_arr == classes[1]).astype(float)

        n_samples, n_features = X_arr.shape
        w = np.zeros(n_features, dtype=float)
        b = 0.0
        self.loss_history_ = []

        for _ in range(self.max_iter):
            logits = X_arr @ w + b
            probs = _sigmoid(logits)

            eps = 1e-12
            bce = -np.mean(
                y_bin * np.log(probs + eps) + (1.0 - y_bin) * np.log(1.0 - probs + eps)
            )
            reg = 0.5 * self.alpha * float(np.dot(w, w))
            self.loss_history_.append(float(bce + reg))

            error = probs - y_bin
            grad_w = (X_arr.T @ error) / n_samples + self.alpha * w
            grad_b = float(np.mean(error))

            w_new = w - self.learning_rate * grad_w
            b_new = b - self.learning_rate * grad_b

            if np.linalg.norm(w_new - w) < self.tol and abs(b_new - b) < self.tol:
                w, b = w_new, b_new
                break
            w, b = w_new, b_new

        self.coef_ = w
        self.intercept_ = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability estimates of shape (n_samples, 2)."""
        if self.coef_ is None or self.intercept_ is None:
            raise NotFittedError("This LogisticRegression instance is not fitted yet.")
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.coef_.shape[0]:
            raise ValueError(f"Expected {self.coef_.shape[0]} features, got {X_arr.shape[1]}.")
        p1 = _sigmoid(X_arr @ self.coef_ + self.intercept_)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary class labels."""
        if self.classes_ is None:
            raise NotFittedError("This LogisticRegression instance is not fitted yet.")
        probs = self.predict_proba(X)
        return self.classes_[(probs[:, 1] >= 0.5).astype(int)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return mean classification accuracy on (X, y)."""
        _, y_arr = validate_X_y(X, y, classification=True)
        return accuracy_score(y_arr, self.predict(X))
