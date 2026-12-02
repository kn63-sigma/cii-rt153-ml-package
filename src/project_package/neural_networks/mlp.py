"""Multi-Layer Perceptron (MLP) Classifier and Regressor with backpropagation."""

from __future__ import annotations

import numpy as np

from ..base import NotFittedError, validate_X, validate_X_y
from ..utils.metrics import accuracy_score, r2_score


def _relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def _relu_grad(z: np.ndarray) -> np.ndarray:
    return (z > 0.0).astype(float)


def _tanh(z: np.ndarray) -> np.ndarray:
    return np.tanh(z)


def _tanh_grad(z: np.ndarray) -> np.ndarray:
    t = np.tanh(z)
    return 1.0 - t * t


def _softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


class _BaseMLP:
    """Base Multi-Layer Perceptron trained with mini-batch gradient descent."""

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (32, 16),
        activation: str = "relu",
        alpha: float = 1e-4,
        learning_rate: float = 0.01,
        max_iter: int = 300,
        batch_size: int | None = 32,
        tol: float = 1e-5,
        random_state: int | None = 42,
    ) -> None:
        if not hidden_layer_sizes or any(h < 1 for h in hidden_layer_sizes):
            raise ValueError("hidden_layer_sizes must contain positive integers.")
        if activation not in {"relu", "tanh"}:
            raise ValueError("activation must be 'relu' or 'tanh'.")
        if alpha < 0:
            raise ValueError("alpha must be non-negative.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1.")

        self.hidden_layer_sizes = tuple(int(h) for h in hidden_layer_sizes)
        self.activation = activation
        self.alpha = float(alpha)
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.batch_size = batch_size
        self.tol = float(tol)
        self.random_state = random_state

        self.weights_: list[np.ndarray] | None = None
        self.biases_: list[np.ndarray] | None = None
        self.loss_history_: list[float] = []

    def _act(self, z: np.ndarray) -> np.ndarray:
        return _relu(z) if self.activation == "relu" else _tanh(z)

    def _act_grad(self, z: np.ndarray) -> np.ndarray:
        return _relu_grad(z) if self.activation == "relu" else _tanh_grad(z)

    def _init_params(self, n_in: int, n_out: int) -> None:
        rng = np.random.default_rng(self.random_state)
        dims = [n_in, *self.hidden_layer_sizes, n_out]
        self.weights_ = []
        self.biases_ = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:], strict=True):
            scale = np.sqrt(2.0 / fan_in) if self.activation == "relu" else np.sqrt(1.0 / fan_in)
            self.weights_.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases_.append(np.zeros((1, fan_out), dtype=float))

    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        assert self.weights_ is not None and self.biases_ is not None
        activations = [X]
        pre_activations: list[np.ndarray] = []
        a = X
        for idx, (w, b) in enumerate(zip(self.weights_, self.biases_, strict=True)):
            z = a @ w + b
            pre_activations.append(z)
            if idx < len(self.weights_) - 1:
                a = self._act(z)
            else:
                a = z
            activations.append(a)
        return activations, pre_activations

    def _train_loop(
        self,
        X: np.ndarray,
        target: np.ndarray,
        is_classification: bool,
    ) -> None:
        n_samples, n_features = X.shape
        n_out = target.shape[1]
        self._init_params(n_features, n_out)
        assert self.weights_ is not None and self.biases_ is not None

        rng = np.random.default_rng(self.random_state)
        eff_batch = n_samples if self.batch_size is None else min(self.batch_size, n_samples)
        self.loss_history_ = []

        for _ in range(self.max_iter):
            indices = rng.permutation(n_samples)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_samples, eff_batch):
                batch_idx = indices[start : start + eff_batch]
                xb = X[batch_idx]
                yb = target[batch_idx]
                m = xb.shape[0]

                activations, pre_activations = self._forward(xb)
                logits = activations[-1]

                if is_classification:
                    probs = _softmax(logits)
                    eps = 1e-12
                    data_loss = -np.mean(np.sum(yb * np.log(probs + eps), axis=1))
                    delta = (probs - yb) / m
                else:
                    diff = logits - yb
                    data_loss = 0.5 * float(np.mean(np.sum(diff * diff, axis=1)))
                    delta = diff / m

                reg_loss = 0.5 * self.alpha * sum(float(np.sum(w * w)) for w in self.weights_)
                epoch_loss += float(data_loss + reg_loss)
                n_batches += 1

                for layer in range(len(self.weights_) - 1, -1, -1):
                    a_prev = activations[layer]
                    grad_w = a_prev.T @ delta + self.alpha * self.weights_[layer]
                    grad_b = np.sum(delta, axis=0, keepdims=True)
                    if layer > 0:
                        delta = (delta @ self.weights_[layer].T) * self._act_grad(
                            pre_activations[layer - 1]
                        )
                    self.weights_[layer] -= self.learning_rate * grad_w
                    self.biases_[layer] -= self.learning_rate * grad_b

            avg_loss = epoch_loss / max(1, n_batches)
            self.loss_history_.append(avg_loss)
            if (
                len(self.loss_history_) > 10
                and abs(self.loss_history_[-2] - avg_loss) < self.tol
            ):
                break


class MLPClassifier(_BaseMLP):
    """Multi-Layer Perceptron classifier with softmax cross-entropy loss."""

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (32, 16),
        activation: str = "relu",
        alpha: float = 1e-4,
        learning_rate: float = 0.02,
        max_iter: int = 400,
        batch_size: int | None = 32,
        tol: float = 1e-5,
        random_state: int | None = 42,
    ) -> None:
        super().__init__(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            alpha=alpha,
            learning_rate=learning_rate,
            max_iter=max_iter,
            batch_size=batch_size,
            tol=tol,
            random_state=random_state,
        )
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLPClassifier:
        """Fit MLP classifier on (X, y)."""
        X_arr, y_arr = validate_X_y(X, y, classification=True)
        classes = np.unique(y_arr)
        if classes.size < 2:
            raise ValueError("MLPClassifier requires at least 2 classes.")
        self.classes_ = classes
        y_idx = np.searchsorted(classes, y_arr)
        one_hot = np.eye(classes.size, dtype=float)[y_idx]
        self._train_loop(X_arr, one_hot, is_classification=True)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities of shape (n_samples, n_classes)."""
        if self.weights_ is None or self.classes_ is None:
            raise NotFittedError("This MLPClassifier instance is not fitted yet.")
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.weights_[0].shape[0]:
            raise ValueError(
                f"Expected {self.weights_[0].shape[0]} features, got {X_arr.shape[1]}."
            )
        activations, _ = self._forward(X_arr)
        return _softmax(activations[-1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        probs = self.predict_proba(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(probs, axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return mean classification accuracy on (X, y)."""
        _, y_arr = validate_X_y(X, y, classification=True)
        return accuracy_score(y_arr, self.predict(X))


class MLPRegressor(_BaseMLP):
    """Multi-Layer Perceptron regressor with squared error loss."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLPRegressor:
        """Fit MLP regressor on (X, y)."""
        X_arr, y_arr = validate_X_y(X, y, classification=False)
        self._train_loop(X_arr, y_arr.reshape(-1, 1), is_classification=False)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous target values."""
        if self.weights_ is None:
            raise NotFittedError("This MLPRegressor instance is not fitted yet.")
        X_arr = validate_X(X)
        if X_arr.shape[1] != self.weights_[0].shape[0]:
            raise ValueError(
                f"Expected {self.weights_[0].shape[0]} features, got {X_arr.shape[1]}."
            )
        activations, _ = self._forward(X_arr)
        return activations[-1].ravel()

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return R^2 coefficient of determination on (X, y)."""
        _, y_arr = validate_X_y(X, y, classification=False)
        return r2_score(y_arr, self.predict(X))
