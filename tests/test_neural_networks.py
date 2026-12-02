"""Unit tests for from-scratch MLPClassifier and MLPRegressor."""

from __future__ import annotations

import numpy as np
import pytest

from project_package.base import NotFittedError
from project_package.neural_networks import MLPClassifier, MLPRegressor


def test_mlp_classifier_xor_nonlinear() -> None:
    rng = np.random.default_rng(7)
    X = rng.uniform(-1.0, 1.0, size=(160, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)

    clf = MLPClassifier(
        hidden_layer_sizes=(16, 16),
        activation="tanh",
        learning_rate=0.08,
        max_iter=800,
        tol=1e-7,
        random_state=7,
    ).fit(X, y)

    assert clf.score(X, y) >= 0.90
    probs = clf.predict_proba(X[:5])
    assert probs.shape == (5, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_mlp_regressor_nonlinear_curve() -> None:
    rng = np.random.default_rng(11)
    X = np.linspace(-2.0, 2.0, 120).reshape(-1, 1)
    y = X[:, 0] ** 2 + rng.normal(0.0, 0.05, size=120)

    reg = MLPRegressor(
        hidden_layer_sizes=(24, 12),
        activation="tanh",
        learning_rate=0.02,
        max_iter=700,
        random_state=11,
    ).fit(X, y)

    assert reg.score(X, y) >= 0.92


def test_mlp_validation_and_unfitted() -> None:
    with pytest.raises(NotFittedError):
        MLPClassifier().predict(np.zeros((2, 2)))
    with pytest.raises(NotFittedError):
        MLPRegressor().predict(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        MLPClassifier(hidden_layer_sizes=(0,))
    with pytest.raises(ValueError):
        MLPRegressor(activation="sigmoid")
