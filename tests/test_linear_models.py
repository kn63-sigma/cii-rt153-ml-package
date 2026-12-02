"""Unit tests for LinearRegression and LogisticRegression."""

import numpy as np
import pytest

from project_package.base import NotFittedError
from project_package.linear_models import LinearRegression, LogisticRegression


def test_linear_regression_analytical_solution():
    # Exact noiseless plane: y = 3*x1 - 2*x2 + 5
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 3.0]])
    y = np.array([5.0, 8.0, 3.0, 5.0])

    model = LinearRegression(alpha=0.0).fit(X, y)
    assert np.isclose(model.intercept_, 5.0)
    assert np.allclose(model.coef_, np.array([3.0, -2.0]))
    assert np.allclose(model.predict(X), y)
    assert np.isclose(model.score(X, y), 1.0)


def test_ridge_regression_shrinks_coefficients():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 3))
    y = 4.0 * X[:, 0] - 2.0 * X[:, 1] + rng.normal(scale=0.5, size=40)

    ols = LinearRegression(alpha=0.0).fit(X, y)
    ridge = LinearRegression(alpha=10.0).fit(X, y)
    assert np.linalg.norm(ridge.coef_) < np.linalg.norm(ols.coef_)


def test_logistic_regression_linearly_separable():
    X = np.array([[-3.0, -2.0], [-2.0, -1.0], [2.0, 1.0], [3.0, 2.0]])
    y = np.array([0, 0, 1, 1])

    clf = LogisticRegression(learning_rate=0.5, max_iter=500, alpha=0.001).fit(X, y)
    preds = clf.predict(X)
    probs = clf.predict_proba(X)

    assert np.array_equal(preds, y)
    assert probs.shape == (4, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert clf.loss_history_[-1] < clf.loss_history_[0]


def test_linear_models_validation_and_unfitted():
    with pytest.raises(NotFittedError):
        LinearRegression().predict(np.array([[1.0, 2.0]]))

    with pytest.raises(NotFittedError):
        LogisticRegression().predict(np.array([[1.0, 2.0]]))

    with pytest.raises(ValueError):
        LinearRegression(alpha=-1.0)

    with pytest.raises(ValueError):
        LogisticRegression().fit(np.array([[1.0], [2.0]]), np.array([1, 1]))
