"""Unit tests for CART Decision Trees and Random Forests."""

from __future__ import annotations

import numpy as np
import pytest

from project_package.base import NotFittedError
from project_package.trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)


def test_decision_tree_and_random_forest_classifier() -> None:
    rng = np.random.default_rng(21)
    X = rng.normal(0.0, 1.0, size=(140, 4))
    y = ((X[:, 0] > 0.2) & (X[:, 1] > -0.3) | (X[:, 2] > 0.8)).astype(int)

    tree = DecisionTreeClassifier(max_depth=5, random_state=21).fit(X, y)
    rf = RandomForestClassifier(n_estimators=20, max_depth=5, random_state=21).fit(X, y)

    assert tree.score(X, y) >= 0.90
    assert rf.score(X, y) >= 0.92
    assert rf.feature_importances_ is not None
    np.testing.assert_allclose(np.sum(rf.feature_importances_), 1.0, atol=1e-6)


def test_decision_tree_and_random_forest_regressor() -> None:
    rng = np.random.default_rng(33)
    X = rng.uniform(-2.0, 2.0, size=(120, 3))
    y = 3.0 * X[:, 0] - 2.0 * (X[:, 1] ** 2) + rng.normal(0.0, 0.1, size=120)

    tree = DecisionTreeRegressor(max_depth=6, random_state=33).fit(X, y)
    rf = RandomForestRegressor(n_estimators=20, max_depth=6, random_state=33).fit(X, y)

    assert tree.score(X, y) >= 0.88
    assert rf.score(X, y) >= 0.90


def test_trees_validation_and_unfitted() -> None:
    with pytest.raises(NotFittedError):
        DecisionTreeClassifier().predict(np.zeros((2, 2)))
    with pytest.raises(NotFittedError):
        DecisionTreeRegressor().predict(np.zeros((2, 2)))
    with pytest.raises(NotFittedError):
        RandomForestClassifier().predict(np.zeros((2, 2)))
    with pytest.raises(NotFittedError):
        RandomForestRegressor().predict(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        DecisionTreeClassifier(max_depth=0)
    with pytest.raises(ValueError):
        RandomForestRegressor(n_estimators=0)
