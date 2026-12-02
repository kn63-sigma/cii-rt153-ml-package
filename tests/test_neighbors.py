"""Unit tests for KNeighborsRegressor, KNeighborsClassifier, and CII RT-153 data."""

import numpy as np
import pytest
from data.cii_rt153 import load_cii_features_targets, load_cii_rt153_dataframe

from project_package.base import NotFittedError
from project_package.neighbors import KNeighborsClassifier, KNeighborsRegressor
from project_package.utils import MinMaxScaler, StandardScaler, train_test_split


def test_knn_regressor_exact_inverse_distance_calculation():
    X_train = np.array([[0.0], [2.0], [5.0]])
    y_train = np.array([10.0, 20.0, 50.0])
    X_query = np.array([[1.0]])

    # Distances to [0.0], [2.0], [5.0] from [1.0] are 1.0, 1.0, 4.0
    # Weights: 1/1, 1/1, 1/4 -> sum = 2.25
    # Prediction: (10*1 + 20*1 + 50*0.25) / 2.25 = 42.5 / 2.25
    knn = KNeighborsRegressor(n_neighbors=3, weights="distance").fit(X_train, y_train)
    pred = knn.predict(X_query)
    assert np.isclose(pred[0], 42.5 / 2.25)


def test_knn_feature_weights_and_classifier():
    X = np.array([[0.0, 0.0], [0.1, 10.0], [5.0, 0.0], [5.1, 10.0]])
    y = np.array([0, 0, 1, 1])

    # Heavily weight feature 0 so vertical spread on feature 1 does not alter class
    clf = KNeighborsClassifier(n_neighbors=2, feature_weights=[10.0, 0.01]).fit(X, y)
    preds = clf.predict(np.array([[0.05, 5.0], [5.05, 5.0]]))
    assert np.array_equal(preds, np.array([0, 1]))


def test_cii_rt153_pipeline_and_scalers():
    df = load_cii_rt153_dataframe()
    assert len(df) == 80
    assert df["sector"].value_counts().min() >= 2

    X, y, _ = load_cii_features_targets(task="regression")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = MinMaxScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    knn = KNeighborsRegressor(n_neighbors=3, feature_weights=[2.5, 2.0, 1.5]).fit(
        X_train_s, y_train
    )
    preds = knn.predict(X_test_s)
    assert preds.shape == y_test.shape
    assert np.all(np.isfinite(preds))

    std_scaler = StandardScaler().fit(X_train)
    assert np.allclose(std_scaler.transform(X_train).mean(axis=0), 0.0, atol=1e-7)


def test_knn_exceptions():
    with pytest.raises(NotFittedError):
        KNeighborsRegressor(n_neighbors=2).predict(np.array([[1.0]]))

    with pytest.raises(ValueError):
        KNeighborsRegressor(n_neighbors=5).fit(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]))

    with pytest.raises(ValueError):
        KNeighborsRegressor(n_neighbors=1, feature_weights=[-1.0]).fit(
            np.array([[1.0], [2.0]]), np.array([1.0, 2.0])
        )
