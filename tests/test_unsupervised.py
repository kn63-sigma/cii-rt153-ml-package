"""Unit tests for KMeans, PCA, and DBSCAN."""

from __future__ import annotations

import numpy as np
import pytest

from project_package.base import NotFittedError
from project_package.unsupervised import DBSCAN, PCA, KMeans


def test_kmeans_separates_distinct_blobs() -> None:
    rng = np.random.default_rng(101)
    c1 = rng.normal([0.0, 0.0], 0.25, size=(40, 2))
    c2 = rng.normal([5.0, 5.0], 0.25, size=(40, 2))
    c3 = rng.normal([10.0, 0.0], 0.25, size=(40, 2))
    X = np.vstack([c1, c2, c3])

    km = KMeans(n_clusters=3, random_state=101).fit(X)
    assert km.labels_ is not None
    assert len(np.unique(km.labels_[:40])) == 1
    assert len(np.unique(km.labels_[40:80])) == 1
    assert len(np.unique(km.labels_[80:])) == 1
    assert len(np.unique(km.labels_)) == 3
    assert km.predict(np.array([[0.1, -0.1]]))[0] == km.labels_[0]


def test_pca_variance_and_reconstruction() -> None:
    rng = np.random.default_rng(202)
    t = rng.normal(0.0, 2.0, size=(80, 1))
    X = np.hstack([t, 2.0 * t + 1.0, -0.5 * t + 3.0])

    pca = PCA(n_components=1).fit(X)
    Z = pca.transform(X)
    X_rec = pca.inverse_transform(Z)

    assert Z.shape == (80, 1)
    assert pca.explained_variance_ratio_ is not None
    assert pca.explained_variance_ratio_[0] > 0.999
    np.testing.assert_allclose(X_rec, X, atol=1e-10)


def test_dbscan_clusters_and_noise() -> None:
    rng = np.random.default_rng(303)
    cluster_a = rng.normal([0.0, 0.0], 0.15, size=(25, 2))
    cluster_b = rng.normal([4.0, 4.0], 0.15, size=(25, 2))
    outliers = np.array([[20.0, 20.0], [-15.0, 12.0]])
    X = np.vstack([cluster_a, cluster_b, outliers])

    labels = DBSCAN(eps=0.6, min_samples=4).fit_predict(X)
    assert np.all(labels[:25] == labels[0]) and labels[0] >= 0
    assert np.all(labels[25:50] == labels[25]) and labels[25] >= 0
    assert labels[0] != labels[25]
    assert np.all(labels[50:] == -1)


def test_unsupervised_validation_and_unfitted() -> None:
    with pytest.raises(NotFittedError):
        KMeans().predict(np.zeros((2, 2)))
    with pytest.raises(NotFittedError):
        PCA().transform(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        KMeans(n_clusters=0)
    with pytest.raises(ValueError):
        PCA(n_components=0)
    with pytest.raises(ValueError):
        DBSCAN(eps=-0.1)
