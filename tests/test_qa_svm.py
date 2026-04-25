"""Smoke tests for the QA-SVM estimators using the simulated annealer."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_moons

from qa_svm import QASVC, QASVR, QASVClustering, AnnealerSolver, BinaryEncoder


@pytest.fixture
def fast_solver() -> AnnealerSolver:
    return AnnealerSolver(num_reads=200, seed=42)


def test_binary_encoder_max_value():
    enc = BinaryEncoder(n_bits=4, base=2.0, max_value=5.0)
    bits = np.ones(4)
    assert enc.decode(bits) == pytest.approx(5.0)
    assert enc.decode(np.zeros(4)) == pytest.approx(0.0)


def test_qasvc_separates_well_separated_blobs(fast_solver):
    X, y = make_blobs(n_samples=30, centers=2, cluster_std=0.5, random_state=0)
    clf = QASVC(C=2.0, kernel="rbf", gamma=0.5, n_bits=3, solver=fast_solver)
    clf.fit(X, y)
    assert clf.score(X, y) >= 0.9
    assert clf.support_.size >= 1


def test_qasvc_handles_moons(fast_solver):
    X, y = make_moons(n_samples=40, noise=0.1, random_state=0)
    clf = QASVC(C=4.0, kernel="rbf", gamma=2.0, n_bits=3, solver=fast_solver)
    clf.fit(X, y)
    # RBF moons are easy to fit; we only require non-trivial accuracy.
    assert clf.score(X, y) >= 0.8


def test_qasvr_fits_linear_trend(fast_solver):
    rng = np.random.default_rng(0)
    X = np.linspace(-2.0, 2.0, 25).reshape(-1, 1)
    y = (2.0 * X.ravel() + 0.5) + 0.05 * rng.standard_normal(X.shape[0])
    svr = QASVR(
        C=4.0,
        epsilon=0.1,
        kernel="linear",
        n_bits=3,
        solver=fast_solver,
    )
    svr.fit(X, y)
    y_pred = svr.predict(X)
    rmse = float(np.sqrt(np.mean((y_pred - y) ** 2)))
    assert rmse < 0.6


def test_qasv_clustering_finds_two_clusters(fast_solver):
    X, _ = make_blobs(
        n_samples=24,
        centers=2,
        cluster_std=0.5,
        random_state=1,
        center_box=(-4.0, 4.0),
    )
    qsvc = QASVClustering(
        C=1.0,
        kernel="rbf",
        gamma=0.2,
        n_bits=4,
        solver=fast_solver,
        n_segment_samples=10,
    )
    labels = qsvc.fit_predict(X)
    non_outlier = [label for label in labels if label != -1]
    n_clusters = len(set(non_outlier))
    assert n_clusters >= 2            # well-separated blobs split into >=2 clusters
    assert qsvc.radius_sq_ > 0.0
