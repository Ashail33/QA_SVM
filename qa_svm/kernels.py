"""Kernel functions used by QA-SVM estimators."""

from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import (
    linear_kernel,
    polynomial_kernel,
    rbf_kernel,
    sigmoid_kernel,
)


_KERNELS = {"linear", "poly", "rbf", "sigmoid"}


def compute_kernel(
    X: np.ndarray,
    Y: np.ndarray | None = None,
    kernel: str = "rbf",
    *,
    gamma: float | None = None,
    degree: int = 3,
    coef0: float = 1.0,
) -> np.ndarray:
    """Compute the kernel matrix K(X, Y) with the requested kernel.

    Mirrors scikit-learn's pairwise interface so QA-SVM stays a drop-in
    replacement for the classical SVM at the kernel level.
    """
    if kernel not in _KERNELS:
        raise ValueError(f"Unknown kernel {kernel!r}; choose from {sorted(_KERNELS)}")

    if gamma is None and X.shape[1] > 0:
        gamma = 1.0 / X.shape[1]

    if kernel == "linear":
        return linear_kernel(X, Y)
    if kernel == "poly":
        return polynomial_kernel(X, Y, degree=degree, gamma=gamma, coef0=coef0)
    if kernel == "rbf":
        return rbf_kernel(X, Y, gamma=gamma)
    return sigmoid_kernel(X, Y, gamma=gamma, coef0=coef0)
