"""Quantum Annealing Support Vector Classifier."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from qa_svm.encoding import BinaryEncoder
from qa_svm.kernels import compute_kernel
from qa_svm.solver import AnnealerSolver


class QASVC(BaseEstimator, ClassifierMixin):
    """Soft-margin C-SVM trained by quantum annealing.

    Solves the dual

        min_alpha  (1/2) sum_ij a_i a_j y_i y_j K(x_i,x_j) - sum_i a_i
        s.t.       0 <= a_i <= C,   sum_i a_i y_i = 0

    by binary-encoding ``a_i`` and folding the equality constraint in as a
    quadratic penalty.

    Parameters
    ----------
    C : float
        Soft-margin upper bound on each multiplier.
    kernel : {"linear", "poly", "rbf", "sigmoid"}
        Kernel used by the SVM.
    gamma, degree, coef0 :
        Kernel hyperparameters (see ``sklearn.metrics.pairwise``).
    n_bits : int
        Bits per multiplier in the binary expansion.
    base : float
        Encoding base.
    penalty : float, optional
        Coefficient of the equality-constraint penalty. If None, defaults to
        the largest absolute kernel entry, which keeps the constraint on the
        same scale as the objective.
    solver : AnnealerSolver, optional
        Annealer wrapper. A new ``AnnealerSolver()`` is built if omitted.
    sv_threshold : float
        Multipliers below this fraction of C are zeroed out (treated as
        non-support vectors) before computing the bias.
    """

    def __init__(
        self,
        C: float = 1.0,
        kernel: str = "rbf",
        *,
        gamma: float | None = None,
        degree: int = 3,
        coef0: float = 1.0,
        n_bits: int = 3,
        base: float = 2.0,
        penalty: float | None = None,
        solver: AnnealerSolver | None = None,
        sv_threshold: float = 1e-4,
    ):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.n_bits = n_bits
        self.base = base
        self.penalty = penalty
        self.solver = solver
        self.sv_threshold = sv_threshold

    def _kernel(self, X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
        return compute_kernel(
            X,
            Y,
            kernel=self.kernel,
            gamma=self.gamma,
            degree=self.degree,
            coef0=self.coef0,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QASVC":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        classes = np.unique(y)
        if classes.size != 2:
            raise ValueError("QASVC currently supports binary classification only")
        self.classes_ = classes
        y_signed = np.where(y == classes[1], 1.0, -1.0)

        n = X.shape[0]
        K = self._kernel(X)
        encoder = BinaryEncoder(n_bits=self.n_bits, base=self.base, max_value=self.C)
        c = encoder.coeffs                    # (K_bits,)
        n_bits = encoder.n_bits

        # Objective in alpha: (1/2) * alpha^T M alpha - 1^T alpha,
        # where M_ij = y_i y_j K_ij.
        M = (y_signed[:, None] * y_signed[None, :]) * K

        penalty = self.penalty
        if penalty is None:
            penalty = float(np.abs(K).max()) if K.size else 1.0

        # Adding xi*(sum_i a_i y_i)^2 = xi * sum_ij y_i y_j a_i a_j contributes
        # xi * y_i y_j to the quadratic term, i.e. the same M structure with
        # K replaced by 1. Combine into a single coefficient matrix Mc:
        Mc = 0.5 * M + penalty * (y_signed[:, None] * y_signed[None, :])

        # Substitute alpha_i = sum_k c_k a_{i,k}. The QUBO variable index is
        # (i, k) flattened to i*n_bits + k. Quadratic coefficient between
        # (i,k) and (j,l) is c_k * c_l * Mc_ij; linear term -1^T alpha gives
        # -c_k on the diagonal.
        size = n * n_bits
        Q = np.zeros((size, size), dtype=float)

        cc = np.outer(c, c)                   # (n_bits, n_bits)
        for i in range(n):
            for j in range(n):
                Q[i * n_bits:(i + 1) * n_bits,
                  j * n_bits:(j + 1) * n_bits] += Mc[i, j] * cc

        # Linear term -sum_i alpha_i = -sum_{i,k} c_k a_{i,k} -> diagonal.
        for i in range(n):
            for k in range(n_bits):
                Q[i * n_bits + k, i * n_bits + k] -= c[k]

        solver = self.solver or AnnealerSolver()
        bits = solver.solve(Q).reshape(n, n_bits)
        alpha = encoder.decode(bits)

        # Numerical cleanup: kill near-zero multipliers.
        alpha = np.where(alpha < self.sv_threshold * self.C, 0.0, alpha)

        # Bias: average y_i - sum_j alpha_j y_j K(x_j, x_i) over margin SVs
        # (those with 0 < alpha_i < C). Fall back to all SVs if none are
        # strictly interior.
        on_margin = (alpha > self.sv_threshold * self.C) & (
            alpha < (1.0 - self.sv_threshold) * self.C
        )
        if not np.any(on_margin):
            on_margin = alpha > self.sv_threshold * self.C
        if np.any(on_margin):
            decision_no_b = (alpha * y_signed) @ K
            b = float(np.mean(y_signed[on_margin] - decision_no_b[on_margin]))
        else:
            b = 0.0

        self.X_train_ = X
        self.y_signed_ = y_signed
        self.alpha_ = alpha
        self.intercept_ = b
        self.encoder_ = encoder
        self.support_ = np.where(alpha > 0)[0]
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "alpha_")
        X = np.asarray(X, dtype=float)
        K = self._kernel(X, self.X_train_)
        return K @ (self.alpha_ * self.y_signed_) + self.intercept_

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return np.where(scores >= 0, self.classes_[1], self.classes_[0])
