"""Quantum Annealing Support Vector Regressor (epsilon-SVR)."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from qa_svm.encoding import BinaryEncoder
from qa_svm.kernels import compute_kernel
from qa_svm.solver import AnnealerSolver


class QASVR(BaseEstimator, RegressorMixin):
    """Epsilon-insensitive SVR trained by quantum annealing.

    Solves the dual

        min_{a, a*}  (1/2) sum_ij (a_i - a*_i)(a_j - a*_j) K_ij
                     + eps sum_i (a_i + a*_i) - sum_i y_i (a_i - a*_i)
        s.t.         0 <= a_i, a*_i <= C,  sum_i (a_i - a*_i) = 0

    by encoding both ``a`` and ``a*`` as base-B binary expansions.
    """

    def __init__(
        self,
        C: float = 1.0,
        epsilon: float = 0.1,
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
        self.epsilon = epsilon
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

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QASVR":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        n = X.shape[0]
        K = self._kernel(X)
        encoder = BinaryEncoder(n_bits=self.n_bits, base=self.base, max_value=self.C)
        c = encoder.coeffs
        n_bits = encoder.n_bits

        penalty = self.penalty
        if penalty is None:
            penalty = float(np.abs(K).max()) if K.size else 1.0

        # Two multiplier sets per sample: sigma=0 -> alpha (sign +1),
        # sigma=1 -> alpha* (sign -1). Index q = i * (2*n_bits) + sigma*n_bits + k.
        size = 2 * n * n_bits
        Q = np.zeros((size, size), dtype=float)

        signs = np.array([1.0, -1.0])
        cc = np.outer(c, c)

        # Quadratic block between sample i (sign s) and sample j (sign t):
        #   c_k c_l * s * t * (0.5 * K_ij + penalty)
        for i in range(n):
            for s_idx, s in enumerate(signs):
                row0 = i * 2 * n_bits + s_idx * n_bits
                for j in range(n):
                    for t_idx, t in enumerate(signs):
                        col0 = j * 2 * n_bits + t_idx * n_bits
                        coef = s * t * (0.5 * K[i, j] + penalty)
                        Q[row0:row0 + n_bits, col0:col0 + n_bits] += coef * cc

        # Linear term: (eps - s * y_i) on each multiplier u_{i,s}, expanded by c_k.
        for i in range(n):
            for s_idx, s in enumerate(signs):
                lin = self.epsilon - s * y[i]
                for k in range(n_bits):
                    Q[i * 2 * n_bits + s_idx * n_bits + k,
                      i * 2 * n_bits + s_idx * n_bits + k] += lin * c[k]

        solver = self.solver or AnnealerSolver()
        bits = solver.solve(Q).reshape(n, 2, n_bits)
        alpha = encoder.decode(bits[:, 0, :])
        alpha_star = encoder.decode(bits[:, 1, :])
        beta = alpha - alpha_star

        # Bias from samples on the margin. For a margin SV with 0<a_i<C and
        # a*_i = 0: f(x_i) + eps = y_i. For 0<a*_i<C and a_i=0: f(x_i) - eps = y_i.
        decision_no_b = K @ beta
        b_candidates: list[float] = []
        for i in range(n):
            margin_pos = self.sv_threshold * self.C < alpha[i] < (1.0 - self.sv_threshold) * self.C
            margin_neg = self.sv_threshold * self.C < alpha_star[i] < (1.0 - self.sv_threshold) * self.C
            if margin_pos:
                b_candidates.append(y[i] - decision_no_b[i] - self.epsilon)
            if margin_neg:
                b_candidates.append(y[i] - decision_no_b[i] + self.epsilon)

        if not b_candidates:
            # Fall back: use all active SVs without an epsilon offset.
            active = (alpha > self.sv_threshold * self.C) | (alpha_star > self.sv_threshold * self.C)
            if np.any(active):
                b = float(np.mean(y[active] - decision_no_b[active]))
            else:
                b = 0.0
        else:
            b = float(np.mean(b_candidates))

        self.X_train_ = X
        self.alpha_ = alpha
        self.alpha_star_ = alpha_star
        self.beta_ = beta
        self.intercept_ = b
        self.encoder_ = encoder
        self.support_ = np.where(np.abs(beta) > 0)[0]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "beta_")
        X = np.asarray(X, dtype=float)
        K = self._kernel(X, self.X_train_)
        return K @ self.beta_ + self.intercept_
