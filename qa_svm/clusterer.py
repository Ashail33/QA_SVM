"""Quantum Annealing Support Vector Clustering.

Implementation of Ben-Hur et al.'s Support Vector Clustering, with the
underlying one-class SVM (smallest enclosing feature-space sphere) trained on
a quantum annealer.

The dual is

    min_alpha  sum_ij a_i a_j K(x_i, x_j) - sum_i a_i K(x_i, x_i)
    s.t.       0 <= a_i <= C,  sum_i a_i = 1

Cluster assignment then comes from a graph whose edges are sample pairs whose
connecting segment stays inside the enclosing sphere in feature space.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_is_fitted

from qa_svm.encoding import BinaryEncoder
from qa_svm.kernels import compute_kernel
from qa_svm.solver import AnnealerSolver


class QASVClustering(BaseEstimator, ClusterMixin):
    """Support Vector Clustering trained by quantum annealing.

    Parameters
    ----------
    C : float
        Upper bound on each multiplier. Setting C >= 1 turns off outlier
        rejection (hard sphere); smaller values allow bounded support vectors
        which are flagged as outliers (label ``-1``).
    kernel, gamma, degree, coef0 :
        Kernel hyperparameters. RBF is the standard SVC kernel.
    n_bits, base :
        Binary encoding parameters for the multipliers.
    penalty : float, optional
        Coefficient on the (sum_i a_i - 1)^2 penalty.
    solver : AnnealerSolver, optional
    sv_threshold : float
        Below this fraction of C, multipliers are treated as zero.
    n_segment_samples : int
        Number of points sampled along each segment x_i->x_j when building
        the cluster-connectivity graph.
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
        n_segment_samples: int = 10,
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
        self.n_segment_samples = n_segment_samples

    def _kernel(self, X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
        return compute_kernel(
            X,
            Y,
            kernel=self.kernel,
            gamma=self.gamma,
            degree=self.degree,
            coef0=self.coef0,
        )

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "QASVClustering":
        X = np.asarray(X, dtype=float)
        n = X.shape[0]

        # alpha_max = min(C, 1) -- the sum-to-1 constraint caps any single alpha.
        alpha_max = min(self.C, 1.0)
        encoder = BinaryEncoder(n_bits=self.n_bits, base=self.base, max_value=alpha_max)
        c = encoder.coeffs
        n_bits = encoder.n_bits

        K = self._kernel(X)
        K_diag = np.diag(K)

        penalty = self.penalty
        if penalty is None:
            penalty = float(np.abs(K).max()) if K.size else 1.0

        # Objective: sum_ij a_i a_j K_ij - sum_i a_i K_ii + penalty*(sum a - 1)^2
        # The penalty expands to: penalty*(sum_ij a_i a_j - 2 sum_i a_i + 1).
        # Constant terms drop from the QUBO. Combined coefficients:
        #   quadratic: K_ij + penalty
        #   linear:    -K_ii - 2*penalty
        Mc = K + penalty
        lin = -K_diag - 2.0 * penalty

        size = n * n_bits
        Q = np.zeros((size, size), dtype=float)
        cc = np.outer(c, c)

        for i in range(n):
            for j in range(n):
                Q[i * n_bits:(i + 1) * n_bits,
                  j * n_bits:(j + 1) * n_bits] += Mc[i, j] * cc

        for i in range(n):
            for k in range(n_bits):
                Q[i * n_bits + k, i * n_bits + k] += lin[i] * c[k]

        solver = self.solver or AnnealerSolver()
        bits = solver.solve(Q).reshape(n, n_bits)
        alpha = encoder.decode(bits)

        # Renormalize (penalty enforces sum=1 only approximately under
        # discretization). Avoid division by zero.
        s = alpha.sum()
        if s > 0:
            alpha = alpha / s

        self.X_train_ = X
        self.alpha_ = alpha
        self.encoder_ = encoder
        self.kernel_matrix_ = K

        # Sphere parameters in feature space.
        # |a|^2 = sum_ij alpha_i alpha_j K_ij  (constant, the squared center norm)
        self._a_norm_sq = float(alpha @ K @ alpha)

        # Distance^2 from any training point to the center:
        # R2(x_i) = K_ii - 2 (K alpha)_i + |a|^2
        self._dist_sq_train = K_diag - 2.0 * (K @ alpha) + self._a_norm_sq

        # Radius is the maximum feature-space distance among non-bounded
        # support vectors. Continuous SVC has every margin SV at the same
        # distance, but binary discretization spreads them out -- taking the
        # max ensures every non-outlier training point lies inside the sphere.
        margin_mask = (alpha > self.sv_threshold * alpha_max) & (
            alpha < (1.0 - self.sv_threshold) * alpha_max
        )
        if np.any(margin_mask):
            self.radius_sq_ = float(np.max(self._dist_sq_train[margin_mask]))
        else:
            interior = alpha < (1.0 - self.sv_threshold) * alpha_max
            if np.any(interior):
                self.radius_sq_ = float(np.max(self._dist_sq_train[interior]))
            else:
                self.radius_sq_ = float(np.max(self._dist_sq_train))

        self.support_ = np.where(alpha > self.sv_threshold * alpha_max)[0]
        bounded = alpha >= (1.0 - self.sv_threshold) * alpha_max
        self.outliers_ = np.where(bounded)[0]

        self.labels_ = self._assign_clusters(X, bounded)
        return self

    def _dist_sq(self, X: np.ndarray) -> np.ndarray:
        K_xt = self._kernel(X, self.X_train_)
        K_xx = np.array(
            [self._kernel(X[i:i + 1])[0, 0] for i in range(X.shape[0])]
        )
        return K_xx - 2.0 * (K_xt @ self.alpha_) + self._a_norm_sq

    def _segment_inside(self, x: np.ndarray, y: np.ndarray) -> bool:
        """True iff the segment x->y stays inside the enclosing sphere."""
        ts = np.linspace(0.0, 1.0, self.n_segment_samples + 2)[1:-1]
        pts = np.outer(1.0 - ts, x) + np.outer(ts, y)
        d = self._dist_sq(pts)
        return bool(np.all(d <= self.radius_sq_ + 1e-9))

    def _assign_clusters(self, X: np.ndarray, bounded: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        parent = np.arange(n)

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

        for i in range(n):
            if bounded[i]:
                continue
            for j in range(i + 1, n):
                if bounded[j]:
                    continue
                if self._segment_inside(X[i], X[j]):
                    union(i, j)

        roots = np.array([find(i) for i in range(n)])
        labels = np.full(n, -1, dtype=int)
        next_label = 0
        for r in np.unique(roots):
            members = np.where(roots == r)[0]
            members = members[~bounded[members]]
            if members.size == 0:
                continue
            labels[members] = next_label
            next_label += 1
        return labels

    def fit_predict(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return self.fit(X).labels_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign new points to the nearest training cluster, or -1 if outside the sphere."""
        check_is_fitted(self, "alpha_")
        X = np.asarray(X, dtype=float)
        labels = np.full(X.shape[0], -1, dtype=int)
        d = self._dist_sq(X)
        for idx, x in enumerate(X):
            if d[idx] > self.radius_sq_:
                continue
            for j in range(self.X_train_.shape[0]):
                if self.labels_[j] == -1:
                    continue
                if self._segment_inside(x, self.X_train_[j]):
                    labels[idx] = self.labels_[j]
                    break
        return labels
