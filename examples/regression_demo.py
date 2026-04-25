"""Fit a QA-SVR to a noisy sine curve."""

from __future__ import annotations

import numpy as np

from qa_svm import QASVR, AnnealerSolver


def main() -> None:
    rng = np.random.default_rng(0)
    X = np.linspace(-3.0, 3.0, 30).reshape(-1, 1)
    y_clean = np.sin(X).ravel()
    y = y_clean + 0.1 * rng.standard_normal(X.shape[0])

    solver = AnnealerSolver(num_reads=200, seed=42)
    svr = QASVR(
        C=4.0,
        epsilon=0.1,
        kernel="rbf",
        gamma=0.5,
        n_bits=3,
        base=2.0,
        solver=solver,
    )
    svr.fit(X, y)

    y_pred = svr.predict(X)
    rmse = float(np.sqrt(np.mean((y_pred - y_clean) ** 2)))
    print(f"# support vectors: {svr.support_.size} / {X.shape[0]}")
    print(f"intercept (b)    : {svr.intercept_:+.4f}")
    print(f"RMSE vs truth    : {rmse:.4f}")


if __name__ == "__main__":
    main()
