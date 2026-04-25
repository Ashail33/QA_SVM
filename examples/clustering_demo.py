"""Cluster two well-separated blobs with QA support vector clustering."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_blobs

from qa_svm import QASVClustering, AnnealerSolver


def main() -> None:
    X, _ = make_blobs(
        n_samples=24, centers=2, cluster_std=0.5, random_state=1, center_box=(-4.0, 4.0)
    )

    solver = AnnealerSolver(num_reads=400, seed=42)
    qsvc = QASVClustering(
        C=1.0,
        kernel="rbf",
        gamma=0.2,
        n_bits=4,
        base=2.0,
        solver=solver,
        n_segment_samples=12,
    )
    labels = qsvc.fit_predict(X)

    print(f"unique labels   : {sorted(np.unique(labels).tolist())}")
    print(f"# support vectors: {qsvc.support_.size} / {X.shape[0]}")
    print(f"radius^2         : {qsvc.radius_sq_:.4f}")
    for k in np.unique(labels):
        members = np.where(labels == k)[0]
        print(f"cluster {k:>2}: size={members.size}")


if __name__ == "__main__":
    main()
