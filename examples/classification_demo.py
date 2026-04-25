"""Train a QA-SVM classifier on the two-moons dataset."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from qa_svm import QASVC, AnnealerSolver


def main() -> None:
    X, y = make_moons(n_samples=60, noise=0.15, random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0
    )

    solver = AnnealerSolver(num_reads=200, seed=42)
    clf = QASVC(
        C=3.0,
        kernel="rbf",
        gamma=2.0,
        n_bits=3,
        base=2.0,
        solver=solver,
    )
    clf.fit(X_train, y_train)

    train_acc = clf.score(X_train, y_train)
    test_acc = clf.score(X_test, y_test)
    print(f"# support vectors: {clf.support_.size} / {X_train.shape[0]}")
    print(f"intercept (b)    : {clf.intercept_:+.4f}")
    print(f"train accuracy   : {train_acc:.3f}")
    print(f"test  accuracy   : {test_acc:.3f}")


if __name__ == "__main__":
    main()
