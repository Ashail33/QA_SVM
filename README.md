# QA-SVM: Quantum Annealing Support Vector Machines

A Python library that recasts the Support Vector Machine optimization problem
as a **Quadratic Unconstrained Binary Optimization (QUBO)** so it can be solved
by a quantum annealer (D-Wave) or classical simulated annealing.

The same QA core powers three estimators:

| Task           | Estimator             | Underlying QP                        |
|----------------|-----------------------|--------------------------------------|
| Classification | `QASVC`               | Soft-margin C-SVM dual               |
| Regression     | `QASVR`               | ε-insensitive SVR dual               |
| Clustering     | `QASVClustering`      | Kernel one-class SVM (support-cluster)|

All three problems share the same structure:

> minimize a quadratic form in continuous Lagrange multipliers, subject to box
> and equality constraints.

QA-SVM:

1. Discretizes each multiplier `αᵢ ∈ [0, C]` into a fixed-precision base-`B`
   binary expansion `αᵢ = Σₖ Bᵏ aᵢ,ₖ`, with `aᵢ,ₖ ∈ {0,1}`.
2. Folds the equality constraint into the objective via a quadratic penalty.
3. Hands the resulting QUBO to a sampler (`neal.SimulatedAnnealingSampler`
   by default, or `dwave-system` for the real QPU).
4. Decodes the lowest-energy sample(s) back into multipliers and a bias `b`.

## Install

```bash
pip install -r requirements.txt
pip install -e .
```

The default solver only needs `dimod` and `dwave-neal` (pure Python, no
hardware required). Install `dwave-system` to run on a real D-Wave QPU.

## Quick start

```python
from qa_svm import QASVC
from sklearn.datasets import make_moons

X, y = make_moons(n_samples=40, noise=0.15, random_state=0)
clf = QASVC(C=3.0, kernel="rbf", gamma=1.0, n_bits=3, base=2)
clf.fit(X, y)
print(clf.score(X, y))
```

See `examples/` for regression and clustering demos.

## Math reference

For C-SVM the dual is

    min_α  ½ ΣᵢⱼαᵢαⱼyᵢyⱼK(xᵢ,xⱼ) − Σᵢαᵢ
    s.t.   0 ≤ αᵢ ≤ C,  Σᵢαᵢyᵢ = 0

Substituting `αᵢ = Σₖ Bᵏ aᵢ,ₖ` and adding the penalty `ξ(Σᵢαᵢyᵢ)²` gives a
QUBO whose binary variables index `(i, k)`. The same recipe — with sign-encoded
multipliers for SVR and a different equality constraint for one-class SVM —
covers the other two tasks.
