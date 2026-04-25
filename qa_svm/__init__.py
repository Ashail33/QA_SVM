"""Quantum Annealing engine for Support Vector Machines."""

from qa_svm.classifier import QASVC
from qa_svm.regressor import QASVR
from qa_svm.clusterer import QASVClustering
from qa_svm.solver import AnnealerSolver
from qa_svm.encoding import BinaryEncoder
from qa_svm.kernels import compute_kernel

__all__ = [
    "QASVC",
    "QASVR",
    "QASVClustering",
    "AnnealerSolver",
    "BinaryEncoder",
    "compute_kernel",
]

__version__ = "0.1.0"
