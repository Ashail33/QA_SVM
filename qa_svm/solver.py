"""Annealer interface for QA-SVM.

Wraps a sampler so the rest of the library never depends directly on a
particular backend. The default uses ``neal.SimulatedAnnealingSampler`` so
QA-SVM can be exercised end-to-end without a quantum computer; pass a real
``dwave-system`` sampler (``DWaveSampler`` wrapped in ``EmbeddingComposite``)
to run on the QPU.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import dimod


class AnnealerSolver:
    """Submit QUBOs to a dimod-compatible sampler.

    Parameters
    ----------
    sampler : dimod.Sampler, optional
        Any sampler that accepts ``sample_qubo``. Defaults to
        ``neal.SimulatedAnnealingSampler``.
    num_reads : int
        How many independent anneals to draw per QUBO.
    sampler_kwargs : Mapping, optional
        Extra keyword arguments forwarded to ``sample_qubo``.
    seed : int, optional
        Random seed for the simulated annealer (ignored on real QPUs).
    """

    def __init__(
        self,
        sampler: dimod.Sampler | None = None,
        *,
        num_reads: int = 100,
        sampler_kwargs: Mapping[str, Any] | None = None,
        seed: int | None = None,
    ):
        if sampler is None:
            from neal import SimulatedAnnealingSampler

            sampler = SimulatedAnnealingSampler()

        self.sampler = sampler
        self.num_reads = int(num_reads)
        self.sampler_kwargs = dict(sampler_kwargs or {})
        self.seed = seed

    def solve(self, Q: np.ndarray, *, average_top: int = 1) -> np.ndarray:
        """Solve a QUBO and return a bit vector.

        Parameters
        ----------
        Q : (n, n) ndarray
            Symmetric QUBO matrix. The objective is ``x.T @ Q @ x``.
        average_top : int
            Average the bits across the ``average_top`` lowest-energy samples.
            Bits are then thresholded at 0.5. Averaging multiple anneals is
            the standard trick used to denoise QPU output.

        Returns
        -------
        bits : (n,) ndarray of {0,1}
        """
        Q = np.asarray(Q, dtype=float)
        if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
            raise ValueError("Q must be a square 2D array")

        Q_dict: dict[tuple[int, int], float] = {}
        n = Q.shape[0]
        for i in range(n):
            if Q[i, i] != 0.0:
                Q_dict[(i, i)] = float(Q[i, i])
            for j in range(i + 1, n):
                w = Q[i, j] + Q[j, i]
                if w != 0.0:
                    Q_dict[(i, j)] = float(w)

        kwargs = dict(self.sampler_kwargs)
        kwargs.setdefault("num_reads", self.num_reads)
        if self.seed is not None and "seed" not in kwargs:
            try:
                sampleset = self.sampler.sample_qubo(Q_dict, seed=self.seed, **kwargs)
            except TypeError:
                sampleset = self.sampler.sample_qubo(Q_dict, **kwargs)
        else:
            sampleset = self.sampler.sample_qubo(Q_dict, **kwargs)

        sampleset = sampleset.aggregate()
        ordered = sampleset.record[np.argsort(sampleset.record.energy)]
        top = ordered[: max(1, average_top)]

        avg = np.zeros(n, dtype=float)
        weight = 0.0
        for record in top:
            sample = record.sample
            occ = float(record.num_occurrences)
            avg += sample.astype(float) * occ
            weight += occ

        avg /= max(weight, 1.0)
        return (avg >= 0.5).astype(int)
