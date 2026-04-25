"""Binary encoding for continuous Lagrange multipliers.

Each multiplier alpha_i in [0, alpha_max] is approximated by

    alpha_i = sum_{k=0}^{K-1} c_k * a_{i,k},   a_{i,k} in {0, 1}

where the coefficients c_k determine the resolution. With base-B encoding,
c_k = B^k and the maximum representable value is sum_k B^k = (B^K - 1)/(B - 1).
The user can rescale this range to match the desired upper bound C.
"""

from __future__ import annotations

import numpy as np


class BinaryEncoder:
    """Encode continuous values in [0, max_value] as K binary digits in base B.

    Parameters
    ----------
    n_bits : int
        Number of binary digits per multiplier (K).
    base : float
        Encoding base B. base=2 gives a standard binary expansion;
        smaller bases give a finer resolution near zero.
    max_value : float
        Maximum value the encoder should be able to represent. Coefficients
        are rescaled so that all-ones encodes exactly this value.
    """

    def __init__(self, n_bits: int = 3, base: float = 2.0, max_value: float = 1.0):
        if n_bits < 1:
            raise ValueError("n_bits must be >= 1")
        if base <= 0:
            raise ValueError("base must be > 0")
        if max_value <= 0:
            raise ValueError("max_value must be > 0")

        self.n_bits = int(n_bits)
        self.base = float(base)
        self.max_value = float(max_value)

        raw = np.array([self.base**k for k in range(self.n_bits)], dtype=float)
        self.coeffs = raw * (self.max_value / raw.sum())

    def decode(self, bits: np.ndarray) -> np.ndarray:
        """Decode an (n_samples, n_bits) bit array into continuous values."""
        bits = np.asarray(bits, dtype=float)
        if bits.ndim == 1:
            return float(np.dot(bits, self.coeffs))
        return bits @ self.coeffs

    def expand(self, x: np.ndarray) -> np.ndarray:
        """Expand a value array (n,) to a coefficient grid (n, n_bits).

        Useful for computing terms like x_i * c_k that show up in QUBO assembly.
        """
        x = np.asarray(x, dtype=float).reshape(-1, 1)
        return x * self.coeffs[None, :]
