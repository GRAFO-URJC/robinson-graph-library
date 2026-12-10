"""Linear Robinson spaces: distances between random points on the real line."""

from __future__ import annotations

import numpy as np


def linear_dissimilarity(n: int, rng: np.random.Generator) -> np.ndarray:
    """Raw dissimilarity of ``n`` points sampled uniformly in ``[0, 1]`` and sorted.

    ``d(i, j) = |x_i - x_j|``. The matrix is Robinsonian in the identity order.
    """
    x = np.sort(rng.uniform(0.0, 1.0, size=n))
    return np.abs(x[:, None] - x[None, :])
