"""Ultrametric Robinson spaces built by merging adjacent clusters."""

from __future__ import annotations

import numpy as np


def ultrametric_dissimilarity(n: int, rng: np.random.Generator) -> np.ndarray:
    """Raw ultrametric dissimilarity obtained by agglomerative merging of adjacent clusters.

    Starts from the singletons ``{0}, {1}, ..., {n-1}`` in this order and ``n - 1`` merge heights
    sampled uniformly in ``[0, 1]`` and sorted increasingly. At step ``k`` two consecutive
    clusters are chosen uniformly at random and merged, and every pair formed by one element of
    each cluster receives dissimilarity ``h_k``. Because clusters stay contiguous and heights
    are non-decreasing, the result is an ultrametric that is Robinsonian in the identity order.
    """
    d = np.zeros((n, n), dtype=float)
    if n < 2:
        return d
    heights = np.sort(rng.uniform(0.0, 1.0, size=n - 1))
    # Clusters are contiguous intervals [start, end) kept in left-to-right order.
    bounds = [(i, i + 1) for i in range(n)]
    for h in heights:
        k = int(rng.integers(len(bounds) - 1))
        (a0, a1), (b0, b1) = bounds[k], bounds[k + 1]
        d[a0:a1, b0:b1] = h
        d[b0:b1, a0:a1] = h
        bounds[k:k + 2] = [(a0, b1)]
    return d
