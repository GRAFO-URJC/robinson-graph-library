"""Internal helpers shared by generators, operators and I/O."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np

SeedLike = Union[None, int, np.random.SeedSequence, np.random.Generator]


def as_rng(seed: SeedLike = None) -> np.random.Generator:
    """Return a NumPy random generator from a seed, a SeedSequence or a Generator."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def check_weight_range(weight_range: Sequence[float]) -> Tuple[int, int]:
    """Validate an integer weight range ``(w_min, w_max)`` with ``0 <= w_min < w_max``."""
    if len(weight_range) != 2:
        raise ValueError(f"weight_range must have two values, got {weight_range!r}")
    w_min, w_max = int(weight_range[0]), int(weight_range[1])
    if w_min != weight_range[0] or w_max != weight_range[1]:
        raise ValueError(f"weight_range must contain integers, got {weight_range!r}")
    if w_min < 0 or w_min >= w_max:
        raise ValueError(f"weight_range must satisfy 0 <= w_min < w_max, got {weight_range!r}")
    return w_min, w_max


def check_square_symmetric(matrix: np.ndarray, name: str = "matrix") -> np.ndarray:
    """Validate that ``matrix`` is a square, symmetric, non-negative matrix with zero diagonal."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a square 2D array, got shape {matrix.shape}")
    if not np.allclose(matrix, matrix.T):
        raise ValueError(f"{name} must be symmetric")
    if np.any(np.diag(matrix) != 0):
        raise ValueError(f"{name} must have a zero diagonal")
    if np.any(matrix < 0):
        raise ValueError(f"{name} must be non-negative")
    return matrix


def symmetrize_upper(upper: np.ndarray) -> np.ndarray:
    """Build a symmetric matrix with zero diagonal from its strict upper triangle."""
    upper = np.triu(upper, k=1)
    return upper + upper.T


def enforce_robinson(matrix: np.ndarray) -> np.ndarray:
    """Smallest entrywise increase of ``matrix`` that is Robinsonian in the identity order.

    Each upper entry is replaced by ``max(d(i, j), d(i, j-1), d(i+1, j))``, processed so that
    both neighbours are final. Used only to absorb floating-point noise (e.g. LP tolerances);
    on a matrix that is already Robinsonian it is the identity.
    """
    d = np.array(matrix, dtype=float)
    n = d.shape[0]
    for j in range(1, n):
        for i in range(j - 1, -1, -1):
            best = d[i, j]
            if j - 1 > i:
                best = max(best, d[i, j - 1])
            if i + 1 < j:
                best = max(best, d[i + 1, j])
            d[i, j] = best
    return symmetrize_upper(d)


def scale_to_unit(matrix: np.ndarray) -> np.ndarray:
    """Divide a dissimilarity matrix by its maximum so that its largest entry is 1."""
    d = np.asarray(matrix, dtype=float)
    top = d.max() if d.size else 0.0
    if top <= 0:
        return np.zeros_like(d)
    return d / top


def to_weight_range(matrix: np.ndarray, weight_range: Sequence[int]) -> np.ndarray:
    """Map raw dissimilarities to integers in ``[w_min, w_max]``.

    Off-diagonal entries are transformed as ``w_min + d / max(d) * (w_max - w_min)`` and rounded
    to the nearest integer. The map is non-decreasing, so the Robinson property (with ties
    allowed) is preserved. The diagonal stays at zero.
    """
    w_min, w_max = check_weight_range(weight_range)
    unit = scale_to_unit(matrix)
    weights = np.rint(w_min + unit * (w_max - w_min)).astype(np.int64)
    np.fill_diagonal(weights, 0)
    return weights


def relabel(matrix: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    """Relabel vertices: the vertex at planted position ``p`` receives label ``permutation[p]``."""
    out = np.empty_like(matrix)
    out[np.ix_(permutation, permutation)] = matrix
    return out


def check_order(order: Optional[Sequence[int]], n: int) -> np.ndarray:
    """Validate that ``order`` is a permutation of ``0..n-1`` (identity if ``None``)."""
    if order is None:
        return np.arange(n)
    order = np.asarray(order, dtype=np.int64)
    if order.shape != (n,) or not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError(f"order must be a permutation of 0..{n - 1}")
    return order
