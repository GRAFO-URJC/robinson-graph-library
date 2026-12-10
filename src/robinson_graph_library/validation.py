"""Robinson property checks and seriation-error evaluation.

An ordering ``pi`` of the vertices is given as a sequence of vertex labels, from the first to the
last position. A *seriation error* is a triplet ``(x, y, w)`` such that ``y`` lies strictly
between ``x`` and ``w`` in ``pi`` and ``d(x, y) > d(x, w)``. The error is attributed to the
reference vertex ``x``. A matrix is Robinsonian in ``pi`` if and only if ``pi`` has no errors.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ._utils import check_order


def _reordered(matrix: np.ndarray, order: Optional[Sequence[int]]) -> np.ndarray:
    matrix = np.asarray(matrix)
    order = check_order(order, matrix.shape[0])
    return matrix[np.ix_(order, order)]


def is_robinson(matrix: np.ndarray, order: Optional[Sequence[int]] = None, tol: float = 0.0) -> bool:
    """Return ``True`` if ``matrix`` is Robinsonian when its vertices are arranged as ``order``.

    Uses the local characterization: for every ``i < j``,
    ``d(i, j) >= d(i, j-1)`` and ``d(i, j) >= d(i+1, j)`` in the reordered matrix.

    Args:
        matrix: Symmetric dissimilarity matrix.
        order: Vertex labels from first to last position. Identity if ``None``.
        tol: Absolute tolerance for floating-point matrices.
    """
    p = _reordered(matrix, order).astype(float)
    n = p.shape[0]
    if n < 3:
        return True
    # Row increments d(i, j) - d(i, j-1) for j-1 >= i, i.e. moving right of the diagonal.
    row_steps = p[:, 1:] - p[:, :-1]
    row_mask = np.triu(np.ones((n, n - 1), dtype=bool))
    # Column increments d(i, j) - d(i+1, j) for j >= i+1, i.e. moving up from the diagonal.
    col_steps = p[:-1, :] - p[1:, :]
    col_mask = np.triu(np.ones((n - 1, n), dtype=bool), k=1)
    return bool(np.all(row_steps[row_mask] >= -tol) and np.all(col_steps[col_mask] >= -tol))


def seriation_errors(matrix: np.ndarray, order: Optional[Sequence[int]] = None) -> np.ndarray:
    """Number of seriation errors of each vertex under ``order``.

    Returns:
        Array of length ``n`` where entry ``v`` is the number of errors whose reference vertex is
        the vertex with label ``v``.
    """
    matrix = np.asarray(matrix)
    n = matrix.shape[0]
    order = check_order(order, n)
    p = matrix[np.ix_(order, order)]
    per_position = np.zeros(n, dtype=np.int64)
    for i in range(n):
        for side in (p[i, i + 1:], p[i, :i][::-1]):
            if side.size < 2:
                continue
            # side[k] is the dissimilarity to the k-th vertex away from position i.
            closer_larger = side[:, None] > side[None, :]
            per_position[i] += int(np.count_nonzero(np.triu(closer_larger, k=1)))
    errors = np.zeros(n, dtype=np.int64)
    errors[order] = per_position
    return errors


def total_errors(matrix: np.ndarray, order: Optional[Sequence[int]] = None) -> int:
    """Total number of seriation errors of ``order`` (the weighted MinSA objective)."""
    return int(seriation_errors(matrix, order).sum())


def max_vertex_errors(matrix: np.ndarray, order: Optional[Sequence[int]] = None) -> int:
    """Largest number of seriation errors attributed to a single vertex."""
    errors = seriation_errors(matrix, order)
    return int(errors.max()) if errors.size else 0


def vertices_with_errors(matrix: np.ndarray, order: Optional[Sequence[int]] = None) -> int:
    """Number of vertices with at least one seriation error."""
    return int(np.count_nonzero(seriation_errors(matrix, order)))
