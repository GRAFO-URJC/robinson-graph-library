"""Descriptive features of dissimilarity instances."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

from .instance import RobinsonInstance
from .validation import is_robinson, seriation_errors


def similarity_connected(matrix: np.ndarray) -> bool:
    """Whether the graph joining the pairs with ``d(i, j) < max(d)`` is connected.

    Equivalently, whether the similarity ``S = max(d) - d`` is irreducible. It is not connected
    exactly when the elements can be split into two groups whose cross dissimilarities all equal
    the maximum (e.g. an ultrametric space whose last merge attains the largest value). For a
    Robinsonian ``d`` this is the condition under which spectral seriation is guaranteed to have
    a monotone Fiedler vector (Atkins, Boman and Hendrickson, 1998).
    """
    from scipy.sparse.csgraph import connected_components

    m = np.asarray(matrix, dtype=float)
    n = m.shape[0]
    if n <= 1:
        return True
    adj = m < m[~np.eye(n, dtype=bool)].max()
    np.fill_diagonal(adj, False)
    return connected_components(adj, directed=False, return_labels=False) == 1


def similarity_connectivity(matrix: np.ndarray) -> float:
    """Normalized algebraic connectivity ``mu_2 / (n max S)`` of the similarity ``S = max(d) - d``.

    ``mu_2`` is the second smallest eigenvalue of the Laplacian of ``S``. The value is 0 when the
    similarity graph is disconnected (see :func:`similarity_connected`), 1 when all dissimilarities
    are equal, and small when the elements form groups that are only weakly linked.
    """
    m = np.asarray(matrix, dtype=float)
    n = m.shape[0]
    if n <= 1:
        return 1.0
    off = m[~np.eye(n, dtype=bool)]
    s = off.max() - m
    np.fill_diagonal(s, 0.0)
    s_max = off.max() - off.min()
    if s_max <= 0:
        return 1.0
    lap = np.diag(s.sum(axis=1)) - s
    mu2 = np.linalg.eigvalsh(lap)[1]
    return float(max(mu2, 0.0) / (n * s_max))


def describe(
    instance: Union[RobinsonInstance, np.ndarray],
    order: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Summary statistics of an instance.

    Args:
        instance: A :class:`RobinsonInstance` or a dissimilarity matrix.
        order: Ordering to evaluate. Defaults to the planted order when available.

    Returns:
        Dictionary with the size, weight statistics, the fraction of tied pairs, the connectivity
        of the similarity graph (see :func:`similarity_connectivity`) and, when an ordering is
        available, whether it is Robinsonian and its seriation errors.
    """
    if isinstance(instance, RobinsonInstance):
        matrix = instance.matrix
        if order is None:
            order = instance.planted_order
    else:
        matrix = np.asarray(instance)
    n = matrix.shape[0]
    values = matrix[np.triu_indices(n, k=1)]
    n_pairs = values.size
    distinct = np.unique(values).size if n_pairs else 0
    info: Dict[str, Any] = {
        "n": n,
        "n_pairs": int(n_pairs),
        "w_min": values.min().item() if n_pairs else None,
        "w_max": values.max().item() if n_pairs else None,
        "w_mean": float(values.mean()) if n_pairs else None,
        "w_std": float(values.std()) if n_pairs else None,
        "n_distinct": int(distinct),
        # Fraction of pairs whose value is shared with some other pair.
        "tie_fraction": float(1.0 - distinct / n_pairs) if n_pairs else 0.0,
        "similarity_connected": similarity_connected(matrix),
        "connectivity": similarity_connectivity(matrix),
    }
    if order is not None:
        errors = seriation_errors(matrix, order)
        info.update(
            {
                "order_is_robinson": is_robinson(matrix, order),
                "total_errors": int(errors.sum()),
                "max_vertex_errors": int(errors.max()) if n else 0,
                "vertices_with_errors": int(np.count_nonzero(errors)),
            }
        )
    return info
