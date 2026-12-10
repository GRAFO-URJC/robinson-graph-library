"""Merging operator: combine two Robinson spaces into a single Robinson space."""

from __future__ import annotations

import bisect
from typing import Sequence

import numpy as np

from .._utils import check_square_symmetric, scale_to_unit
from ..validation import is_robinson


def merge_dissimilarities(
    first: np.ndarray,
    second: np.ndarray,
    rng: np.random.Generator,
    gap: Sequence[float] = (0.01, 0.05),
    tie_prob: float = 0.0,
    cross_scale: float = 1.0,
) -> np.ndarray:
    """Concatenate two Robinson matrices and fill the cross block.

    Both inputs must be Robinsonian in the identity order. They are first scaled so that their
    largest entry is 1 and placed as diagonal blocks (``first`` before ``second``). Cross-block
    entries are then filled diagonal by diagonal, starting next to the main diagonal. For a
    cell ``(i, j)`` the lower bound is ``L = max(d(i, j-1), d(i+1, j))``. Let ``v_0 < v_1 < ...``
    be the distinct values assigned so far, extended with ``max(v) + u`` where ``u`` is uniform
    in ``gap``. The cell receives the midpoint of an interval ``(v_k, v_{k+1})`` with
    ``v_k >= L`` chosen uniformly at random, so it is strictly larger than ``L``.

    With probability ``tie_prob`` the cell instead receives ``L`` itself (when ``L > 0``), so it
    ties with the larger of its two neighbours towards the diagonal and extends its plateau. With
    ``tie_prob = 0`` (the default) every cross-block value is new; larger values produce plateaus
    of tied values.

    Finally, ``cross_scale`` (``eta`` in ``[0, 1]``) pushes the cross block towards its largest
    value ``t``: every cross entry ``x`` becomes ``eta * x + (1 - eta) * t``. The map is
    increasing and never decreases an entry, so the result stays Robinsonian. ``eta = 1`` (the
    default) leaves the block unchanged; as ``eta`` decreases the two blocks become more weakly
    linked, and ``eta = 0`` makes all cross dissimilarities equal to the maximum, so the
    similarity graph ``max(d) - d`` is disconnected (see
    :func:`~robinson_graph_library.similarity_connected`).

    Since every entry satisfies ``d(i, j) >= max(d(i, j-1), d(i+1, j))``, the result is
    Robinsonian in the identity order.

    Args:
        first: Robinson matrix of the first block (``n1 x n1``).
        second: Robinson matrix of the second block (``n2 x n2``).
        rng: Random generator.
        gap: Range of the increment used to extend the value set beyond its maximum, relative to
            the unit scale of the blocks.
        tie_prob: Probability in ``[0, 1]`` that a cross-block cell takes its lower bound ``L``.
        cross_scale: Weight ``eta`` in ``[0, 1]`` of the original cross block (see above).
    """
    if not 0.0 <= tie_prob <= 1.0:
        raise ValueError(f"tie_prob must be in [0, 1], got {tie_prob}")
    if not 0.0 <= cross_scale <= 1.0:
        raise ValueError(f"cross_scale must be in [0, 1], got {cross_scale}")
    a = scale_to_unit(check_square_symmetric(first, "first"))
    b = scale_to_unit(check_square_symmetric(second, "second"))
    for name, block in (("first", a), ("second", b)):
        if not is_robinson(block, tol=1e-12):
            raise ValueError(f"{name} block is not Robinsonian in the identity order")
    n1, n2 = a.shape[0], b.shape[0]
    n = n1 + n2
    d = np.zeros((n, n))
    d[:n1, :n1] = a
    d[n1:, n1:] = b

    values = sorted(set(np.unique(a).tolist()) | set(np.unique(b).tolist()) | {0.0})
    gap_lo, gap_hi = float(gap[0]), float(gap[1])

    for offset in range(1, n):
        for i in range(max(0, n1 - offset), min(n1, n - offset)):
            j = i + offset  # i in the first block, j in the second
            lower = max(d[i, j - 1], d[i + 1, j])
            start = bisect.bisect_left(values, lower)
            # Draw only when ties are enabled, so that tie_prob = 0 reproduces the strict operator.
            # L = 0 is never copied: distinct elements keep a positive dissimilarity.
            if tie_prob > 0 and lower > 0 and rng.random() < tie_prob:
                d[i, j] = d[j, i] = lower
                continue
            candidates = values[start:] + [values[-1] + rng.uniform(gap_lo, gap_hi)]
            k = int(rng.integers(len(candidates) - 1))
            value = 0.5 * (candidates[k] + candidates[k + 1])
            d[i, j] = d[j, i] = value
            bisect.insort(values, value)
    if cross_scale < 1.0:
        cross = d[:n1, n1:]
        cross = cross_scale * cross + (1.0 - cross_scale) * cross.max()
        d[:n1, n1:] = cross
        d[n1:, :n1] = cross.T
    return d
