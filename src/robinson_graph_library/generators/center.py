"""Center-based Robinson spaces.

For a pair ``i < j`` of a Robinson space ordered as ``0, 1, ..., n-1``:

* the **left center** ``c(i, j)`` is the last element of ``[i, j]`` that is strictly closer to
  ``i`` than to ``j``;
* the **right center** ``r(i, j)`` is the first element of ``[i, j]`` that is strictly closer to
  ``j`` than to ``i``.

Elements strictly between both centers are equidistant from ``i`` and ``j``. The generator
samples a matrix of centers and then solves a linear feasibility problem for distances that
realize it. In *strict* mode ``r(i, j) = c(i, j) + 1`` for every pair, so no element is
equidistant from the endpoints of any pair. In *general* mode equidistant elements are allowed.

The sampled center matrix satisfies the necessary monotonicity conditions
``c(i, j-1) <= c(i, j) <= c(i+1, j)`` (and likewise for right centers), but these are not
sufficient, so the linear program may be infeasible. The generator then samples a new center
matrix (rejection sampling). The acceptance rate drops quickly with ``n``: in practice strict
mode is usable up to ``n ~ 30`` and general mode up to ``n ~ 10``.
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .._utils import enforce_robinson, symmetrize_upper

#: Sizes above which rejection sampling becomes impractically slow (empirical).
PRACTICAL_MAX_N = {"strict": 30, "general": 10}


def sample_centers(n: int, rng: np.random.Generator, strict: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Sample left and right center matrices.

    Returns:
        ``(left, right)`` integer arrays where ``left[i, j]`` and ``right[i, j]`` are the centers
        of the pair ``i < j`` (entries with ``i >= j`` are unused).
    """
    left = np.zeros((n, n), dtype=np.int64)
    right = np.zeros((n, n), dtype=np.int64)
    for i in range(n - 1):
        left[i, i + 1] = i
        right[i, i + 1] = i + 1
    for gap in range(2, n):
        for i in range(n - gap):
            j = i + gap
            lo, hi = sorted((left[i, j - 1], left[i + 1, j]))
            left[i, j] = rng.integers(lo, hi + 1)
            if strict:
                right[i, j] = left[i, j] + 1
            else:
                lo = max(right[i, j - 1], left[i, j] + 1)
                hi = right[i + 1, j]
                right[i, j] = hi if lo > hi else rng.integers(lo, hi + 1)
    return left, right


def solve_center_lp(left: np.ndarray, right: np.ndarray) -> Optional[np.ndarray]:
    """Find distances realizing the given centers, or ``None`` if the LP is infeasible.

    Variables are ``d(i, j) >= 0`` for ``i < j``. Constraints, for every pair ``i < j`` with
    ``c = left[i, j]`` and ``r = right[i, j]``:

    * Robinson: ``d(i, j-1) <= d(i, j)`` and ``d(i+1, j) <= d(i, j)``;
    * left center: ``d(i, c) <= d(c, j) - 1`` and ``d(c+1, j) <= d(i, c+1)``;
    * right center: ``d(r, j) <= d(i, r) - 1`` and ``d(i, r-1) <= d(r-1, j)``.

    The constant 1 only fixes the scale (all other constraints are homogeneous). The LP has no
    objective: any feasible point returned by the solver is accepted.
    """
    n = left.shape[0]
    index = -np.ones((n, n), dtype=np.int64)
    iu, ju = np.triu_indices(n, k=1)
    index[iu, ju] = np.arange(iu.size)
    index[ju, iu] = index[iu, ju]

    rows, cols, vals, rhs = [], [], [], []

    def add(terms, bound):
        r = len(rhs)
        nonzero = False
        for (a, b), coef in terms:
            if a != b:  # d(a, a) = 0 contributes nothing
                rows.append(r)
                cols.append(index[a, b])
                vals.append(coef)
                nonzero = True
        if nonzero:
            rhs.append(bound)

    for i, j in zip(iu, ju):
        if j - 1 > i:
            add((((i, j - 1), 1.0), ((i, j), -1.0)), 0.0)
        if i + 1 < j:
            add((((i + 1, j), 1.0), ((i, j), -1.0)), 0.0)
        c, r = left[i, j], right[i, j]
        add((((i, c), 1.0), ((c, j), -1.0)), -1.0)
        add((((c + 1, j), 1.0), ((i, c + 1), -1.0)), 0.0)
        add((((r, j), 1.0), ((i, r), -1.0)), -1.0)
        add((((i, r - 1), 1.0), ((r - 1, j), -1.0)), 0.0)

    a_ub = coo_matrix((vals, (rows, cols)), shape=(len(rhs), iu.size)).tocsr()
    result = linprog(
        c=np.zeros(iu.size), A_ub=a_ub, b_ub=np.asarray(rhs), bounds=(0, None), method="highs"
    )
    if result.status != 0:
        return None
    upper = np.zeros((n, n))
    upper[iu, ju] = result.x
    return symmetrize_upper(upper)


def center_dissimilarity(
    n: int,
    rng: np.random.Generator,
    strict: bool = True,
    max_tries: int = 100_000,
) -> np.ndarray:
    """Raw center-based dissimilarity, Robinsonian in the identity order.

    Args:
        n: Number of elements.
        rng: Random generator.
        strict: Strict mode (no equidistant elements) if ``True``, general mode otherwise.
        max_tries: Maximum number of sampled center matrices before giving up.

    Raises:
        RuntimeError: If no feasible center matrix is found within ``max_tries`` attempts.
    """
    mode = "strict" if strict else "general"
    if n > PRACTICAL_MAX_N[mode]:
        warnings.warn(
            f"center generator in {mode} mode is impractically slow for n > {PRACTICAL_MAX_N[mode]} "
            f"(requested n={n}).",
            RuntimeWarning,
            stacklevel=3,
        )
    if n < 2:
        return np.zeros((n, n))
    for _ in range(max_tries):
        left, right = sample_centers(n, rng, strict)
        d = solve_center_lp(left, right)
        if d is not None:
            # Absorb solver tolerances so that the result is exactly Robinsonian.
            return enforce_robinson(np.maximum(d, 0.0))
    raise RuntimeError(f"No feasible center matrix found for n={n} ({mode}) after {max_tries} tries.")
