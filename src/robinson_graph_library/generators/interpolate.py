"""Interpolation operator: move continuously from one Robinson space to another."""

from __future__ import annotations

import numpy as np

from .._utils import check_square_symmetric, scale_to_unit
from ..validation import is_robinson


def interpolate_dissimilarities(first: np.ndarray, second: np.ndarray, lam: float) -> np.ndarray:
    """Convex combination ``(1 - lam) * first + lam * second`` of two Robinson matrices.

    Both inputs must be Robinsonian in the identity order and have the same size. They are first
    scaled so that their largest entry is 1. The Robinson inequalities are linear and homogeneous,
    so every nonnegative combination of matrices that satisfy them in the same order also
    satisfies them: the result is Robinsonian in the identity order for every ``lam`` in
    ``[0, 1]``. With ``first`` a linear space, increasing ``lam`` moves the instance away from
    the line while keeping its planted order.

    Args:
        first: Robinson matrix obtained for ``lam = 0``.
        second: Robinson matrix obtained for ``lam = 1``.
        lam: Weight ``lambda`` in ``[0, 1]`` of ``second``.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    a = scale_to_unit(check_square_symmetric(first, "first"))
    b = scale_to_unit(check_square_symmetric(second, "second"))
    if a.shape != b.shape:
        raise ValueError(f"first and second must have the same shape, got {a.shape} and {b.shape}")
    for name, block in (("first", a), ("second", b)):
        if not is_robinson(block, tol=1e-12):
            raise ValueError(f"{name} is not Robinsonian in the identity order")
    return (1.0 - lam) * a + lam * b
