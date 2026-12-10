"""Controlled perturbation of dissimilarity matrices."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ._utils import SeedLike, as_rng, check_square_symmetric
from ._version import __version__
from .instance import RobinsonInstance


def perturb_matrix(
    matrix: np.ndarray,
    density: float,
    magnitude: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Perturb a fraction of the off-diagonal pairs of an integer dissimilarity matrix.

    Exactly ``max(1, floor(density * n (n - 1) / 2))`` unordered pairs are chosen uniformly at random when
    ``density > 0``, so that a positive density always perturbs at least one pair, and none when ``density = 0``.
    For a chosen pair with weight ``w`` let ``V = max(1, floor(magnitude * w))``; an integer
    ``delta`` is drawn uniformly from ``{-V, ..., -1, 1, ..., V}`` and the new weight is
    ``w + delta``. For ``w >= 1`` (as in every generated instance) ``V <= w``, so the new weight is
    non-negative; a weight changes by at most ``magnitude * w`` except that it always changes by at
    least one unit, so a weight 1 may become 0. Off-diagonal zeros (``w = 0``), which the generators
    never produce, are handled by setting the new weight to ``max(0, w + delta)`` or, when this
    equals ``w`` (``delta < 0``), to ``w + |delta|``. Every chosen pair therefore changes.

    Args:
        matrix: Symmetric non-negative integer matrix with zero diagonal.
        density: Fraction of pairs to perturb, in ``[0, 1]``.
        magnitude: Maximum relative change of a perturbed weight, in ``[0, 1]``.
        rng: Random generator.

    Returns:
        ``(perturbed, pairs)`` where ``pairs`` is a ``k x 2`` array with the perturbed pairs
        ``(u, v)``, ``u < v``.
    """
    matrix = check_square_symmetric(matrix)
    if not np.issubdtype(matrix.dtype, np.integer):
        if not np.all(matrix == np.rint(matrix)):
            raise ValueError("perturbation expects integer weights")
        matrix = matrix.astype(np.int64)
    if not 0.0 <= density <= 1.0:
        raise ValueError(f"density must be in [0, 1], got {density}")
    if not 0.0 <= magnitude <= 1.0:
        raise ValueError(f"magnitude must be in [0, 1], got {magnitude}")

    n = matrix.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    k = int(np.floor(density * iu.size + 1e-9))
    if density > 0:
        k = max(1, k)  # a positive density always perturbs at least one pair (e.g. n = 10, density = 0.02)
    chosen = np.sort(rng.choice(iu.size, size=k, replace=False))
    u, v = iu[chosen], ju[chosen]

    out = matrix.copy()
    w = matrix[u, v]
    bound = np.maximum(1, np.floor(magnitude * w)).astype(np.int64)
    delta = rng.integers(1, bound + 1) * rng.choice((-1, 1), size=k)
    new = np.maximum(0, w + delta)
    unchanged = new == w
    new[unchanged] = w[unchanged] + np.abs(delta[unchanged])
    out[u, v] = new
    out[v, u] = new
    return out, np.column_stack((u, v))


def perturb(
    instance: RobinsonInstance,
    density: float,
    magnitude: float,
    *,
    seed: SeedLike = None,
    name: Optional[str] = None,
) -> RobinsonInstance:
    """Return a perturbed copy of ``instance`` (see :func:`perturb_matrix`).

    The planted order is kept, but after perturbation it is no longer guaranteed to be optimal
    nor to have zero errors. The perturbation parameters and the list of perturbed pairs are
    stored in ``metadata["perturbation"]``.
    """
    rng = as_rng(seed)
    matrix, pairs = perturb_matrix(instance.matrix, density, magnitude, rng)
    result = instance.copy()
    result.matrix = matrix
    result.name = name if name is not None else (f"{instance.name}_p" if instance.name else None)
    result.metadata["perturbation"] = {
        "density": density,
        "magnitude": magnitude,
        "n_perturbed": int(len(pairs)),
        "pairs": pairs.tolist(),
        "seed": seed if isinstance(seed, int) else None,
        "parent": instance.name,
        "library_version": __version__,
    }
    return result
