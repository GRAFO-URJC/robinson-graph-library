"""Generators of Robinson spaces with a planted ordering.

Every generator works in two stages:

1. a *raw* function builds a real-valued dissimilarity matrix that is Robinsonian in the identity
   order (:func:`linear_dissimilarity`, :func:`ultrametric_dissimilarity`,
   :func:`center_dissimilarity`, :func:`merge_dissimilarities`, :func:`interpolate_dissimilarities`);
2. :func:`generate` rescales it to an integer weight range, hides the planted order by a random
   relabelling of the vertices and returns a :class:`~robinson_graph_library.RobinsonInstance`.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from .._utils import SeedLike, as_rng, check_weight_range, relabel, to_weight_range
from ..instance import RobinsonInstance
from ..validation import is_robinson
from .center import PRACTICAL_MAX_N, center_dissimilarity, sample_centers, solve_center_lp
from .interpolate import interpolate_dissimilarities
from .linear import linear_dissimilarity
from .merge import merge_dissimilarities
from .ultrametric import ultrametric_dissimilarity

#: Base generators that can also be used as blocks of a merge.
BASE_KINDS = ("linear", "ultrametric", "center-strict", "center-general")
#: Merge generators: ``merge`` fills the cross block with new values only, ``merge-ties`` also
#: reuses existing values (see :func:`merge_dissimilarities`).
MERGE_KINDS = ("merge", "merge-ties")
#: All generator names accepted by :func:`generate`.
KINDS = BASE_KINDS + MERGE_KINDS
#: Default ``tie_prob`` of each merge generator.
DEFAULT_TIE_PROB = {"merge": 0.0, "merge-ties": 0.5}

_ALIASES = {"center": "center-strict"}


def canonical_kind(kind: str) -> str:
    """Normalize a generator name (e.g. ``"center"`` -> ``"center-strict"``)."""
    kind = _ALIASES.get(kind, kind)
    if kind not in KINDS:
        raise ValueError(f"Unknown generator {kind!r}; expected one of {KINDS}")
    return kind


def max_practical_size(kind: str) -> Optional[int]:
    """Largest size for which ``kind`` is practical, or ``None`` if unbounded."""
    kind = canonical_kind(kind)
    if kind == "center-strict":
        return PRACTICAL_MAX_N["strict"]
    if kind == "center-general":
        return PRACTICAL_MAX_N["general"]
    return None


def raw_dissimilarity(kind: str, n: int, rng: np.random.Generator, **params: Any) -> np.ndarray:
    """Raw real-valued dissimilarity of generator ``kind``, Robinsonian in the identity order.

    Params by generator:
        * ``center-strict`` / ``center-general``: ``max_tries``.
        * ``merge`` / ``merge-ties``: ``left``, ``right`` (base generator names, default
          ``"linear"``), ``left_size`` (default ``n // 2``), ``left_params``, ``right_params``,
          ``gap``, ``tie_prob`` (default 0 for ``merge`` and 0.5 for ``merge-ties``) and
          ``cross_scale`` (default 1; smaller values link the two blocks more weakly).
    """
    kind = canonical_kind(kind)
    if n < 1:
        raise ValueError("n must be positive")
    if kind == "linear":
        _no_params(kind, params)
        return linear_dissimilarity(n, rng)
    if kind == "ultrametric":
        _no_params(kind, params)
        return ultrametric_dissimilarity(n, rng)
    if kind in ("center-strict", "center-general"):
        _no_params(kind, params, allowed=("max_tries",))
        return center_dissimilarity(n, rng, strict=(kind == "center-strict"), **params)
    # merge / merge-ties
    _no_params(kind, params,
               allowed=("left", "right", "left_size", "left_params", "right_params", "gap", "tie_prob",
                        "cross_scale"))
    if n < 2:
        raise ValueError(f"{kind} requires n >= 2")
    left = canonical_kind(params.get("left", "linear"))
    right = canonical_kind(params.get("right", "linear"))
    if left in MERGE_KINDS or right in MERGE_KINDS:
        raise ValueError("merge blocks must be base generators")
    n_left = int(params.get("left_size") or n // 2)
    if not 1 <= n_left <= n - 1:
        raise ValueError(f"left_size must be in [1, {n - 1}], got {n_left}")
    first = raw_dissimilarity(left, n_left, rng, **params.get("left_params", {}))
    second = raw_dissimilarity(right, n - n_left, rng, **params.get("right_params", {}))
    return merge_dissimilarities(first, second, rng, gap=params.get("gap", (0.01, 0.05)),
                                 tie_prob=params.get("tie_prob", DEFAULT_TIE_PROB[kind]),
                                 cross_scale=params.get("cross_scale", 1.0))


def generate(
    kind: str,
    n: int,
    *,
    weight_range: Sequence[int] = (1, 100),
    seed: SeedLike = None,
    shuffle: bool = True,
    name: Optional[str] = None,
    **params: Any,
) -> RobinsonInstance:
    """Generate a Robinson instance.

    Args:
        kind: One of :data:`KINDS` (``"linear"``, ``"ultrametric"``, ``"center-strict"``,
            ``"center-general"``, ``"merge"``, ``"merge-ties"``).
        n: Number of vertices.
        weight_range: Integer range ``(w_min, w_max)`` of the off-diagonal dissimilarities. Raw
            values ``d`` are mapped to ``round(w_min + d / max(d) * (w_max - w_min))``.
        seed: Seed (int, ``SeedSequence`` or ``Generator``) for reproducibility.
        shuffle: Hide the planted order by a random relabelling of the vertices.
        name: Optional instance name.
        **params: Generator-specific parameters, see :func:`raw_dissimilarity`.

    Returns:
        A :class:`RobinsonInstance` whose ``planted_order`` has zero seriation errors.
    """
    kind = canonical_kind(kind)
    w_min, w_max = check_weight_range(weight_range)
    rng = as_rng(seed)
    weights = to_weight_range(raw_dissimilarity(kind, n, rng, **params), (w_min, w_max))
    if not is_robinson(weights):
        raise RuntimeError(f"internal error: {kind} generator produced a non-Robinson matrix")
    permutation = rng.permutation(n) if shuffle else np.arange(n)
    metadata: Dict[str, Any] = {
        "generator": kind,
        "n": n,
        "weight_range": [w_min, w_max],
        "params": _jsonable(params),
        "seed": seed if isinstance(seed, int) else None,
        "shuffled": shuffle,
        "library_version": __version__,
    }
    return RobinsonInstance(relabel(weights, permutation), permutation, name=name, metadata=metadata)


def linear(n: int, **kwargs: Any) -> RobinsonInstance:
    """Shortcut for ``generate("linear", n, ...)``."""
    return generate("linear", n, **kwargs)


def ultrametric(n: int, **kwargs: Any) -> RobinsonInstance:
    """Shortcut for ``generate("ultrametric", n, ...)``."""
    return generate("ultrametric", n, **kwargs)


def center(n: int, strict: bool = True, **kwargs: Any) -> RobinsonInstance:
    """Shortcut for ``generate("center-strict" | "center-general", n, ...)``."""
    return generate("center-strict" if strict else "center-general", n, **kwargs)


def merge(n: int, left: str = "linear", right: str = "linear", ties: bool = False,
          **kwargs: Any) -> RobinsonInstance:
    """Shortcut for ``generate("merge" | "merge-ties", n, left=..., right=..., ...)``."""
    return generate("merge-ties" if ties else "merge", n, left=left, right=right, **kwargs)


def interpolate(
    n: int,
    lam: float,
    first: str = "linear",
    second: str = "ultrametric",
    *,
    weight_range: Sequence[int] = (1, 100),
    seed: SeedLike = None,
    shuffle: bool = True,
    name: Optional[str] = None,
    first_params: Optional[Dict[str, Any]] = None,
    second_params: Optional[Dict[str, Any]] = None,
) -> RobinsonInstance:
    """Instance of the interpolation ``(1 - lam) * d_first + lam * d_second`` of two generators.

    Both raw dissimilarities are drawn in the identity order (``first`` before ``second``), so
    instances generated with the same seed and different ``lam`` share both spaces and their
    labels, and differ only in ``lam``. See :func:`interpolate_dissimilarities`.

    Args:
        n: Number of vertices.
        lam: Weight ``lambda`` in ``[0, 1]`` of the second space.
        first, second: Generators (any of :data:`KINDS`) of the spaces for ``lam = 0`` and ``1``.
        weight_range, seed, shuffle, name: As in :func:`generate`.
        first_params, second_params: Parameters of each generator, see :func:`raw_dissimilarity`.
    """
    first, second = canonical_kind(first), canonical_kind(second)
    w_min, w_max = check_weight_range(weight_range)
    rng = as_rng(seed)
    a = raw_dissimilarity(first, n, rng, **(first_params or {}))
    b = raw_dissimilarity(second, n, rng, **(second_params or {}))
    weights = to_weight_range(interpolate_dissimilarities(a, b, lam), (w_min, w_max))
    if not is_robinson(weights):
        raise RuntimeError("internal error: interpolation produced a non-Robinson matrix")
    permutation = rng.permutation(n) if shuffle else np.arange(n)
    metadata: Dict[str, Any] = {
        "generator": "interpolation",
        "n": n,
        "weight_range": [w_min, w_max],
        "params": _jsonable({"lambda": lam, "first": first, "second": second,
                             "first_params": first_params or {}, "second_params": second_params or {}}),
        "seed": seed if isinstance(seed, int) else None,
        "shuffled": shuffle,
        "library_version": __version__,
    }
    return RobinsonInstance(relabel(weights, permutation), permutation, name=name, metadata=metadata)


def _no_params(kind: str, params: Dict[str, Any], allowed: Tuple[str, ...] = ()) -> None:
    unknown = set(params) - set(allowed)
    if unknown:
        raise TypeError(f"Unexpected parameters for {kind!r}: {sorted(unknown)}")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


__all__ = [
    "BASE_KINDS",
    "MERGE_KINDS",
    "KINDS",
    "DEFAULT_TIE_PROB",
    "canonical_kind",
    "max_practical_size",
    "raw_dissimilarity",
    "generate",
    "linear",
    "ultrametric",
    "center",
    "merge",
    "interpolate",
    "interpolate_dissimilarities",
    "linear_dissimilarity",
    "ultrametric_dissimilarity",
    "center_dissimilarity",
    "sample_centers",
    "solve_center_lp",
    "merge_dissimilarities",
]
