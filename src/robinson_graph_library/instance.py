"""The :class:`RobinsonInstance` container."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._utils import check_order, check_square_symmetric
from . import validation


@dataclass
class RobinsonInstance:
    """A dissimilarity graph together with the ordering planted by its generator.

    Attributes:
        matrix: Symmetric ``n x n`` dissimilarity matrix with zero diagonal (0-indexed labels).
        planted_order: Vertex labels from first to last position of the ordering planted by the
            generator. For an unperturbed instance it has zero seriation errors. ``None`` if the
            instance was not produced by a generator (e.g. real data).
        name: Optional identifier, used as file stem when saving.
        metadata: Free-form provenance information (generator, parameters, seed, version...).
    """

    matrix: np.ndarray
    planted_order: Optional[np.ndarray] = None
    name: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.matrix = check_square_symmetric(np.asarray(self.matrix))
        if self.planted_order is not None:
            self.planted_order = check_order(self.planted_order, self.n)

    @property
    def n(self) -> int:
        """Number of vertices."""
        return int(self.matrix.shape[0])

    @property
    def weight_range(self) -> Tuple[float, float]:
        """Smallest and largest off-diagonal dissimilarity."""
        if self.n < 2:
            return (0, 0)
        values = self.matrix[np.triu_indices(self.n, k=1)]
        return (values.min().item(), values.max().item())

    def edges(self, one_indexed: bool = True) -> List[Tuple[int, int, Any]]:
        """List of ``(u, v, d(u, v))`` for ``u < v``."""
        offset = 1 if one_indexed else 0
        iu, ju = np.triu_indices(self.n, k=1)
        return [(int(u) + offset, int(v) + offset, self.matrix[u, v].item()) for u, v in zip(iu, ju)]

    def ordered_matrix(self, order: Optional[Sequence[int]] = None) -> np.ndarray:
        """Matrix with rows and columns arranged by ``order`` (planted order if ``None``)."""
        order = self._resolve(order)
        return self.matrix[np.ix_(order, order)]

    def is_robinson(self, order: Optional[Sequence[int]] = None) -> bool:
        """Whether the matrix is Robinsonian in ``order`` (planted order if ``None``)."""
        return validation.is_robinson(self.matrix, self._resolve(order))

    def errors(self, order: Optional[Sequence[int]] = None) -> np.ndarray:
        """Seriation errors per vertex under ``order`` (planted order if ``None``)."""
        return validation.seriation_errors(self.matrix, self._resolve(order))

    def total_errors(self, order: Optional[Sequence[int]] = None) -> int:
        """Total seriation errors under ``order`` (planted order if ``None``)."""
        return validation.total_errors(self.matrix, self._resolve(order))

    def copy(self) -> "RobinsonInstance":
        return RobinsonInstance(
            matrix=self.matrix.copy(),
            planted_order=None if self.planted_order is None else self.planted_order.copy(),
            name=self.name,
            metadata=copy.deepcopy(self.metadata),
        )

    def _resolve(self, order: Optional[Sequence[int]]) -> np.ndarray:
        if order is not None:
            return check_order(order, self.n)
        if self.planted_order is None:
            raise ValueError("This instance has no planted order; pass an explicit order.")
        return self.planted_order

    def __repr__(self) -> str:
        kind = self.metadata.get("generator", "custom")
        return f"RobinsonInstance(name={self.name!r}, n={self.n}, generator={kind!r}, weight_range={self.weight_range})"
