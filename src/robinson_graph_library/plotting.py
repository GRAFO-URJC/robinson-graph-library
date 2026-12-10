"""Heatmap visualization of dissimilarity matrices (requires ``matplotlib``).

Figures carry no titles by default, so that they can be embedded in papers whose captions
describe them. Perturbed cells can be marked with symbols in addition to color.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import numpy as np

from ._utils import check_order
from .instance import RobinsonInstance

MatrixOrInstance = Union[np.ndarray, RobinsonInstance]
OrderSpec = Union[None, str, Sequence[int]]


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Plotting requires matplotlib: pip install 'robinson-graph-library[plot]'"
        ) from exc
    return plt


def _resolve(obj: MatrixOrInstance, order: OrderSpec) -> tuple:
    """Return ``(matrix, order)`` where ``order`` is an explicit permutation."""
    is_planted = isinstance(order, str) and order == "planted"
    if isinstance(obj, RobinsonInstance):
        matrix = obj.matrix
        if order is None or is_planted:
            order = obj.planted_order if obj.planted_order is not None else np.arange(obj.n)
    else:
        matrix = np.asarray(obj)
        if is_planted:
            raise ValueError("a bare matrix has no planted order")
    if isinstance(order, str):
        if order != "identity":
            raise ValueError(f"order must be 'planted', 'identity' or a permutation, got {order!r}")
        order = None
    return matrix, check_order(order, matrix.shape[0])


def plot_matrix(
    obj: MatrixOrInstance,
    order: OrderSpec = None,
    *,
    ax: Any = None,
    cmap: str = "viridis",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    colorbar: bool = True,
    ticks: Optional[bool] = None,
    highlight: Optional[np.ndarray] = None,
    highlight_marker: str = "o",
    highlight_color: str = "white",
    highlight_edgecolor: str = "black",
) -> Any:
    """Draw a dissimilarity matrix as a heatmap with rows and columns arranged by ``order``.

    Args:
        obj: Matrix or :class:`RobinsonInstance`.
        order: ``"planted"`` (default for instances), ``"identity"`` or an explicit permutation.
        ax: Matplotlib axes; a new figure is created if ``None``.
        cmap, vmin, vmax: Color map and color limits.
        colorbar: Draw a colorbar.
        ticks: Show vertex labels on the axes; by default only when ``n <= 30``.
        highlight: ``k x 2`` array of vertex pairs to mark (e.g. perturbed pairs).
        highlight_marker, highlight_color, highlight_edgecolor: Style of the marks. The default
            (white dots with a black edge) is visible on any color of the map.

    Returns:
        The matplotlib axes.
    """
    plt = _pyplot()
    matrix, order = _resolve(obj, order)
    n = matrix.shape[0]
    if ax is None:
        _, ax = plt.subplots(figsize=(4.0, 3.4))
    image = ax.imshow(matrix[np.ix_(order, order)], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    if colorbar:
        ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    if ticks is None:
        ticks = n <= 30
    if ticks:
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(order, fontsize=6, rotation=90)
        ax.set_yticklabels(order, fontsize=6)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    if highlight is not None and len(highlight):
        position = np.empty(n, dtype=np.int64)
        position[order] = np.arange(n)
        pairs = np.asarray(highlight)
        pu, pv = position[pairs[:, 0]], position[pairs[:, 1]]
        size = max(3.0, 150.0 / n)
        for rows, cols in ((pu, pv), (pv, pu)):
            ax.scatter(cols, rows, marker=highlight_marker, s=size, facecolors=highlight_color,
                       edgecolors=highlight_edgecolor, linewidths=0.4)
    return ax


def plot_comparison(
    objs: Sequence[MatrixOrInstance],
    orders: Optional[Sequence[OrderSpec]] = None,
    *,
    panel_labels: Union[bool, Sequence[str]] = True,
    shared_scale: bool = True,
    highlights: Optional[Sequence[Optional[np.ndarray]]] = None,
    figsize: Optional[tuple] = None,
    **kwargs: Any,
) -> Any:
    """Draw several matrices side by side, by default with a shared color scale.

    Args:
        objs: Matrices or instances.
        orders: One order specification per panel (see :func:`plot_matrix`).
        panel_labels: ``True`` for ``(a), (b), ...``, ``False`` for none, or explicit labels.
        shared_scale: Use the same color limits and a single colorbar for all panels.
        highlights: Optional pairs to mark in each panel.
        figsize: Figure size; defaults to 3.2 inches per panel.
        **kwargs: Passed to :func:`plot_matrix`.

    Returns:
        The matplotlib figure.
    """
    plt = _pyplot()
    k = len(objs)
    orders = list(orders) if orders is not None else [None] * k
    highlights = list(highlights) if highlights is not None else [None] * k
    fig, axes = plt.subplots(1, k, figsize=figsize or (3.2 * k + (0.6 if shared_scale else 0), 3.0), squeeze=False)
    axes = axes[0]
    if shared_scale:
        mats = [_resolve(o, s)[0] for o, s in zip(objs, orders)]
        kwargs.setdefault("vmin", min(float(m.min()) for m in mats))
        kwargs.setdefault("vmax", max(float(m.max()) for m in mats))
    if panel_labels is True:
        panel_labels = [f"({chr(ord('a') + i)})" for i in range(k)]
    for i, (obj, order, ax) in enumerate(zip(objs, orders, axes)):
        plot_matrix(obj, order, ax=ax, colorbar=not shared_scale, highlight=highlights[i], **kwargs)
        if panel_labels:
            ax.set_xlabel(panel_labels[i])
    if shared_scale:
        fig.colorbar(axes[0].images[0], ax=list(axes), fraction=0.046 / k * 2, pad=0.04)
    return fig


def plot_perturbation(original: RobinsonInstance, perturbed: RobinsonInstance, mark_changes: bool = True, **kwargs: Any) -> Any:
    """Original and perturbed instance side by side, both in the planted order.

    If ``mark_changes`` is true the perturbed pairs (taken from the perturbed instance metadata,
    or from the entries that differ) are marked with symbols in the second panel.
    """
    changes = None
    if mark_changes:
        pairs = perturbed.metadata.get("perturbation", {}).get("pairs")
        if pairs is not None:
            changes = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        else:
            iu, ju = np.nonzero(np.triu(original.matrix != perturbed.matrix, k=1))
            changes = np.column_stack((iu, ju))
    return plot_comparison(
        [original, perturbed],
        [original.planted_order, original.planted_order],
        highlights=[None, changes],
        **kwargs,
    )
