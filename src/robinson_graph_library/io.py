"""Reading and writing instances.

Two formats are supported:

* **Edge list** (``.txt``): a header ``vertices: N edges: M`` followed by one line ``u v w`` per
  unordered pair, with 1-indexed vertex labels. This is the format used by the exact solver and
  the heuristics of the companion paper. Provenance (planted order, generator, parameters...) is
  stored in a sidecar file ``<stem>.meta.json`` next to it, so the edge list stays plain.
* **JSON** (``.json``): a single file with the matrix, the planted order and the metadata.

Labels are 0-indexed in memory and 1-indexed in edge-list files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from .instance import RobinsonInstance

PathLike = Union[str, Path]


def sidecar_path(path: PathLike) -> Path:
    """Path of the metadata sidecar of an edge-list file."""
    path = Path(path)
    return path.with_name(path.stem + ".meta.json")


def write_edge_list(instance: RobinsonInstance, path: PathLike, sidecar: bool = True) -> Path:
    """Write ``instance`` as a 1-indexed edge list (and its metadata sidecar)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    edges = instance.edges(one_indexed=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(f"vertices: {instance.n} edges: {len(edges)}\n")
        for u, v, w in edges:
            f.write(f"{u} {v} {_format_weight(w)}\n")
    if sidecar:
        with sidecar_path(path).open("w", encoding="utf-8") as f:
            json.dump(_header(instance), f, indent=2)
    return path


def read_edge_list(path: PathLike, sidecar: bool = True) -> RobinsonInstance:
    """Read an edge-list file (and its sidecar, if present).

    Missing pairs are an error. Labels are assumed 1-indexed unless a label ``0`` appears.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        header = f.readline().split()
        try:
            n = int(header[header.index("vertices:") + 1])
        except (ValueError, IndexError):
            raise ValueError(f"{path}: expected header 'vertices: N edges: M', got {' '.join(header)!r}")
        rows = [line.split() for line in f if line.strip()]
    data = np.array([[float(x) for x in row] for row in rows if len(row) == 3]).reshape(-1, 3)
    u, v, w = data[:, 0].astype(np.int64), data[:, 1].astype(np.int64), data[:, 2]
    offset = 0 if (u.size and min(u.min(), v.min()) == 0) else 1
    u, v = u - offset, v - offset
    if u.size and (min(u.min(), v.min()) < 0 or max(u.max(), v.max()) >= n):
        raise ValueError(f"{path}: vertex labels out of range for n={n}")
    if np.all(w == np.rint(w)):
        w = w.astype(np.int64)
    matrix = np.zeros((n, n), dtype=w.dtype)
    matrix[u, v] = w
    matrix[v, u] = w
    expected = n * (n - 1) // 2
    if len({(min(a, b), max(a, b)) for a, b in zip(u.tolist(), v.tolist())}) != expected:
        raise ValueError(f"{path}: the dissimilarity graph must be complete ({expected} pairs)")

    meta: Dict[str, Any] = {}
    if sidecar and sidecar_path(path).exists():
        with sidecar_path(path).open("r", encoding="utf-8") as f:
            meta = json.load(f)
    return _from_header(matrix, meta, default_name=path.stem)


def write_json(instance: RobinsonInstance, path: PathLike) -> Path:
    """Write ``instance`` (matrix, planted order and metadata) to a single JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _header(instance)
    payload["matrix"] = instance.matrix.tolist()
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    return path


def read_json(path: PathLike) -> RobinsonInstance:
    """Read an instance written by :func:`write_json`."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return _from_header(np.asarray(payload.pop("matrix")), payload, default_name=path.stem)


def save_instance(instance: RobinsonInstance, path: PathLike) -> Path:
    """Save ``instance``; the format is chosen by the extension (``.txt`` or ``.json``)."""
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return write_json(instance, path)
    if suffix == ".txt":
        return write_edge_list(instance, path)
    raise ValueError(f"Unsupported extension {suffix!r}; use .txt or .json")


def load_instance(path: PathLike) -> RobinsonInstance:
    """Load an instance; the format is chosen by the extension (``.txt`` or ``.json``)."""
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return read_json(path)
    if suffix == ".txt":
        return read_edge_list(path)
    raise ValueError(f"Unsupported extension {suffix!r}; use .txt or .json")


def _format_weight(w: Any) -> str:
    if float(w) == int(w):
        return str(int(w))
    return repr(float(w))


def _header(instance: RobinsonInstance) -> Dict[str, Any]:
    return {
        "name": instance.name,
        "n": instance.n,
        "planted_order": None if instance.planted_order is None else instance.planted_order.tolist(),
        "metadata": instance.metadata,
    }


def _from_header(matrix: np.ndarray, meta: Dict[str, Any], default_name: Optional[str]) -> RobinsonInstance:
    if meta.get("n") not in (None, matrix.shape[0]):
        raise ValueError(f"metadata says n={meta['n']} but the matrix has n={matrix.shape[0]}")
    order = meta.get("planted_order")
    return RobinsonInstance(
        matrix=matrix,
        planted_order=None if order is None else np.asarray(order, dtype=np.int64),
        name=meta.get("name") or default_name,
        metadata=meta.get("metadata", {}),
    )
