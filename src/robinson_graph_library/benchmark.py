"""Reproducible generation of benchmark sets.

A benchmark is defined by a :class:`BenchmarkConfig`. Every instance gets its own seed derived
from the master seed with :class:`numpy.random.SeedSequence`, so the whole set (and any single
instance) can be regenerated exactly. A ``manifest.csv`` lists every file with its parameters.
"""

from __future__ import annotations

import csv
import itertools
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._version import __version__
from .generators import BASE_KINDS, MERGE_KINDS, canonical_kind, generate, max_practical_size
from .io import save_instance
from .perturbation import perturb

MANIFEST_FIELDS = [
    "name", "path", "kind", "left", "right", "n", "w_min", "w_max",
    "density", "magnitude", "replicate", "seed_entropy", "seed_spawn_key", "parent",
]


@dataclass
class BenchmarkConfig:
    """Parameters of a benchmark set.

    Attributes:
        kinds: Generators to use (see :data:`~robinson_graph_library.generators.KINDS`).
        sizes: Numbers of vertices.
        replicates: Instances per (kind, size).
        densities: Perturbation densities; ``0`` keeps the unperturbed instance.
        magnitude: Perturbation magnitude (maximum relative change of a weight).
        weight_range: Fixed ``(w_min, w_max)``. If ``None``, each instance uses
            ``(1, w_max)`` with ``w_max`` drawn uniformly in ``[a * n, b * n]`` for
            ``(a, b) = weight_factor``.
        weight_factor: See ``weight_range``.
        merge_blocks: Base generators that can be combined by ``merge`` and ``merge-ties``.
            Replicates cycle through all ordered pairs of distinct blocks that are practical for
            the block sizes. When both merge generators are listed, replicate ``r`` of
            ``merge-ties`` uses the same seed as replicate ``r`` of ``merge``, so the two share
            the pair of blocks and the weight range and differ only in how the cross block is
            filled (a paired comparison).
        skip_impractical: Skip (kind, size) combinations beyond the practical size of the
            center-based generators instead of attempting them.
        seed: Master seed.
        file_format: ``"txt"`` (edge list + sidecar) or ``"json"``.
    """

    kinds: Sequence[str] = ("linear", "ultrametric", "center-strict", "center-general", "merge")
    sizes: Sequence[int] = (10, 20, 30)
    replicates: int = 10
    densities: Sequence[float] = (0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.36)
    magnitude: float = 0.5
    weight_range: Optional[Tuple[int, int]] = None
    weight_factor: Tuple[int, int] = (2, 10)
    merge_blocks: Sequence[str] = BASE_KINDS
    skip_impractical: bool = True
    seed: int = 0
    file_format: str = "txt"

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "BenchmarkConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.pop("library_version", None)  # written by generate_benchmark for provenance
        return cls(**data)

    def to_dict(self) -> Dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}


@dataclass
class BenchmarkEntry:
    name: str
    path: str
    kind: str
    n: int
    w_min: int
    w_max: int
    density: float
    magnitude: float
    replicate: int
    seed_entropy: int
    seed_spawn_key: str
    left: str = ""
    right: str = ""
    parent: str = ""


def _practical(kind: str, n: int) -> bool:
    limit = max_practical_size(kind)
    return limit is None or n <= limit


def _merge_pairs(blocks: Sequence[str], n: int) -> List[Tuple[str, str]]:
    n_left = n // 2
    return [
        (a, b)
        for a, b in itertools.permutations([canonical_kind(k) for k in blocks], 2)
        if _practical(a, n_left) and _practical(b, n - n_left)
    ]


def generate_benchmark(
    out_dir: Union[str, Path],
    config: Optional[BenchmarkConfig] = None,
    verbose: bool = True,
) -> List[BenchmarkEntry]:
    """Generate a benchmark set under ``out_dir`` and write ``manifest.csv`` and ``config.json``.

    Layout: ``out_dir/<kind>/n<N>/d<density>/<name>.<ext>`` where density ``0`` holds the
    unperturbed instances.
    """
    config = config or BenchmarkConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = np.random.SeedSequence(config.seed)
    entries: List[BenchmarkEntry] = []

    kinds = [canonical_kind(k) for k in config.kinds]
    for kind_index, kind in enumerate(kinds):
        # merge-ties is paired with merge: same seeds, hence same blocks and weight range.
        seed_index = kinds.index("merge") if kind == "merge-ties" and "merge" in kinds else kind_index
        for size_index, n in enumerate(config.sizes):
            pairs: List[Tuple[str, str]] = [("", "")]
            if kind in MERGE_KINDS:
                pairs = _merge_pairs(config.merge_blocks, n)
                if not pairs:
                    _log(verbose, f"[skip] {kind} n={n}: no practical pair of blocks")
                    continue
            elif config.skip_impractical and not _practical(kind, n):
                _log(verbose, f"[skip] {kind} n={n}: above practical size {max_practical_size(kind)}")
                continue

            for rep in range(config.replicates):
                seq = np.random.SeedSequence(root.entropy, spawn_key=(seed_index, size_index, rep))
                base_seq, *perturb_seqs = seq.spawn(1 + len(config.densities))
                rng = np.random.default_rng(base_seq)
                if config.weight_range is not None:
                    w_range = tuple(config.weight_range)
                else:
                    a, b = config.weight_factor
                    w_range = (1, int(rng.integers(a * n, b * n + 1)))
                params = {}
                left, right = pairs[rep % len(pairs)]
                tag = kind
                if kind in MERGE_KINDS:
                    params = {"left": left, "right": right}
                    tag = f"{kind}-{left}-{right}"
                base_name = f"{tag}_n{n}_r{rep + 1:03d}"
                base = generate(kind, n, weight_range=w_range, seed=rng, name=base_name, **params)
                base.metadata["benchmark_seed"] = {"entropy": root.entropy, "spawn_key": list(seq.spawn_key)}

                for density, pseq in zip(config.densities, perturb_seqs):
                    if density == 0:
                        inst = base
                    else:
                        inst = perturb(base, density, config.magnitude, seed=np.random.default_rng(pseq),
                                       name=f"{base_name}_d{_fmt(density)}")
                    rel = Path(kind) / f"n{n}" / f"d{_fmt(density)}" / f"{inst.name}.{config.file_format}"
                    save_instance(inst, out_dir / rel)
                    entries.append(BenchmarkEntry(
                        name=inst.name, path=rel.as_posix(), kind=kind, left=left, right=right, n=n,
                        w_min=w_range[0], w_max=w_range[1], density=density,
                        magnitude=config.magnitude if density else 0.0, replicate=rep + 1,
                        seed_entropy=root.entropy, seed_spawn_key=" ".join(map(str, seq.spawn_key)),
                        parent=base_name if density else "",
                    ))
            _log(verbose, f"[ok] {kind} n={n}: {config.replicates} x {len(config.densities)} instances")

    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for e in entries:
            writer.writerow({k: getattr(e, k) for k in MANIFEST_FIELDS})
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump({**config.to_dict(), "library_version": __version__}, f, indent=2)
    return entries


def _fmt(density: float) -> str:
    return f"{density:g}".replace(".", "p")


def _log(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg)
