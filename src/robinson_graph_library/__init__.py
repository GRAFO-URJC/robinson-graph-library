"""robinson-graph-library: generators of Robinson dissimilarity spaces with controlled topology.

Quick start::

    import robinson_graph_library as rgl

    inst = rgl.generate("ultrametric", 30, weight_range=(1, 100), seed=42)
    inst.total_errors()            # 0: the planted order is Robinsonian
    noisy = rgl.perturb(inst, density=0.1, magnitude=0.5, seed=7)
    rgl.save_instance(noisy, "noisy.txt")
"""

from ._version import __version__
from .benchmark import BenchmarkConfig, generate_benchmark
from .features import describe, similarity_connected, similarity_connectivity
from .generators import (
    BASE_KINDS,
    KINDS,
    MERGE_KINDS,
    center,
    generate,
    interpolate,
    interpolate_dissimilarities,
    linear,
    merge,
    merge_dissimilarities,
    raw_dissimilarity,
    ultrametric,
)
from .instance import RobinsonInstance
from .io import load_instance, read_edge_list, read_json, save_instance, write_edge_list, write_json
from .perturbation import perturb, perturb_matrix
from .validation import (
    is_robinson,
    max_vertex_errors,
    seriation_errors,
    total_errors,
    vertices_with_errors,
)

__all__ = [
    "__version__",
    "RobinsonInstance",
    "BASE_KINDS",
    "KINDS",
    "MERGE_KINDS",
    "generate",
    "linear",
    "ultrametric",
    "center",
    "merge",
    "interpolate",
    "interpolate_dissimilarities",
    "raw_dissimilarity",
    "merge_dissimilarities",
    "perturb",
    "perturb_matrix",
    "is_robinson",
    "seriation_errors",
    "total_errors",
    "max_vertex_errors",
    "vertices_with_errors",
    "describe",
    "similarity_connected",
    "similarity_connectivity",
    "save_instance",
    "load_instance",
    "read_edge_list",
    "write_edge_list",
    "read_json",
    "write_json",
    "BenchmarkConfig",
    "generate_benchmark",
]
