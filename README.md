# robinson-graph-library

[![PyPI version](https://img.shields.io/pypi/v/robinson-graph-library.svg)](https://pypi.org/project/robinson-graph-library/)
[![Python versions](https://img.shields.io/pypi/pyversions/robinson-graph-library.svg)](https://pypi.org/project/robinson-graph-library/)
[![Tests](https://github.com/GRAFO-URJC/robinson-graph-library/actions/workflows/tests.yml/badge.svg)](https://github.com/GRAFO-URJC/robinson-graph-library/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/1491561782.svg)](https://zenodo.org/badge/latestdoi/1491561782)
[![Downloads](https://img.shields.io/pypi/dm/robinson-graph-library.svg)](https://pypistats.org/packages/robinson-graph-library)
[![GitHub stars](https://img.shields.io/github/stars/GRAFO-URJC/robinson-graph-library?style=social)](https://github.com/GRAFO-URJC/robinson-graph-library/stargazers)

Generators of **Robinson dissimilarity spaces with controlled topology**, a perturbation operator,
seriation-error evaluation, visualization and reproducible benchmark generation.

A dissimilarity `d` on a finite set is *Robinsonian* if its elements can be ordered so that
dissimilarities never decrease when moving away from any element. Seriation algorithms try to
recover such an ordering. They are usually tested on Robinson matrices built from points on a
line; this library generates structurally different Robinson spaces (ultrametric, center-based,
merged, with or without ties) so that algorithms can be evaluated beyond the linear case.

Every generated instance contains a **planted ordering**, hidden by a random relabelling of the
vertices, that is Robinsonian. The optimal number of seriation errors of an unperturbed instance
is therefore known to be zero.

## Installation

```bash
pip install robinson-graph-library            # core: numpy + scipy
pip install "robinson-graph-library[plot]"    # adds matplotlib for heatmaps
```

From a local checkout:

```bash
pip install -e ".[test]"
pytest
```

## Quick start

```python
import robinson_graph_library as rgl

inst = rgl.generate("ultrametric", 30, weight_range=(1, 100), seed=42)
inst.matrix            # 30 x 30 integer dissimilarity matrix (0-indexed, shuffled labels)
inst.planted_order     # vertex labels in the hidden Robinson order
inst.total_errors()    # 0

noisy = rgl.perturb(inst, density=0.1, magnitude=0.5, seed=7)
noisy.total_errors()   # > 0 in general: the planted order is no longer error-free

rgl.save_instance(noisy, "noisy.txt")         # edge list + noisy.meta.json
same = rgl.load_instance("noisy.txt")
```

## Generators

| Name | Description | Practical size |
|---|---|---|
| `linear` | Distances between `n` points sampled uniformly in `[0, 1]` | any |
| `ultrametric` | Agglomerative merging of *adjacent* clusters at increasing random heights; ultrametric and Robinsonian | any |
| `center-strict` | Random matrix of left/right centers with `r(i,j) = c(i,j) + 1`, realized by a linear program (rejection sampling) | n ≤ 30 |
| `center-general` | As above, but elements equidistant from the endpoints of a pair are allowed | n ≤ 10 |
| `merge` | Two base spaces placed as diagonal blocks; the cross block is filled diagonal by diagonal so that the result is Robinsonian. Every cross-block value is new (strictly larger than its lower bound) | limited by its blocks |
| `merge-ties` | As `merge`, but with probability `tie_prob` (default 0.5) a cross-block cell takes its lower bound, i.e. ties with its larger neighbour, creating plateaus of tied values | limited by its blocks |

```python
rgl.generate("linear", 50, seed=0)
rgl.generate("center-strict", 20, seed=0)
rgl.generate("merge", 40, left="ultrametric", right="center-strict", left_size=20, seed=0)
rgl.generate("merge-ties", 40, left="linear", right="center-strict", tie_prob=0.8, seed=0)
```

**Merging with or without ties.** In the cross block, cell `(i, j)` has the lower bound
`L = max(d(i, j-1), d(i+1, j))`. `merge` gives it the midpoint of a random interval between
consecutive values already used above `L`, so it is strictly larger than `L` and different from
every other value. `merge-ties` does the same with probability `1 - tie_prob`; otherwise it sets
`d(i, j) = L` (when `L > 0`), so the cell ties with the larger of its two neighbours and extends
its plateau. Both are Robinsonian, because the property only requires `d(i, j) >= L`.
`tie_prob` controls the amount of ties, which strongly affects some seriation methods (e.g.
classical MDS); with `tie_prob=0` the two generators are identical.

**Weakly linked blocks.** Both merge generators accept `cross_scale` (`eta` in `[0, 1]`, default
1): after filling, every cross-block entry `x` becomes `eta * x + (1 - eta) * max(cross block)`,
which keeps the space Robinsonian. Small values link the two blocks weakly; `eta = 0` makes all
cross dissimilarities maximal, so the similarity graph `max(d) - d` becomes disconnected and
spectral seriation loses its guarantee (see below).

```python
rgl.generate("merge", 40, left="linear", right="center-strict", cross_scale=0.1, seed=0)
```

### Interpolation

`rgl.interpolate(n, lam, first, second, ...)` returns the convex combination
`(1 - lam) * d_first + lam * d_second` of two spaces drawn in the same planted order, each scaled
to `[0, 1]`. The Robinson inequalities are linear, so the result is Robinsonian for every `lam` in
`[0, 1]`. With `first="linear"`, increasing `lam` moves the instance away from the line without
changing its planted order; instances with the same seed differ only in `lam`. The operator on
raw matrices is `rgl.interpolate_dissimilarities(first, second, lam)`.

```python
rgl.interpolate(30, 0.4, "linear", "ultrametric", weight_range=(1, 300), seed=0)
```

### Connectivity of the similarity graph

`rgl.similarity_connected(d)` tells whether the graph joining the pairs with `d(i, j) < max(d)`
is connected, i.e. whether `S = max(d) - d` is irreducible. It is not exactly when the elements
split into two groups whose cross dissimilarities are all maximal (e.g. every ultrametric space
built by `ultrametric`). For a Robinsonian `d`, irreducibility is the condition under which
spectral seriation is guaranteed to recover a Robinson order (Atkins, Boman and Hendrickson,
1998). `rgl.similarity_connectivity(d)` returns the normalized algebraic connectivity
`mu_2 / (n max S)` of that graph (0 = disconnected). Both are included in `rgl.describe`.

All generators share the same last step: raw dissimilarities `d` are mapped to integers in
`weight_range = (w_min, w_max)` by `round(w_min + d / max(d) * (w_max - w_min))`. The map is
non-decreasing, so the Robinson property is preserved (rounding may create ties). Use
`shuffle=False` to keep the planted order as the identity, and `rgl.raw_dissimilarity(...)` to
obtain the real-valued matrix before rescaling.

### Perturbation

`rgl.perturb(instance, density, magnitude, seed=...)` changes exactly
`max(1, floor(density * n(n-1)/2))` pairs (none for `density = 0`) chosen uniformly at random. A pair with weight `w` receives
`w + delta`, with `delta` uniform in `{-V, ..., -1, 1, ..., V}` and `V = max(1, floor(magnitude * w))`,
clamped at zero (a zero weight that would stay unchanged becomes `|delta|`). The perturbed pairs
are recorded in `metadata["perturbation"]["pairs"]`.

## Seriation errors

For an ordering `pi` (vertex labels from first to last), a *seriation error* is a triplet
`(x, y, w)` such that `y` lies strictly between `x` and `w` in `pi` and `d(x, y) > d(x, w)`. A
matrix is Robinsonian in `pi` if and only if `pi` has no errors.

```python
rgl.is_robinson(matrix, order)
rgl.seriation_errors(matrix, order)     # errors per vertex
rgl.total_errors(matrix, order)         # weighted MinSA objective
rgl.max_vertex_errors(matrix, order)
rgl.vertices_with_errors(matrix, order)
rgl.describe(instance)                  # size, weight statistics, ties, errors of the planted order
```

## Visualization

```python
from robinson_graph_library.plotting import plot_matrix, plot_comparison, plot_perturbation

plot_matrix(inst)                         # heatmap in the planted order
plot_matrix(inst, "identity")             # as stored (shuffled)
plot_perturbation(inst, noisy)            # side by side, perturbed pairs marked with symbols
```

Figures have no titles, so they can be embedded directly in papers.

## File formats

* **Edge list** (`.txt`): header `vertices: N edges: M` followed by `u v w` lines with
  1-indexed labels. Provenance (planted order, generator, parameters, seed, library version,
  perturbed pairs) goes to a sidecar `<name>.meta.json`, so the edge list stays a plain format
  readable by other tools.
* **JSON** (`.json`): a single file with matrix, planted order and metadata.

## Benchmarks

```python
cfg = rgl.BenchmarkConfig(
    kinds=("linear", "ultrametric", "center-strict", "center-general", "merge"),
    sizes=(10, 20, 30), replicates=10,
    densities=(0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.36), magnitude=0.5, seed=0,
)
rgl.generate_benchmark("benchmark/", cfg)
```

Each instance gets its own seed derived from the master seed (`numpy.random.SeedSequence`),
so a benchmark is exactly reproducible. The output directory contains the instances,
`manifest.csv` and `config.json`. Merge replicates cycle through all ordered pairs of distinct
base generators that are practical for the block sizes. When `merge` and `merge-ties` are both
listed, replicate `r` of `merge-ties` reuses the seed of replicate `r` of `merge`: the two
instances share their blocks and weight range and differ only in how the cross block is filled,
which gives a paired comparison. Adding `merge-ties` to `kinds` does not change any other
instance. See `examples/benchmark_config.json`.

## Command line

```bash
robinson-graph generate merge -n 40 --left ultrametric --right linear --seed 1 -o m40.txt
robinson-graph generate merge-ties -n 40 --left linear --right linear --tie-prob 0.8 -o t40.txt
robinson-graph perturb m40.txt --density 0.1 --magnitude 0.5 --seed 2 -o m40_p.txt
robinson-graph describe m40_p.txt
robinson-graph plot m40_p.txt -o m40_p.png
robinson-graph benchmark --config examples/benchmark_config.json -o benchmark/
```

## Contributing

Contributions are welcome.

* **Bugs and questions:** open an [issue](https://github.com/GRAFO-URJC/robinson-graph-library/issues) with a
  minimal example (generator, parameters and seed) and the version of the library (`robinson-graph --version`
  or `robinson_graph_library.__version__`).
* **New generators, operators or fixes:** fork the repository, create a branch and open a
  [pull request](https://github.com/GRAFO-URJC/robinson-graph-library/pulls). Please add tests for the new
  behaviour and check that the whole suite passes (`pip install -e ".[test]"` and `pytest`). Every
  generator must produce a dissimilarity that is Robinsonian in its planted order.

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for details.

## Citing

If you use this library, please cite the software (see `CITATION.cff`; every release is archived in
Zenodo with its own DOI) and the accompanying paper:

> S. Cavero, M. Soto-Gomez, C. Thraves Caro. *Beyond Linear Robinson Spaces: How Instance Construction
> Shapes Seriation Performance.* Under review.

The benchmark, the solution methods and the experiments of the paper are available in
[robinson-topology-experiments](https://github.com/GRAFO-URJC/robinson-topology-experiments).

## License

MIT, see `LICENSE`.
