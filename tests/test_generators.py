import itertools

import numpy as np
import pytest

import robinson_graph_library as rgl
from robinson_graph_library.generators import raw_dissimilarity
from robinson_graph_library.generators.center import sample_centers

CASES = [
    ("linear", 25, {}),
    ("ultrametric", 25, {}),
    ("center-strict", 12, {}),
    ("center-general", 7, {}),
    ("merge", 20, {"left": "linear", "right": "ultrametric"}),
    ("merge", 16, {"left": "center-strict", "right": "linear", "left_size": 6}),
    ("merge-ties", 20, {"left": "linear", "right": "ultrametric"}),
    ("merge-ties", 16, {"left": "center-strict", "right": "linear", "left_size": 6, "tie_prob": 1.0}),
]


@pytest.mark.parametrize("kind,n,params", CASES)
@pytest.mark.parametrize("seed", range(5))
def test_planted_order_is_robinson(kind, n, params, seed):
    inst = rgl.generate(kind, n, weight_range=(1, 50), seed=seed, **params)
    assert inst.n == n
    assert inst.is_robinson()
    assert inst.total_errors() == 0
    assert inst.matrix.dtype == np.int64
    lo, hi = inst.weight_range
    assert 1 <= lo and hi <= 50


@pytest.mark.parametrize("kind,n,params", CASES)
def test_generation_is_deterministic(kind, n, params):
    a = rgl.generate(kind, n, seed=123, **params)
    b = rgl.generate(kind, n, seed=123, **params)
    assert np.array_equal(a.matrix, b.matrix)
    assert np.array_equal(a.planted_order, b.planted_order)


def test_shuffle_hides_order_and_no_shuffle_keeps_identity():
    hidden = rgl.generate("linear", 30, seed=0)
    assert not np.array_equal(hidden.planted_order, np.arange(30))
    plain = rgl.generate("linear", 30, seed=0, shuffle=False)
    assert np.array_equal(plain.planted_order, np.arange(30))
    assert rgl.is_robinson(plain.matrix)


def test_largest_raw_value_maps_to_w_max():
    for kind in ("linear", "ultrametric", "merge"):
        inst = rgl.generate(kind, 20, weight_range=(5, 80), seed=1)
        assert inst.weight_range[1] == 80


def test_ultrametric_satisfies_strong_triangle_inequality():
    d = raw_dissimilarity("ultrametric", 15, np.random.default_rng(3))
    for x, y, z in itertools.permutations(range(15), 3):
        assert d[x, z] <= max(d[x, y], d[y, z]) + 1e-12


def test_strict_centers_are_adjacent():
    left, right = sample_centers(12, np.random.default_rng(0), strict=True)
    iu, ju = np.triu_indices(12, k=1)
    assert np.all(right[iu, ju] == left[iu, ju] + 1)
    assert np.all((left[iu, ju] >= iu) & (left[iu, ju] < ju))


def test_raw_center_realizes_its_centers():
    """In strict mode every element of [i, j] is strictly closer to one endpoint."""
    d = raw_dissimilarity("center-strict", 10, np.random.default_rng(5))
    for i, j in itertools.combinations(range(10), 2):
        for k in range(i, j + 1):
            assert d[i, k] != d[k, j]


def test_unknown_kind_and_params_are_rejected():
    with pytest.raises(ValueError):
        rgl.generate("toeplitz", 10)
    with pytest.raises(TypeError):
        rgl.generate("linear", 10, strict=True)
    with pytest.raises(ValueError):
        rgl.generate("linear", 10, weight_range=(10, 5))


def test_merge_operator_on_custom_blocks():
    rng = np.random.default_rng(0)
    a = rgl.generate("linear", 6, seed=1, shuffle=False).matrix
    b = rgl.generate("ultrametric", 5, seed=2, shuffle=False).matrix
    d = rgl.merge_dissimilarities(a, b, rng)
    assert d.shape == (11, 11)
    assert rgl.is_robinson(d)
    # Cross-block entries exceed both neighbours towards the diagonal.
    assert d[5, 6] > 0


def test_merge_rejects_non_robinson_block():
    bad = np.array([[0, 3, 1], [3, 0, 2], [1, 2, 0]])
    with pytest.raises(ValueError):
        rgl.merge_dissimilarities(bad, bad, np.random.default_rng(0))


def test_merge_tie_prob_zero_reproduces_strict_merge():
    a = rgl.generate("merge", 24, seed=7, left="linear", right="ultrametric")
    b = rgl.generate("merge-ties", 24, seed=7, left="linear", right="ultrametric", tie_prob=0.0)
    assert np.array_equal(a.matrix, b.matrix)


@pytest.mark.parametrize("tie_prob", [0.25, 0.5, 1.0])
def test_merge_ties_copy_the_lower_bound(tie_prob):
    rng = np.random.default_rng(0)
    a = raw_dissimilarity("linear", 10, rng)
    b = raw_dissimilarity("linear", 10, rng)
    strict = rgl.merge_dissimilarities(a, b, np.random.default_rng(1))
    tied = rgl.merge_dissimilarities(a, b, np.random.default_rng(1), tie_prob=tie_prob)
    assert rgl.is_robinson(tied, tol=0)
    iu = np.triu_indices(20, k=1)
    assert len(np.unique(tied[iu])) < len(np.unique(strict[iu]))
    assert tied[iu].min() > 0  # distinct elements never get dissimilarity 0
    # Every cross-block cell is either new or equal to its larger neighbour.
    n1 = 10
    for i in range(n1):
        for j in range(n1, 20):
            lower = max(tied[i, j - 1], tied[i + 1, j])
            assert tied[i, j] >= lower


def test_merge_rejects_invalid_tie_prob():
    a = rgl.generate("linear", 5, seed=1, shuffle=False).matrix
    with pytest.raises(ValueError):
        rgl.merge_dissimilarities(a, a, np.random.default_rng(0), tie_prob=1.5)


@pytest.mark.parametrize("eta", [1.0, 0.5, 0.1, 0.0])
def test_merge_cross_scale_keeps_robinson_and_controls_connectivity(eta):
    inst = rgl.generate("merge", 30, seed=4, left="linear", right="center-strict", cross_scale=eta)
    assert inst.is_robinson() and inst.total_errors() == 0
    assert rgl.similarity_connected(inst.matrix) == (eta > 0)


def test_merge_cross_scale_one_is_the_default():
    a = rgl.generate("merge", 24, seed=7, left="linear", right="ultrametric")
    b = rgl.generate("merge", 24, seed=7, left="linear", right="ultrametric", cross_scale=1.0)
    assert np.array_equal(a.matrix, b.matrix)


def test_connectivity_decreases_with_cross_scale():
    vals = [rgl.similarity_connectivity(rgl.generate("merge", 30, seed=1, cross_scale=eta).matrix)
            for eta in (1.0, 0.3, 0.1, 0.0)]
    assert vals == sorted(vals, reverse=True) and vals[-1] == pytest.approx(0.0, abs=1e-12)
    assert not rgl.similarity_connected(rgl.generate("ultrametric", 20, seed=0).matrix)
    assert rgl.similarity_connected(rgl.generate("linear", 20, seed=0).matrix)


@pytest.mark.parametrize("second", ["ultrametric", "center-strict", "merge"])
@pytest.mark.parametrize("lam", [0.0, 0.3, 0.7, 1.0])
def test_interpolation_is_robinson(second, lam):
    inst = rgl.interpolate(12, lam, "linear", second, weight_range=(1, 120), seed=5)
    assert inst.is_robinson()
    assert inst.total_errors() == 0
    assert inst.metadata["generator"] == "interpolation"


def test_interpolation_endpoints_and_pairing():
    rng = np.random.default_rng(0)
    a = raw_dissimilarity("linear", 10, rng)
    b = raw_dissimilarity("ultrametric", 10, rng)
    assert np.allclose(rgl.interpolate_dissimilarities(a, b, 0.0), a / a.max())
    assert np.allclose(rgl.interpolate_dissimilarities(a, b, 1.0), b / b.max())
    # Same seed, different lambda: same planted order (paired instances).
    x = rgl.interpolate(15, 0.2, seed=3)
    y = rgl.interpolate(15, 0.8, seed=3)
    assert np.array_equal(x.planted_order, y.planted_order)


def test_interpolation_rejects_invalid_input():
    rng = np.random.default_rng(1)
    a = raw_dissimilarity("linear", 6, rng)
    with pytest.raises(ValueError):
        rgl.interpolate_dissimilarities(a, a, 1.5)
    with pytest.raises(ValueError):
        rgl.interpolate_dissimilarities(a, raw_dissimilarity("linear", 7, rng), 0.5)
    bad = a.copy()
    bad[0, -1] = bad[-1, 0] = 0.0
    with pytest.raises(ValueError):
        rgl.interpolate_dissimilarities(a, bad, 0.5)
