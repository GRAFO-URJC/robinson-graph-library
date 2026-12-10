import itertools

import numpy as np
import pytest

import robinson_graph_library as rgl


def brute_force_errors(matrix, order):
    pos = {v: p for p, v in enumerate(order)}
    errors = np.zeros(len(order), dtype=int)
    for x, y, w in itertools.permutations(range(len(order)), 3):
        between = pos[x] < pos[y] < pos[w] or pos[x] > pos[y] > pos[w]
        if between and matrix[x, y] > matrix[x, w]:
            errors[x] += 1
    return errors


@pytest.mark.parametrize("seed", range(10))
def test_seriation_errors_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 8
    upper = np.triu(rng.integers(1, 6, size=(n, n)), k=1)
    matrix = upper + upper.T
    order = rng.permutation(n)
    assert np.array_equal(rgl.seriation_errors(matrix, order), brute_force_errors(matrix, order))


@pytest.mark.parametrize("seed", range(10))
def test_zero_errors_iff_robinson(seed):
    rng = np.random.default_rng(seed)
    inst = rgl.generate("linear", 9, weight_range=(1, 6), seed=seed)
    for order in [inst.planted_order, rng.permutation(9)]:
        assert rgl.is_robinson(inst.matrix, order) == (rgl.total_errors(inst.matrix, order) == 0)


def test_reversed_order_is_also_robinson():
    inst = rgl.generate("ultrametric", 20, seed=0)
    assert inst.is_robinson(inst.planted_order[::-1])


def test_known_small_example():
    # Linear example of the paper: points 0, 20, 50, 70, 90.
    x = np.array([0, 20, 50, 70, 90])
    d = np.abs(x[:, None] - x[None, :])
    assert rgl.is_robinson(d)
    assert rgl.total_errors(d) == 0
    swapped = [0, 2, 1, 3, 4]
    assert not rgl.is_robinson(d, swapped)
    assert rgl.total_errors(d, swapped) > 0


def test_invalid_order_is_rejected():
    d = np.zeros((3, 3))
    with pytest.raises(ValueError):
        rgl.total_errors(d, [0, 1, 1])


def test_aggregates():
    d = np.array([[0, 2, 1], [2, 0, 1], [1, 1, 0]])
    errs = rgl.seriation_errors(d)
    assert rgl.total_errors(d) == errs.sum()
    assert rgl.max_vertex_errors(d) == errs.max()
    assert rgl.vertices_with_errors(d) == np.count_nonzero(errs)
