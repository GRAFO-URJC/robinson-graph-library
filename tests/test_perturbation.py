import collections

import numpy as np
import pytest

import robinson_graph_library as rgl


def test_exact_number_of_pairs_changes():
    inst = rgl.generate("linear", 30, weight_range=(1, 100), seed=0)
    noisy = rgl.perturb(inst, density=0.1, magnitude=0.5, seed=1)
    k = int(0.1 * 30 * 29 / 2)
    changed = np.count_nonzero(np.triu(noisy.matrix != inst.matrix, k=1))
    assert changed == k == noisy.metadata["perturbation"]["n_perturbed"]
    assert np.array_equal(noisy.matrix, noisy.matrix.T)
    assert np.all(np.diag(noisy.matrix) == 0)
    assert np.all(noisy.matrix >= 0)
    assert np.array_equal(noisy.planted_order, inst.planted_order)


def test_positive_density_perturbs_at_least_one_pair():
    inst = rgl.generate("linear", 10, weight_range=(1, 100), seed=0)  # floor(0.02 * 45) = 0
    noisy = rgl.perturb(inst, density=0.02, magnitude=0.5, seed=1)
    changed = np.count_nonzero(np.triu(noisy.matrix != inst.matrix, k=1))
    assert changed == 1 == noisy.metadata["perturbation"]["n_perturbed"]


def test_changes_are_bounded_by_magnitude():
    inst = rgl.generate("ultrametric", 25, weight_range=(10, 200), seed=3)
    noisy = rgl.perturb(inst, density=0.5, magnitude=0.2, seed=4)
    for u, v in noisy.metadata["perturbation"]["pairs"]:
        w = inst.matrix[u, v]
        assert 1 <= abs(noisy.matrix[u, v] - w) <= max(1, int(0.2 * w))


def test_noise_is_uniform_without_zero():
    matrix = np.array([[0, 10], [10, 0]])
    counts = collections.Counter()
    rng = np.random.default_rng(0)
    for _ in range(20000):
        out, _ = rgl.perturb_matrix(matrix, 1.0, 0.5, rng)
        counts[int(out[0, 1] - 10)] += 1
    assert set(counts) == {-5, -4, -3, -2, -1, 1, 2, 3, 4, 5}
    freqs = np.array(list(counts.values())) / 20000
    assert np.all(np.abs(freqs - 0.1) < 0.015)


def test_zero_weight_never_stays_unchanged():
    matrix = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
    out, _ = rgl.perturb_matrix(matrix, 1.0, 0.5, np.random.default_rng(0))
    assert np.all(out[np.triu_indices(3, k=1)] == 1)


def test_zero_density_is_identity_and_bad_args_fail():
    inst = rgl.generate("linear", 10, seed=0)
    assert np.array_equal(rgl.perturb(inst, 0.0, 0.5, seed=0).matrix, inst.matrix)
    with pytest.raises(ValueError):
        rgl.perturb(inst, 1.5, 0.5)
    with pytest.raises(ValueError):
        rgl.perturb_matrix(inst.matrix.astype(float) + 0.5 * (1 - np.eye(10)), 0.1, 0.5, np.random.default_rng(0))


def test_perturbation_is_deterministic():
    inst = rgl.generate("merge", 20, seed=0)
    a = rgl.perturb(inst, 0.2, 0.5, seed=9)
    b = rgl.perturb(inst, 0.2, 0.5, seed=9)
    assert np.array_equal(a.matrix, b.matrix)
