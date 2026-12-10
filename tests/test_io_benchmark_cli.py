import csv
import json

import numpy as np
import pytest

import robinson_graph_library as rgl
from robinson_graph_library.cli import main


@pytest.mark.parametrize("suffix", [".txt", ".json"])
def test_roundtrip(tmp_path, suffix):
    inst = rgl.perturb(rgl.generate("merge", 15, seed=0, name="m"), 0.1, 0.5, seed=1)
    path = rgl.save_instance(inst, tmp_path / f"inst{suffix}")
    back = rgl.load_instance(path)
    assert np.array_equal(back.matrix, inst.matrix)
    assert np.array_equal(back.planted_order, inst.planted_order)
    assert back.metadata["generator"] == "merge"
    assert back.metadata["perturbation"]["density"] == 0.1


def test_edge_list_format_is_one_indexed_and_plain(tmp_path):
    inst = rgl.generate("linear", 4, seed=0)
    path = rgl.write_edge_list(inst, tmp_path / "a.txt")
    lines = path.read_text().splitlines()
    assert lines[0] == "vertices: 4 edges: 6"
    assert all(len(line.split()) == 3 for line in lines[1:])
    labels = {int(x) for line in lines[1:] for x in line.split()[:2]}
    assert labels == {1, 2, 3, 4}
    assert (tmp_path / "a.meta.json").exists()


def test_edge_list_without_sidecar(tmp_path):
    path = tmp_path / "plain.txt"
    path.write_text("vertices: 3 edges: 3\n1 2 5\n1 3 7\n2 3 4\n")
    inst = rgl.load_instance(path)
    assert inst.planted_order is None
    assert inst.matrix[0, 2] == 7
    with pytest.raises(ValueError):
        inst.total_errors()
    assert rgl.total_errors(inst.matrix, [0, 1, 2]) == 0


def test_incomplete_edge_list_is_rejected(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("vertices: 3 edges: 2\n1 2 5\n1 3 7\n")
    with pytest.raises(ValueError):
        rgl.load_instance(path)


def test_benchmark_is_reproducible(tmp_path):
    cfg = rgl.BenchmarkConfig(
        kinds=("linear", "center-general", "merge"), sizes=(8, 12), replicates=2,
        densities=(0.0, 0.1), seed=11,
    )
    entries_a = rgl.generate_benchmark(tmp_path / "a", cfg, verbose=False)
    entries_b = rgl.generate_benchmark(tmp_path / "b", cfg, verbose=False)
    # center-general n=12 is skipped as impractical.
    assert {(e.kind, e.n) for e in entries_a} == {("linear", 8), ("linear", 12), ("center-general", 8), ("merge", 8), ("merge", 12)}
    for ea, eb in zip(entries_a, entries_b):
        ia = rgl.load_instance(tmp_path / "a" / ea.path)
        ib = rgl.load_instance(tmp_path / "b" / eb.path)
        assert np.array_equal(ia.matrix, ib.matrix)
        if ea.density == 0:
            assert ia.total_errors() == 0
    with open(tmp_path / "a" / "manifest.csv") as f:
        assert len(list(csv.DictReader(f))) == len(entries_a)
    merges = {(e.left, e.right) for e in entries_a if e.kind == "merge"}
    assert len(merges) > 1 and all(l != r for l, r in merges)
    cfg_back = rgl.BenchmarkConfig.from_json(tmp_path / "a" / "config.json")
    assert cfg_back.seed == 11


def test_benchmark_pairs_merge_ties_with_merge(tmp_path):
    cfg = rgl.BenchmarkConfig(kinds=("linear", "merge", "merge-ties"), sizes=(12,), replicates=3,
                              densities=(0.0,), seed=5)
    entries = rgl.generate_benchmark(tmp_path, cfg, verbose=False)
    by_kind = {k: [e for e in entries if e.kind == k] for k in ("merge", "merge-ties")}
    assert len(by_kind["merge"]) == len(by_kind["merge-ties"]) == 3
    for strict, ties in zip(by_kind["merge"], by_kind["merge-ties"]):
        assert (strict.left, strict.right, strict.w_max) == (ties.left, ties.right, ties.w_max)
        assert strict.seed_spawn_key == ties.seed_spawn_key
        inst = rgl.load_instance(tmp_path / ties.path)
        assert inst.total_errors() == 0 and inst.metadata["generator"] == "merge-ties"
    # Adding merge-ties does not change the instances of the other generators.
    alone = rgl.generate_benchmark(tmp_path / "alone", rgl.BenchmarkConfig(
        kinds=("linear", "merge"), sizes=(12,), replicates=3, densities=(0.0,), seed=5), verbose=False)
    for e in alone:
        a = rgl.load_instance(tmp_path / "alone" / e.path).matrix
        assert np.array_equal(a, rgl.load_instance(tmp_path / e.path).matrix)


def test_cli(tmp_path, capsys):
    out = tmp_path / "x.txt"
    assert main(["generate", "ultrametric", "-n", "12", "-o", str(out), "--seed", "1"]) == 0
    noisy = tmp_path / "y.json"
    assert main(["perturb", str(out), "-o", str(noisy), "--density", "0.2", "--seed", "2"]) == 0
    capsys.readouterr()
    assert main(["describe", str(out)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["total_errors"] == 0 and info["n"] == 12
    pytest.importorskip("matplotlib")
    assert main(["plot", str(noisy), "-o", str(tmp_path / "y.png")]) == 0
    assert (tmp_path / "y.png").stat().st_size > 0


def test_plotting_functions():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from robinson_graph_library.plotting import plot_comparison, plot_matrix, plot_perturbation

    inst = rgl.generate("center-strict", 10, seed=0)
    noisy = rgl.perturb(inst, 0.2, 0.5, seed=0)
    assert plot_matrix(inst) is not None
    assert plot_matrix(inst.matrix, "identity", ticks=False) is not None
    assert plot_comparison([inst, noisy]) is not None
    fig = plot_perturbation(inst, noisy)
    assert len(fig.axes) == 3  # two panels + shared colorbar
