"""Tour of robinson-graph-library: generate, perturb, evaluate, save and plot.

Run with:  python examples/quickstart.py  (plots require matplotlib)
"""

from pathlib import Path

import numpy as np

import robinson_graph_library as rgl

OUT = Path("quickstart_output")

# 1. One instance per generator. The planted order has zero seriation errors.
instances = {
    "linear": rgl.generate("linear", 36, weight_range=(1, 200), seed=1),
    "ultrametric": rgl.generate("ultrametric", 36, weight_range=(1, 200), seed=2),
    "center-strict": rgl.generate("center-strict", 24, weight_range=(1, 200), seed=3),
    "center-general": rgl.generate("center-general", 9, weight_range=(1, 200), seed=4),
    "merge": rgl.generate("merge", 36, left="linear", right="center-strict", weight_range=(1, 200), seed=5),
}
for kind, inst in instances.items():
    info = rgl.describe(inst)
    print(f"{kind:15s} n={inst.n:3d}  errors(planted)={info['total_errors']}  tie_fraction={info['tie_fraction']:.2f}")

# 2. Perturbation: the planted order now has errors.
base = instances["linear"]
noisy = rgl.perturb(base, density=0.08, magnitude=0.5, seed=10)
print("perturbed pairs:", noisy.metadata["perturbation"]["n_perturbed"])
print("errors of the planted order after perturbation:", noisy.total_errors())

# 3. Any ordering can be evaluated, e.g. a random one.
random_order = np.random.default_rng(0).permutation(base.n)
print("errors of a random order:", rgl.total_errors(base.matrix, random_order))

# 4. Save and load (edge list + metadata sidecar).
path = rgl.save_instance(noisy, OUT / "linear36_perturbed.txt")
assert np.array_equal(rgl.load_instance(path).matrix, noisy.matrix)
print("saved", path)

# 5. Figures.
try:
    import matplotlib

    matplotlib.use("Agg")
    from robinson_graph_library.plotting import plot_comparison, plot_perturbation
except ImportError:
    print("matplotlib not installed: skipping figures")
else:
    fig = plot_comparison(list(instances.values()), shared_scale=False, panel_labels=list(instances))
    fig.savefig(OUT / "generators.png", dpi=200, bbox_inches="tight")
    plot_perturbation(base, noisy).savefig(OUT / "perturbation.png", dpi=200, bbox_inches="tight")
    print("figures written to", OUT)
