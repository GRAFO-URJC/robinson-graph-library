"""Command-line interface: ``robinson-graph <command> ...``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from ._version import __version__
from .benchmark import BenchmarkConfig, generate_benchmark
from .features import describe
from .generators import BASE_KINDS, KINDS, MERGE_KINDS, generate
from .io import load_instance, save_instance
from .perturbation import perturb


def _cmd_generate(args: argparse.Namespace) -> None:
    params = {}
    if args.kind in MERGE_KINDS:
        params = {"left": args.left, "right": args.right}
        if args.left_size:
            params["left_size"] = args.left_size
        if args.tie_prob is not None:
            params["tie_prob"] = args.tie_prob
        if args.cross_scale is not None:
            params["cross_scale"] = args.cross_scale
    inst = generate(
        args.kind, args.n, weight_range=tuple(args.weight_range), seed=args.seed,
        shuffle=not args.no_shuffle, name=Path(args.output).stem, **params,
    )
    print(save_instance(inst, args.output))


def _cmd_perturb(args: argparse.Namespace) -> None:
    inst = load_instance(args.input)
    out = perturb(inst, args.density, args.magnitude, seed=args.seed, name=Path(args.output).stem)
    print(save_instance(out, args.output))


def _cmd_describe(args: argparse.Namespace) -> None:
    inst = load_instance(args.input)
    print(json.dumps(describe(inst), indent=2))


def _cmd_plot(args: argparse.Namespace) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from .plotting import plot_matrix

    inst = load_instance(args.input)
    order = args.order if inst.planted_order is not None or args.order == "identity" else "identity"
    ax = plot_matrix(inst, order, cmap=args.cmap)
    ax.figure.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(args.output)


def _cmd_benchmark(args: argparse.Namespace) -> None:
    config = BenchmarkConfig.from_json(args.config) if args.config else BenchmarkConfig()
    if args.seed is not None:
        config.seed = args.seed
    entries = generate_benchmark(args.output, config, verbose=not args.quiet)
    print(f"{len(entries)} instances written to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="robinson-graph", description="Generate and inspect Robinson dissimilarity instances.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="generate one instance")
    p.add_argument("kind", choices=KINDS)
    p.add_argument("-n", type=int, required=True, help="number of vertices")
    p.add_argument("-o", "--output", required=True, help="output file (.txt or .json)")
    p.add_argument("--weight-range", type=int, nargs=2, default=(1, 100), metavar=("MIN", "MAX"))
    p.add_argument("--seed", type=int)
    p.add_argument("--no-shuffle", action="store_true", help="keep the planted order as the identity")
    p.add_argument("--left", choices=BASE_KINDS, default="linear", help="first block (merge only)")
    p.add_argument("--right", choices=BASE_KINDS, default="linear", help="second block (merge only)")
    p.add_argument("--left-size", type=int, help="size of the first block (merge only)")
    p.add_argument("--tie-prob", type=float,
                   help="probability that a cross-block cell reuses an existing value "
                        "(merge only; default 0 for merge, 0.5 for merge-ties)")
    p.add_argument("--cross-scale", type=float,
                   help="weight in [0, 1] of the original cross block; 0 sets it to its maximum and "
                        "disconnects the similarity graph (merge only; default 1)")
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("perturb", help="perturb an instance")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--density", type=float, required=True, help="fraction of pairs to perturb")
    p.add_argument("--magnitude", type=float, default=0.5, help="maximum relative change of a weight")
    p.add_argument("--seed", type=int)
    p.set_defaults(func=_cmd_perturb)

    p = sub.add_parser("describe", help="print instance features")
    p.add_argument("input")
    p.set_defaults(func=_cmd_describe)

    p = sub.add_parser("plot", help="save a heatmap of an instance (requires matplotlib)")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True, help="image file (.png, .pdf, ...)")
    p.add_argument("--order", choices=("planted", "identity"), default="planted")
    p.add_argument("--cmap", default="viridis")
    p.add_argument("--dpi", type=int, default=300)
    p.set_defaults(func=_cmd_plot)

    p = sub.add_parser("benchmark", help="generate a reproducible benchmark set")
    p.add_argument("-o", "--output", required=True, help="output directory")
    p.add_argument("--config", help="JSON file with BenchmarkConfig fields")
    p.add_argument("--seed", type=int, help="override the master seed")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=_cmd_benchmark)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
