"""Sequential experiment grids. One child process at a time, one device."""
import argparse
import shlex
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np

from cd_ssm.utils.printing import ctext
from experiments.utils import KERNELS, completed, experiment_name, get_parser, validate


LINEAR_DIMENSIONS = np.unique(np.logspace(0, 2, 50, dtype=int)).tolist()
LINEAR_HORIZONS = np.unique(np.logspace(0, 3, 75, dtype=int)).tolist()


def configurations(study, argv=None):
    """
    Deduplicate shared settings across panels for each seed and kernel.
    Use --sweep grid for a Cartesian product.
    """
    parser = get_parser(study)
    linear = study == "linear"
    parser.set_defaults(kernel=None)
    sweeps = ["D", "T", "mesh", "scaling", "grid"]
    sweeps += ["paper", "all", "variance"] if linear else ["kappa"]
    parser.add_argument("--kernels", nargs="+", choices=KERNELS)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--dimensions", type=int, nargs="+")
    parser.add_argument("--horizons", type=int, nargs="+")
    parser.add_argument("--meshes", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    if study == "graph_recovery":
        sweeps.append("penalty")
        parser.add_argument("--fractions", type=float, nargs="+", default=[.025, .05, .1, .2, .4])
    parser.add_argument("--sweep", choices=sweeps, default="all" if linear else "D")
    parser.add_argument("--kappas", type=float, nargs="+", default=[.1, .5, .9])
    parser.add_argument("--variances", type=float, nargs="+", default=None)
    parser.add_argument("--i", type=int, default=-1)
    args = parser.parse_args(argv)
    if args.kernel and args.kernels:
        parser.error("Specify either --kernel or --kernels.")
    base = vars(args).copy()
    base.pop("fractions", None)
    for name in ("sweep", "kernels", "seeds", "dimensions", "horizons", "meshes",
                 "kappas", "variances", "i"):
        base.pop(name)

    dimensions = args.dimensions or (LINEAR_DIMENSIONS if linear else [5, 10, 25, 50])
    horizons = args.horizons or (LINEAR_HORIZONS if linear else [10, 25, 50, 100, 250])
    combined = args.sweep in ("all", "paper")
    if combined:
        base.update(phi=0., dt=1., x_sigma=1., initial_std=1., obs_sigma=1., D=10, T=25)

    if combined or args.sweep == "variance":
        variances = args.variances or [10. ** (i / 10.) for i in range(-60, 31)]
        if min(variances) <= 0:
            parser.error("Prior variances must be positive.")
        variance_settings = [
            dict(x_sigma=v**.5, initial_std=v**.5, phi=0., dt=1., D=10, T=10)
            for v in variances
        ]

    if combined or args.sweep == "scaling":
        settings = [dict(D=d) for d in dimensions] + [dict(T=t) for t in horizons]
        if combined:
            settings.extend(variance_settings)
    elif args.sweep == "D":
        settings = [dict(D=d) for d in dimensions]
    elif args.sweep == "T":
        settings = [dict(T=t) for t in horizons]
    elif args.sweep == "mesh":
        settings = [dict(mesh_num=m) for m in args.meshes]
    elif args.sweep == "kappa":
        settings = [dict(kappa=k) for k in args.kappas]
    elif args.sweep == "penalty":
        settings = [dict(lambda_fraction=v) for v in args.fractions]
    elif args.sweep == "variance":
        settings = variance_settings
    else:
        settings = [dict(D=d, T=t, mesh_num=m) for d, t, m in product(dimensions, horizons, args.meshes)]

    if not linear and args.sweep in ("mesh", "grid") and args.sim_mesh is None:
        base["sim_mesh"] = max(args.meshes)

    kernels = args.kernels or ([args.kernel] if args.kernel else None)
    if not kernels:
        kernels = KERNELS if linear else ["cd-pcnl"]
    seeds = args.seeds or [args.seed]
    cases = {}
    for setting, kernel, seed in product(settings, kernels, seeds):
        config = argparse.Namespace(**{**base, **setting, "kernel": kernel, "seed": seed})
        validate(config)
        cases[experiment_name(config)] = config

    if args.i != -1:
        if not 0 <= args.i < len(cases):
            parser.error(f"--i must be between 0 and {len(cases)-1}.")
        return [list(cases.values())[args.i]]
    return list(cases.values())


def command(args):
    module = "experiments.linear" if args.study == "linear" else f"experiments.network_sde.{args.study}"
    cmd = [sys.executable, "-u", "-m", f"{module}.experiment"]
    for name, value in vars(args).items():
        if name in ("study", "dry_run") or value is None:
            continue
        flag = name.replace("_", "-")
        if isinstance(value, list):
            cmd.extend((f"--{flag}", *map(str, value)))
        elif isinstance(value, bool):
            cmd.append(f"--{flag}" if value else f"--no-{flag}")
        else:
            cmd.extend((f"--{flag}", str(value)))
    return cmd


def distribute(study):
    cases = configurations(study)
    print(f"Number of experiments: {len(cases)}", flush=True)
    for i, args in enumerate(cases):
        name = experiment_name(args)
        if completed(Path(args.output) / name, args):
            print(ctext(f"[{i}] Skipping: {name}", "yellow"), flush=True)
            continue
        cmd = command(args)
        action = "Planned" if args.dry_run else "Executing"
        print(ctext(f"[{i}] {action}: {name}", "green"), flush=True)
        if args.dry_run or args.verbose:
            print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)
