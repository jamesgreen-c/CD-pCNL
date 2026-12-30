"""Run configuration and result directories shared by all experiments."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from cd_ssm import KERNELS

LEARNING_STUDIES = ("parameter_estimation", "graph_recovery")


def get_parser(study):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    linear = study == "linear"
    parser.set_defaults(study=study)

    parser.add_argument("--kernel", choices=KERNELS, default="cd-pcnl")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--D", type=int, default=10)
    parser.add_argument("--T", "--steps", type=int, default=25 if linear else 501,
                        help="Number of observation times, including t = 0.")
    parser.add_argument("--dt", type=float, default=1. if linear else .1)
    parser.add_argument("--mesh-num", type=int, default=8 if linear else 4)
    parser.add_argument("--obs-sigma", type=float, default=1. if linear else .1)
    parser.add_argument("--initial-std", type=float, default=None if linear else .5)
    parser.add_argument("--N", type=int, default=31, help="Number of free particles.")
    if linear:
        parser.add_argument("--K", type=int, default=50, help="Independent datasets.")
        parser.add_argument("--M", type=int, default=1000, help="Independent one-step draws per dataset.")
    else:
        parser.add_argument("--M", type=int, default=1, help="Chains with separate random streams.")
        parser.add_argument("--workers", type=int, default=1,
                            help="Maximum chains batched together on the JAX device.")
        parser.add_argument("--thin", type=int, default=1,
                            help="Storage stride for parameter updates, state traces and optional paths.")
        parser.add_argument("--trace-nodes", "--state-trace-nodes", type=int, nargs="+",
                            help="One to three distinct zero-based nodes (default: first three).")
        parser.add_argument("--trace-times", type=int, nargs="+",
                            help="One zero-based observation index per selected node.")
        if study != "state_smoothing":
            parser.add_argument("--trace-em", action=argparse.BooleanOptionalAction, default=False,
                                help="Save compact E-step traces at stored parameter updates.")
        unit = "per parameter update" if study in LEARNING_STUDIES else "for smoothing"
        parser.add_argument("--burnin", type=int, default=100,
                            help=f"Discarded transitions per chain {unit} (default %(default)s).")
        parser.add_argument("--samples", type=int, default=100,
                            help=f"Retained draws per chain {unit} (default %(default)s).")
        parser.add_argument("--saved-paths", type=int, default=0, help="Per chain, final smoothing pass.")
        parser.add_argument("--adapt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--delta", type=float, default=None)
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--backward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pbar", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=str, default="results")
    parser.add_argument("--dry-run", action="store_true")

    if linear:
        parser.add_argument("--phi", type=float, default=0.)
        parser.add_argument("--x-sigma", type=float, default=1.)
    else:
        parser.add_argument("--graph", choices=("fixed", "ring", "erdos-renyi", "block"), default="fixed")
        parser.add_argument("--degree", type=int, default=None)
        parser.add_argument("--kappa", type=float, default=.75)
        parser.add_argument("--drift", choices=("linear", "tanh"), default="tanh")
        parser.add_argument("--diffusion", choices=("constant", "clipped"), default="clipped")
        parser.add_argument("--clip", type=float, default=100.)
        parser.add_argument("--sim-mesh", type=int, default=None)
        parser.add_argument("--initial-alpha", type=float, default=.6,
                            help="Initial diffusion estimate and proposal scale reference.")
        if study in LEARNING_STUDIES:
            parser.set_defaults(burnin=0, samples=5)
            parser.add_argument("--updates", type=int, default=1000,
                                help="Total gradient updates, including graph pilot updates.")
            parser.add_argument("--initial-burnin", type=int, default=100,
                                help="One-time warm-up before the first update.")
            parser.add_argument("--final-burnin", type=int, default=100,
                                help="Discarded draws in the final fixed-parameter pass.")
            parser.add_argument("--final-samples", type=int, default=200,
                                help="Retained draws in the final fixed-parameter pass.")
            parser.add_argument("--lr", type=float, default=1e-3,
                                help="Initial Adam learning rate.")
            parser.add_argument("--max-grad-norm", type=float, default=10.,
                                help="Global gradient clipping threshold before Adam.")
            parser.add_argument("--decay-steps", type=int,
                                help="Number of updates per exponential learning-rate decay period.")
            parser.add_argument("--decay-rate", type=float,
                                help="Learning rate multiplier per decay period.")
            parser.add_argument("--initial-mu", type=float, default=1.)
        if study == "graph_recovery":
            parser.add_argument("--pilot-updates", type=int, help="Default: first 25%% of updates.")
            parser.add_argument("--lambda-fraction", type=float, default=.1)
            parser.add_argument("--lasso-power", type=float, default=1.)
    return parser


def validate(args):
    for name, value in vars(args).items():
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")
    for name in ("D", "N", "M", "K", "samples", "mesh_num", "dt", "obs_sigma", "batch_size",
                 "x_sigma", "initial_mu", "initial_alpha", "updates", "final_samples", "lr", "max_grad_norm", "clip"):
        if getattr(args, name, 1) <= 0:
            raise ValueError(f"{name} must be positive.")
    if not 0 <= args.seed < 2**32:
        raise ValueError("Need an unsigned 32-bit seed.")
    if args.study == "linear":
        if args.T < 1:
            raise ValueError("Need T >= 1.")
    else:
        if args.T < 2 or args.burnin < 0:
            raise ValueError("Need T >= 2 and non-negative burnin.")
        if args.workers < 1 or args.thin < 1:
            raise ValueError("--workers and --thin must be positive.")
        args.workers = min(args.workers, args.M)
        nodes = args.trace_nodes if args.trace_nodes is not None else range(min(3, args.D))
        if not 1 <= len(nodes) <= 3 or len(set(nodes)) != len(nodes) or min(nodes) < 0 or max(nodes) >= args.D:
            raise ValueError("--trace-nodes requires one to three distinct indices in [0, D).")
        if args.trace_times is not None and (
                len(args.trace_times) != len(nodes) or min(args.trace_times) < 0 or max(args.trace_times) >= args.T):
            raise ValueError("--trace-times needs one observation index in [0, T) per trace node.")
        if args.saved_paths < 0 or args.saved_paths > getattr(args, "final_samples", args.samples):
            raise ValueError("--saved-paths must fit in the final smoothing sample budget.")
        if args.study in LEARNING_STUDIES:
            if min(args.initial_burnin, args.final_burnin) < 0:
                raise ValueError("Initial and final burn-in must be non-negative.")
            if (args.decay_steps is None) != (args.decay_rate is None):
                raise ValueError("Specify both --decay-steps and --decay-rate.")
            if args.decay_steps is not None and (args.decay_steps < 1 or not 0 < args.decay_rate <= 1):
                raise ValueError("Use positive decay steps and a decay rate in (0, 1].")
            if args.study == "graph_recovery":
                if args.pilot_updates is None:
                    args.pilot_updates = max(1, args.updates // 4)
                if not 0 < args.pilot_updates < args.updates:
                    raise ValueError("Graph recovery requires 0 < pilot updates < total updates.")
    if args.rho is not None and not 0 <= args.rho < 1:
        raise ValueError("Need 0 <= rho < 1.")
    if args.delta is not None and args.delta <= 0:
        raise ValueError("Need delta > 0.")

    if args.study == "linear":
        if args.phi < 0:
            raise ValueError("Use phi >= 0.")
        if args.initial_std is None:
            if args.phi == 0.:
                args.initial_std = args.x_sigma * np.sqrt(args.dt)
            else:
                args.initial_std = args.x_sigma / np.sqrt(2. * args.phi)
    else:
        if args.degree is None:
            args.degree = min(2, args.D - 1)
        if args.D < 2 or not 0 <= args.degree < args.D:
            raise ValueError("Network models require D >= 2 and 0 <= degree < D.")
        if not 0. < args.kappa < 1.:
            raise ValueError("Use 0 < kappa < 1.")
        if args.sim_mesh is None:
            args.sim_mesh = args.mesh_num
        if args.sim_mesh <= 0 or args.sim_mesh % args.mesh_num:
            raise ValueError("--sim-mesh must be a positive multiple of --mesh-num.")
        if args.dt / args.mesh_num >= 1. / 2.4:
            raise ValueError("Decrease --dt or increase --mesh-num to resolve the network drift.")
        if args.study == "graph_recovery":
            if not 0. < args.lambda_fraction <= 1. or not 0. < args.lasso_power <= 4.:
                raise ValueError("Use 0 < lambda-fraction <= 1 and 0 < lasso-power <= 4.")
    if not np.isfinite(args.initial_std) or args.initial_std <= 0:
        raise ValueError("Need initial-std > 0.")
    return args


def run_configuration(args):
    ignored = {"output", "dry_run", "pbar", "verbose"}
    config = {k: v for k, v in vars(args).items() if k not in ignored}
    config["protocol_version"] = 3 if args.study in LEARNING_STUDIES else 2
    return config


def experiment_name(args):
    config = json.dumps(run_configuration(args), sort_keys=True).encode()
    digest = hashlib.sha256(config).hexdigest()[:10]
    return f"{args.study}/{args.kernel},D={args.D},seed={args.seed},{digest}"


def completed(path, args):
    if not path.exists():
        return False
    if not all((path / name).is_file() for name in ("config.json", "metrics.json", "data.npz")):
        raise FileExistsError(f"Incomplete directory at {path}. Choose a new --output.")
    config = json.loads((path / "config.json").read_text())
    if config != run_configuration(args):
        raise FileExistsError(f"Configuration mismatch at {path}.")
    return True


def save_results(path, args, metrics, data):
    """Only publish a result directory once all three files have been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        root = Path(tmp)
        for name, obj in (("config", run_configuration(args)), ("metrics", metrics)):
            content = json.dumps(obj, indent=4, sort_keys=True, allow_nan=False)
            (root / f"{name}.json").write_text(content + "\n")

        np.savez_compressed(root / "data.npz", **data)
        os.rename(root, path)


def run(args, experiment):
    args = validate(args)
    path = Path(args.output) / experiment_name(args)
    if args.verbose:
        print(f"Executing: {path}", flush=True)

    if completed(path, args):
        print("Skipping completed run.", flush=True)
        return
    
    if args.dry_run:
        print(json.dumps(run_configuration(args), sort_keys=True), flush=True)
        return

    import jax
    jax.config.update("jax_enable_x64", True)
    if args.verbose:
        print(f"Device: {jax.devices()[0]}", flush=True)
    start = perf_counter()
    metrics, data = experiment(args)
    metrics["elapsed_seconds"] = perf_counter() - start
    metrics["jax_version"] = jax.__version__
    metrics["device"] = str(jax.devices()[0])
    save_results(path, args, metrics, data)
    if args.verbose:
        print(json.dumps(metrics, indent=4), flush=True)
        print(f"Saved results to: {path}", flush=True)
