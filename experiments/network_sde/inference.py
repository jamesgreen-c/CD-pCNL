"""State smoothing, stochastic gradient EM and directed graph recovery."""
from argparse import Namespace
from contextlib import ExitStack
from time import perf_counter

import jax
import numpy as np
from tqdm import tqdm

from experiments import sampling
from experiments.network_sde import estimation, model


def smoothing_args(args):
    """Keep the final fixed-target chain budget separate from E-step sampling."""
    if args.study == "state_smoothing":
        return args
    return Namespace(**{**vars(args), "burnin": args.final_burnin, "samples": args.final_samples,
                        "adapt": False})


def fit(args, ys, times, known_graph=None, known_theta=None):
    key = jax.random.PRNGKey(args.seed)
    paths = np.repeat(model.initialise_path(ys, args.mesh_num)[None], args.M, axis=0)
    adjacency = ~np.eye(args.D, dtype=bool) if known_graph is None else known_graph.copy()
    start = perf_counter()
    scales = blocks = None
    if known_theta is None:
        from experiments.network_sde.config import Config
        from experiments.network_sde.training import Trainer

        trainer = Trainer(args, Config.from_args(args), ys, times)
        blocks = trainer.initialise, trainer.sample_block
        key, train_key = jax.random.split(key)
        theta, adjacency, paths, scales, diagnostics = trainer.fit(train_key, paths, adjacency)
    else:
        theta = known_theta
        diagnostics = dict(mu_history=theta.mu[None], B_history=theta.B[None],
                           alpha_history=theta.alpha[None], em_elapsed_seconds=np.array([0.]),
                           em_move_rate=np.empty(0), stability_scale=np.empty(0), gram_condition=np.empty(0))

    final = smoothing_args(args)
    sample = sampling.make_sampler(final, ys, times, lambda p: model.get_dynamics(p, final), blocks=blocks)
    _, sample_key = jax.random.split(key)
    with ExitStack() as stack:
        bars = []
        if known_theta is not None:
            bars = [stack.enter_context(tqdm(
                total=final.burnin + final.samples, position=m, disable=not args.pbar,
                dynamic_ncols=True, desc=f"{args.kernel} | chain {m+1} | smoothing"
            )) for m in range(args.M)]
        elif args.pbar:
            tqdm.write(f"Final smoothing at fixed parameters ({final.burnin} burn-in, "
                       f"{final.samples} draws per chain)")
        _, results = sample(sample_key, paths, theta, bars, scales=scales)

    results.update(diagnostics)
    results.update(A_fit=adjacency, mu_fit=theta.mu, B_fit=theta.B, alpha_fit=theta.alpha,
                   inference_seconds=perf_counter() - start)
    return results


def evaluate(args, results, xs, A, theta):
    """Use synthetic truth only for post-fit evaluation."""
    metrics = sampling.sampler_metrics(results, smoothing_args(args))
    mean = results["mean_path"]
    error = mean - xs
    metrics.update(
        state_rmse=float(np.sqrt(np.mean(error[::args.mesh_num]**2))),
        path_rmse=float(np.sqrt(np.mean(error**2))),
        obs_rmse=float(np.sqrt(np.mean((results["ys"] - xs[::args.mesh_num])**2))),
        horizon=float(results["times"][-1]),
        edges=int(A.sum()),
        graph_over_time=float((args.D + A.sum()) / results["times"][-1]),
        true_margin=float(theta.mu.min() - np.linalg.norm(theta.B, 2)),
    )

    if args.study != "state_smoothing":
        metrics.update(
            mu_rmse=float(np.sqrt(np.mean((results["mu_fit"] - theta.mu)**2))),
            alpha_rmse=float(np.sqrt(np.mean((results["alpha_fit"] - theta.alpha)**2))),
            B_rmse=float(np.sqrt(np.mean((results["B_fit"] - theta.B)**2))),
            updates=args.updates,
            learning_seconds=float(results["em_elapsed_seconds"][-1]),
            training_transitions=args.M * (args.initial_burnin + args.updates * (args.burnin + args.samples)),
            final_loss=float(results["em_loss"][-1]),
            projected_updates=int(np.sum(results["stability_scale"] < 1.)),
        )
        if A.any():
            error_B = (results["B_fit"] - theta.B)[A]
            metrics["edge_rmse"] = float(np.sqrt(np.mean(error_B**2)))

    if args.study == "graph_recovery":
        metrics.update(estimation.graph_metrics(A, results["A_fit"]))
        metrics["estimated_edges"] = int(results["A_fit"].sum())

    return metrics


def experiment(args):
    times = np.arange(args.T) * args.dt
    xs, ys, A, theta = model.get_data(args)

    if args.study == "state_smoothing":
        results = fit(args, ys, times, known_graph=A, known_theta=theta)
    elif args.study == "parameter_estimation":
        results = fit(args, ys, times, known_graph=A)
    elif args.study == "graph_recovery":
        results = fit(args, ys, times)
    else:
        raise ValueError(f"Unknown network experiment: {args.study}")

    results.update(
        ys=ys, times=times, true_path=xs, A_true=A, mu_true=theta.mu,
        B_true=theta.B, alpha_true=theta.alpha,
    )
    return evaluate(args, results, xs, A, theta), results
