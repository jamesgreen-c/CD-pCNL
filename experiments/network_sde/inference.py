"""State smoothing, parameter estimation and directed graph recovery."""
from contextlib import ExitStack
from time import perf_counter

import jax
import numpy as np
from tqdm import tqdm

from experiments import sampling
from experiments.network_sde import estimation, model
from experiments.network_sde.model import Parameters


def fit(args, ys, times, known_graph=None, known_theta=None):
    """
    State smoothing uses the known graph and model parameters.
    Parameter estimation uses only the edge mask. Graph recovery starts
    with every off-diagonal coefficient free.
    The truth is never passed to an unknown-parameter update.
    """
    D = ys.shape[1]
    h = args.dt / args.mesh_num
    key = jax.random.PRNGKey(args.seed)
    sample = sampling.make_sampler(args, ys, times, lambda theta: model.get_dynamics(theta, args))

    paths = np.repeat(model.initialise_path(ys, args.mesh_num)[None], args.M, axis=0)
    fit_graph = known_graph is None
    if fit_graph:
        adjacency = ~np.eye(D, dtype=bool)
    else:
        adjacency = known_graph.copy()

    if known_theta is None:
        theta = Parameters(
            np.full(D, args.initial_mu), np.zeros((D, D)), np.full(D, args.initial_alpha)
        )
        iterations = args.iterations
    else:
        theta = known_theta
        iterations = 0

    pilot = args.pilot_iterations if fit_graph else 0
    updates = pilot + iterations
    total = (updates + 1) * (args.burnin + args.samples)
    history = [theta]
    conditions, factors, rates = [], [], []
    diagnostics = {}
    start = perf_counter()

    update_seconds = [0.]
    with ExitStack() as stack:
        bars = [stack.enter_context(tqdm(
            total=total, position=m, disable=not args.pbar, dynamic_ncols=True,
            desc=f"{args.kernel} | chain {m+1}"
        )) for m in range(args.M)]

        def phase(label):
            for m, bar in enumerate(bars):
                bar.set_description(f"{args.kernel} | chain {m+1} | {label}")

        for iteration in range(updates):
            stats = None

            def accumulate(batch):
                nonlocal stats
                batch_stats = estimation.sufficient_statistics(
                    batch, h, args.drift, args.diffusion, args.clip
                )
                stats = estimation.combine_statistics(stats, batch_stats)

            phase(f"EM {iteration+1}/{updates}")
            key, sample_key = jax.random.split(key)
            paths, draws = sample(sample_key, paths, theta, bars, accumulate)
            if args.trace_em:
                if iteration == 0:
                    diagnostics["em_state_trace"] = np.empty(
                        (updates, *draws["state_trace"].shape), dtype=draws["state_trace"].dtype
                    )
                diagnostics["em_state_trace"][iteration] = draws["state_trace"]
            rates.append(draws["rates"][:, args.burnin:].mean())
            stats = estimation.mean_statistics(stats, args.samples * args.M)

            theta, condition, factor = estimation.fit_parameters(stats, adjacency, args.drift, h)
            if iteration + 1 == pilot:
                # Select once. Refit without shrinkage on this support, then
                # run the remaining E-steps with the reduced model.
                diagnostics["B_pilot"] = theta.B
                diagnostics["mu_pilot"] = theta.mu
                diagnostics["alpha_pilot"] = theta.alpha
                adjacency, lasso = estimation.adaptive_lasso(
                    stats, theta, h, args.lambda_fraction, args.lasso_power
                )
                diagnostics.update(lasso)
                theta, condition, factor = estimation.fit_parameters(stats, adjacency, args.drift, h)

            history.append(theta)
            conditions.append(condition)
            factors.append(factor)
            update_seconds.append(perf_counter() - start)
            for bar, chain_rates in zip(bars, draws["rates"]):
                bar.set_postfix(move=f"{chain_rates[args.burnin:].mean():.3f}", edges=int(adjacency.sum()))
            del draws

        # Recompute the smoothing distribution at the final parameter estimate.
        phase("smoothing")
        key, sample_key = jax.random.split(key)
        _, results = sample(sample_key, paths, theta, bars)

    results.update(diagnostics)
    results.update(
        A_fit=adjacency,
        mu_fit=theta.mu,
        B_fit=theta.B,
        alpha_fit=theta.alpha,
        mu_history=np.stack([item.mu for item in history]),
        B_history=np.stack([item.B for item in history]),
        alpha_history=np.stack([item.alpha for item in history]),
        gram_condition=np.asarray(conditions),
        stability_scale=np.asarray(factors),
        em_move_rate=np.asarray(rates),
        em_elapsed_seconds=np.asarray(update_seconds),
        inference_seconds=perf_counter() - start,
    )
    return results


def evaluate(args, results, xs, A, theta):
    """Use synthetic truth only for post-fit evaluation."""
    metrics = sampling.sampler_metrics(results, args)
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
            max_condition=float(results["gram_condition"].max()),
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
