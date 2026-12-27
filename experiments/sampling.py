"""
Shared MCMC loop. Process consecutive draws in small batches and retain
only the summaries, selected paths and scalar traces.
"""
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from cd_ssm.kernels import get_kernel


def initial_scales(args):
    """Dimension-dependent starting values. Explicit --delta and --rho win."""
    D = args.D
    if args.study == "linear":
        process_sd = args.x_sigma
    else:
        process_sd = args.initial_alpha

    variance = process_sd**2 * args.dt
    local_var = 1. / (2. / variance + 1. / args.obs_sigma**2)
    power = 1/3 if args.kernel == "cd-pcnl" else 1.
    delta = 2. * local_var / D**power
    rho = 1. - .5 / D**.2

    if args.kernel == "pcn":
        if args.study == "linear" and args.phi == 0.:
            variance = args.initial_std**2 + variance * (args.T-1) / 2
        else:
            variance = args.initial_std**2
        size = 2. * args.obs_sigma**2 / (args.T * D * variance)
        rho = 1. - min(size, .95)

    if args.delta is not None:
        delta = args.delta
    if args.rho is not None:
        rho = args.rho
    return delta, rho


def jumping_distances(paths, previous, num):
    """
    Squared Euclidean endpoint jumps averaged over observation times.
    Also return the time-averaged trapezoidal integral on the physical mesh.
    """
    dx = np.diff(paths, axis=0, prepend=previous[None])
    squared = np.sum(dx**2, axis=-1)
    endpoints = squared[:, ::num].mean(axis=1)
    integral = squared[:, 1:-1].sum(axis=1) + .5 * (squared[:, 0] + squared[:, -1])
    return endpoints, integral / (squared.shape[1] - 1)


def make_sampler(args, ys, times, get_model):
    """
    Construct a JIT-compiled block. Model parameters are dynamic inputs,
    so successive Monte Carlo E-steps can reuse the same compilation.
    """
    ys = jnp.asarray(ys)
    times = jnp.asarray(times)
    batch_size = min(args.batch_size, args.samples + args.burnin)
    target = .3 if args.kernel == "pcn" else .5
    delta_0, rho_0 = initial_scales(args)

    def kernel(theta):
        return get_kernel(
            args.kernel, get_model(theta), ys, times, args.obs_sigma,
            args.N, args.mesh_num, args.backward
        )

    @jax.jit
    def initialise(key, xs, theta):
        init, _ = kernel(theta)
        return init(key, xs)

    @jax.jit
    def sample_block(carry, theta):
        _, step = kernel(theta)

        def body(carry, _):
            key, state, delta, rho, i = carry
            key, step_key = jax.random.split(key)
            state, rate, valid = step(step_key, state, delta, rho)

            # A single scale controls both local moves during warm-up.
            # All retained draws use a fixed kernel.
            if args.adapt and args.kernel != "csmc":
                gain = 1.5 / (1. + i / 10.)**.6
                change = jnp.where(i < args.burnin, gain * (rate - target), 0.)
                if args.kernel != "pcn":
                    delta = jnp.clip(delta * jnp.exp(change), 1.e-10, 1.e2)
                rho = jnp.clip(1. - (1. - rho) * jnp.exp(change), 0., 1. - 1.e-12)

            carry = key, state, delta, rho, i + 1
            return carry, (state[0], rate, valid, delta, rho)

        return jax.lax.scan(body, carry, xs=None, length=batch_size)

    def sample(key, starting_paths, theta, pbar, accumulate=None):
        """
        Run independent chains sequentially. A callback can accumulate
        sufficient statistics without retaining a full history of paths.
        """
        total = args.burnin + args.samples
        path_sum = np.zeros_like(starting_paths[0])
        square_sum = np.zeros_like(path_sum)
        jumps = np.empty((args.M, args.samples))
        path_jumps = np.empty_like(jumps)
        traces = np.empty_like(jumps)
        rates = np.empty((args.M, total))
        deltas = np.empty_like(rates)
        rhos = np.empty_like(rates)
        final_paths = []
        saved_paths = []
        elapsed = 0.

        for m, chain_key in enumerate(jax.random.split(key, args.M)):
            init_key, step_key = jax.random.split(chain_key)
            previous = starting_paths[m]
            # Re-encode under the new alpha at every parameter update.
            state = initialise(init_key, jnp.asarray(previous), theta)
            carry = step_key, state, jnp.asarray(delta_0, ys.dtype), jnp.asarray(rho_0, ys.dtype), jnp.int32(0)

            # Compilation and device initialisation are excluded from kernel timing.
            execute = sample_block.lower(carry, theta).compile()
            jax.block_until_ready(state)
            for start in range(0, total, batch_size):
                stop = min(start + batch_size, total)
                count = stop - start
                tic = perf_counter()
                carry, outputs = execute(carry, theta)
                jax.block_until_ready(outputs)
                elapsed += perf_counter() - tic
                paths, rate, valid, delta, rho = jax.device_get(outputs)
                if not valid[:count].all() or not np.isfinite(paths[:count]).all():
                    raise FloatingPointError(f"Non-finite particle update in chain {m}, block {start}.")

                rates[m, start:stop] = rate[:count]
                deltas[m, start:stop] = delta[:count]
                rhos[m, start:stop] = rho[:count]

                first = max(args.burnin - start, 0)
                if first < count:
                    kept = paths[first:count]
                    before = previous if first == 0 else paths[first - 1]
                    idx = slice(start + first - args.burnin, stop - args.burnin)
                    jumps[m, idx], path_jumps[m, idx] = jumping_distances(kept, before, args.mesh_num)
                    traces[m, idx] = kept[:, (args.T // 2) * args.mesh_num, 0]
                    path_sum += kept.sum(axis=0)
                    square_sum += (kept**2).sum(axis=0)

                    if accumulate is not None:
                        accumulate(kept)
                    n_save = min(len(kept), max(0, args.saved_paths - idx.start))
                    if n_save:
                        saved_paths.extend(kept[:n_save].copy())

                previous = paths[count - 1].copy()
                pbar.update(count)

            final_paths.append(previous)

        draws = args.M * args.samples
        mean = path_sum / draws
        variance = np.maximum(square_sum / draws - mean**2, 0.)
        results = dict(
            mean_path=mean,
            std_path=np.sqrt(variance),
            endpoint_jumps=jumps,
            path_jumps=path_jumps,
            trace=traces,
            rates=rates,
            deltas=deltas,
            rhos=rhos,
            kernel_seconds=elapsed,
            kernel_evaluations=args.M * batch_size * int(np.ceil(total / batch_size)),
        )
        if saved_paths:
            results["paths"] = np.asarray(saved_paths).reshape(args.M, -1, *mean.shape)
        return np.asarray(final_paths), results

    return sample


def sampler_metrics(results, args):
    jumps = results["endpoint_jumps"]
    steps = int(results["kernel_evaluations"])
    seconds = float(results["kernel_seconds"])

    return dict(
        esjd=float(jumps.mean()),
        path_esjd=float(results["path_jumps"].mean()),
        esjd_per_dim=float(jumps.mean() / args.D),
        move_rate=float(results["rates"][:, args.burnin:].mean()),
        delta=float(results["deltas"][:, -1].mean()),
        rho=float(results["rhos"][:, -1].mean()),
        kernel_seconds=seconds,
        seconds_per_step=seconds / steps,
        esjd_per_second=float(jumps.mean() * steps / seconds),
    )
