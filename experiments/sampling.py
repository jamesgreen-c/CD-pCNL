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


def make_blocks(args, ys, times, get_model, adapt_steps):
    """Compiled chain initialisation and exactly sized blocks, shared by both loops."""
    ys, times = jnp.asarray(ys), jnp.asarray(times)
    target = .3 if args.kernel == "pcn" else .5

    def kernel(theta):
        return get_kernel(
            args.kernel, get_model(theta), ys, times, args.obs_sigma,
            args.N, args.mesh_num, args.backward
        )

    def initialise(key, xs, theta):
        init, _ = kernel(theta)
        return init(key, xs)

    def sample_block(carry, theta, length):
        _, step = kernel(theta)

        def body(carry, _):
            key, state, delta, rho, i = carry
            key, step_key = jax.random.split(key)
            state, rate, valid = step(step_key, state, delta, rho)

            # A single scale controls both local moves during warm-up.
            # All retained draws use a fixed kernel.
            if args.adapt and args.kernel != "csmc":
                gain = 1.5 / (1. + i / 10.)**.6
                change = jnp.where(i < adapt_steps, gain * (rate - target), 0.)
                if args.kernel != "pcn":
                    delta = jnp.clip(delta * jnp.exp(change), 1.e-10, 1.e2)
                rho = jnp.clip(1. - (1. - rho) * jnp.exp(change), 0., 1. - 1.e-12)

            carry = key, state, delta, rho, i + 1
            return carry, (state[0], rate, valid, delta, rho)

        return jax.lax.scan(body, carry, xs=None, length=length)

    # Batch the independent chain axis only. Each lane has its own random
    # stream, reference trajectory, ancestry and warm-up adaptation.
    init_group = jax.jit(jax.vmap(initialise, in_axes=(0, 0, None)))
    step_group = jax.jit(jax.vmap(sample_block, in_axes=(0, None, None)), static_argnums=2)
    return init_group, step_group


def trace_indices(args):
    nodes = np.asarray(args.trace_nodes or list(range(min(3, args.D))))
    if args.trace_times is None:
        time_indices = np.rint(np.array([.05, .50, .95])[:len(nodes)] * (args.T - 1)).astype(int)
    else:
        time_indices = np.asarray(args.trace_times)
    mesh_indices = time_indices * args.mesh_num
    return nodes, time_indices, mesh_indices


def make_sampler(args, ys, times, get_model, *, blocks=None):
    """Final fixed-parameter smoothing, with bounded storage for full paths."""
    ys = jnp.asarray(ys)
    batch_size = min(args.batch_size, args.samples + args.burnin)
    delta_0, rho_0 = initial_scales(args)
    if blocks is None:
        init_group, step_group = make_blocks(args, ys, times, get_model, args.burnin)
        offset = 0
    else:
        # Reuse the training executables with the adaptation counter past warm-up.
        init_group, step_group = blocks
        offset = args.initial_burnin
    nodes, time_indices, mesh_indices = trace_indices(args)
    total = args.burnin + args.samples
    # Restart the storage stride at the burn-in boundary so there is always
    # at least one retained trace value, even for a large stride.
    iterations = np.r_[np.arange(0, args.burnin, args.thin),
                       np.arange(args.burnin, total, args.thin)]

    def sample(key, starting_paths, theta, bars, scales=None):
        """Stream bounded groups of chains through one shared JAX runtime."""
        rates = np.empty((args.M, total))
        final_paths = np.empty_like(starting_paths)
        state_trace = np.empty((args.M, len(iterations), len(nodes)), dtype=starting_paths.dtype)
        path_sum = np.zeros_like(starting_paths[0])
        square_sum = np.zeros_like(path_sum)
        jumps = np.empty((args.M, args.samples))
        path_jumps = np.empty_like(jumps)
        traces = np.empty_like(jumps)
        deltas = np.empty_like(rates)
        rhos = np.empty_like(rates)
        saved_steps = iterations[iterations >= args.burnin]
        saved_steps = saved_steps[len(saved_steps) - min(args.saved_paths, len(saved_steps)):]
        saved = np.empty((args.M, len(saved_steps), *path_sum.shape), dtype=starting_paths.dtype)
        elapsed = 0.
        chain_keys = jax.random.split(key, args.M)
        for lo in range(0, args.M, args.workers):
            hi = min(lo + args.workers, args.M)
            group = slice(lo, hi)
            keys = jax.vmap(jax.random.split)(chain_keys[group])
            init_keys, step_keys = keys[:, 0], keys[:, 1]
            previous = starting_paths[group]
            state = init_group(init_keys, jnp.asarray(previous), theta)
            delta, rho = ((jnp.full(hi-lo, delta_0, ys.dtype), jnp.full(hi-lo, rho_0, ys.dtype))
                          if scales is None else (scales[0][group], scales[1][group]))
            carry = (step_keys, state, delta, rho, jnp.full(hi-lo, offset, jnp.int32))
            lengths = {batch_size, total % batch_size} - {0}
            execute = {n: step_group.lower(carry, theta, n).compile() for n in lengths}
            jax.block_until_ready(carry)
            for start in range(0, total, batch_size):
                stop = min(start + batch_size, total)
                count = stop - start
                tic = perf_counter()
                carry, outputs = execute[count](carry, theta)
                jax.block_until_ready(outputs)
                elapsed += perf_counter() - tic
                paths, rate, valid, delta, rho = jax.device_get(outputs)
                good = valid[:, :count].all(axis=1) & np.isfinite(paths[:, :count]).all(axis=(1, 2, 3))
                if not good.all():
                    m = lo + np.flatnonzero(~good)[0]
                    raise FloatingPointError(f"Non-finite particle update in chain {m}, block {start}.")

                rates[group, start:stop] = rate[:, :count]
                a, b = np.searchsorted(iterations, (start, stop))
                local = iterations[a:b] - start
                state_trace[group, a:b] = paths[:, local[:, None], mesh_indices, nodes]
                deltas[group, start:stop] = delta[:, :count]
                rhos[group, start:stop] = rho[:, :count]
                if len(saved_steps):
                    a, b = np.searchsorted(saved_steps, (start, stop))
                    saved[group, a:b] = paths[:, saved_steps[a:b] - start]
                first = max(args.burnin - start, 0)
                if first < count:
                    idx = slice(start + first - args.burnin, stop - args.burnin)
                    for lane, m in enumerate(range(lo, hi)):
                        kept = paths[lane, first:count]
                        before = previous[lane] if first == 0 else paths[lane, first - 1]
                        jumps[m, idx], path_jumps[m, idx] = jumping_distances(kept, before, args.mesh_num)
                        traces[m, idx] = kept[:, (args.T // 2) * args.mesh_num, 0]
                        path_sum += kept.sum(axis=0)
                        square_sum += (kept**2).sum(axis=0)
                previous = paths[:, count - 1].copy()
                for bar in bars[group]:
                    bar.update(count)
            final_paths[group] = previous

        results = dict(rates=rates)
        results.update(state_trace=state_trace, trace_nodes=nodes, trace_times=time_indices,
                       trace_iterations=iterations)
        draws = args.M * args.samples
        mean = path_sum / draws
        results.update(
            mean_path=mean,
            std_path=np.sqrt(np.maximum(square_sum / draws - mean**2, 0.)),
            endpoint_jumps=jumps,
            path_jumps=path_jumps,
            trace=traces,
            deltas=deltas,
            rhos=rhos,
            kernel_seconds=elapsed,
            kernel_evaluations=args.M * total,
        )
        if len(saved_steps):
            results.update(paths=saved, path_iterations=saved_steps)
        return final_paths, results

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
