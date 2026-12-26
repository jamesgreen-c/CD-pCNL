"""Independent, stationary one-step ESJD estimates for the linear diffusion."""
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from cd_ssm.kernels import get_kernel
from cd_ssm.utils.common import force_move
from cd_ssm.utils.resamplings import killing
from experiments.linear.model import get_data, get_dynamics, kalman_smoother, transition_params
from experiments.utils import get_parser, run


def scales(args):
    """Unit-base endpoint scaling and the existing path correlation rules."""
    delta = args.D ** (-1/3 if args.kernel == "cd-pcnl" else -1.)
    if args.kernel == "pcn":
        variance = args.initial_std**2
        if args.phi == 0.:
            variance += args.x_sigma**2 * args.dt * (args.T - 1) / 2
        rho = 1. - min(2. * args.obs_sigma**2 / (args.T * args.D * variance), .95)
    else:
        rho = 1. - .5 / args.D**.2
    return (delta if args.delta is None else args.delta,
            rho if args.rho is None else args.rho)


def draw_path(key, smoother, times, phi, sigma, num):
    """Exact FFBS at observation times, then conditional OU draws on the mesh."""
    mean, var, (offsets, gains, cond_var) = smoother
    T, D = mean.shape
    noise = jax.random.normal(key, ((T-1)*num + 1, D), dtype=mean.dtype)
    last = mean[-1] + jnp.sqrt(var[-1]) * noise[-1]
    if T == 1:
        return last[None]

    def backward(right, inputs):
        offset, gain, variance, eps = inputs
        x = offset + gain * right + jnp.sqrt(variance) * eps
        return x, x

    _, left = jax.lax.scan(backward, last, (offsets, gains, cond_var, noise[:T-1]), reverse=True)
    endpoints = jnp.concatenate((left, last[None]))
    if num == 1:
        return endpoints

    # Conditional on the endpoints, bridge intervals are independent.
    h = jnp.diff(times) / num
    A, Q = transition_params(phi, sigma, h, jnp)
    interior_noise = noise[T-1:-1].reshape(num-1, T-1, D)

    def bridge_step(x, inputs):
        remaining, eps = inputs
        F, V = transition_params(phi, sigma, remaining * h, jnp)
        denom = F**2 * Q + V
        loc = (A * V / denom)[:, None] * x + (Q * F / denom)[:, None] * endpoints[1:]
        draw = loc + jnp.sqrt(Q * V / denom)[:, None] * eps
        return draw, draw

    _, middle = jax.lax.scan(bridge_step, left, (jnp.arange(num-1, 0, -1), interior_noise))
    segments = jnp.concatenate((left[:, None], middle.swapaxes(0, 1)), axis=1)
    return jnp.concatenate((segments.reshape(-1, D), last[None]))


def make_batches(args, times):
    """Compile once per shape. Data, Gaussian conditionals and keys are dynamic."""
    model = get_dynamics(args.phi, args.x_sigma, args.initial_std)
    delta, rho = scales(args)
    num = args.mesh_num

    def initialise(ys, smoother, keys):
        init, _ = get_kernel(args.kernel, model, ys, times, args.obs_sigma, args.N, num,
                             args.backward, resampling_func=killing, ancestor_move_func=force_move)

        def draw(key):
            path_key, encode_key = jax.random.split(key)
            path = draw_path(path_key, smoother, times, args.phi, args.x_sigma, num)
            return init(encode_key, path)

        return jax.vmap(draw)(keys)

    def update(ys, states, keys):
        _, step = get_kernel(args.kernel, model, ys, times, args.obs_sigma, args.N, num,
                             args.backward, resampling_func=killing, ancestor_move_func=force_move)

        def once(key, state):
            new, rate, valid = step(key, state, delta, rho)
            squared = jnp.sum((new[0] - state[0])**2, axis=-1)
            if args.T == 1:
                path_jump = squared[0]
            else:
                path_jump = (.5 * (squared[0] + squared[-1]) + squared[1:-1].sum()) / (len(squared)-1)
            return squared[::num], path_jump, rate, valid

        return jax.vmap(once)(keys, states)

    return jax.jit(initialise), jax.jit(update)


def experiment(args):
    times = np.arange(args.T, dtype=float) * args.dt
    initialise, update = make_batches(args, jnp.asarray(times))
    seeds = np.random.SeedSequence(args.seed).spawn(args.K)
    root = jax.random.key(args.seed)
    jumps = np.zeros((args.K, args.T))
    path_jumps = np.zeros(args.K)
    rates = np.zeros(args.K)
    independent = np.empty(args.K)
    durations = np.zeros(args.K)
    batch = min(args.M, args.batch_size)
    compiled = {}

    with tqdm(total=args.K * args.M, desc=args.kernel, disable=not args.pbar) as bar:
        for k, seed in enumerate(seeds):
            _, ys = get_data(seed, args.D, times, args.phi, args.x_sigma, args.obs_sigma, args.initial_std)
            smoother = kalman_smoother(ys, times, args.phi, args.x_sigma, args.obs_sigma, args.initial_std)
            independent[k] = 2. * args.D * smoother[1].mean()
            ys, smoother = jax.device_put((ys, smoother))
            # Index keys by dataset and replicate, independently of kernel and batch size.
            keys = jax.random.split(jax.random.fold_in(root, k), (args.M, 2))
            for start in range(0, args.M, batch):
                sample_keys = keys[start:start + batch]
                size = len(sample_keys)
                states = initialise(ys, smoother, sample_keys[:, 0])
                step_keys = sample_keys[:, 1]
                if size not in compiled:
                    compiled[size] = update.lower(ys, states, step_keys).compile()
                jax.block_until_ready((states, step_keys, ys))
                tic = perf_counter()
                out = compiled[size](ys, states, step_keys)
                jax.block_until_ready(out)
                durations[k] += perf_counter() - tic
                dx, path, rate, valid = jax.device_get(out)
                if not (valid.all() and np.isfinite(dx).all() and np.isfinite(path).all()):
                    raise FloatingPointError(f"Non-finite transition in dataset {k}, batch at {start}.")
                jumps[k] += dx.sum(axis=0)
                path_jumps[k] += path.sum()
                rates[k] += rate.sum()
                bar.update(size)

    jumps /= args.M
    path_jumps /= args.M
    rates /= args.M
    per_dataset = jumps.mean(axis=1)
    seconds = float(durations.sum())
    count = args.K * args.M
    delta, rho = scales(args)
    metrics = dict(
        esjd=float(per_dataset.mean()), esjd_per_dim=float(per_dataset.mean() / args.D),
        path_esjd=float(path_jumps.mean()), move_rate=float(rates.mean()),
        independent_esjd=float(independent.mean()), kernel_seconds=seconds,
        seconds_per_step=seconds / count, esjd_per_second=float(per_dataset.mean() * count / seconds),
        transitions=count,
    )
    if args.K > 1:
        metrics["esjd_se"] = float(per_dataset.std(ddof=1) / np.sqrt(args.K))
    if args.kernel in ("cd-pcn", "cd-pcnl"):
        metrics["delta"] = delta
    if args.kernel != "csmc":
        metrics["rho"] = rho
    return metrics, dict(times=times, esjd=jumps, path_esjd=path_jumps, move_rate=rates,
                         independent_esjd=independent, kernel_seconds=durations)


if __name__ == "__main__":
    run(get_parser("linear").parse_args(), experiment)
