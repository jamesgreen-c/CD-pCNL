"""Simulation and whitening on the physical mesh."""
from typing import NamedTuple, Callable

import jax
import jax.numpy as jnp
from jax.scipy.stats import norm


class Dynamics(NamedTuple):
    transition: Callable   # (t, x, h) -> conditional mean and standard deviation
    diffusion: Callable    # (t, x) -> diagonal of sigma
    initial_std: float


def mesh_times(times, num):
    h = jnp.diff(times) / num
    ts = times[:-1, None] + jnp.arange(num) * h[:, None]
    return ts.ravel(), jnp.repeat(h, num)


def propagate(transition, x0, ts, hs, eps):
    """Simulate the mesh given independent standard normal innovations."""
    def body(x, inputs):
        t, h, noise = inputs
        mean, std = transition(t, x, h)
        next_x = mean + std * noise
        return next_x, next_x

    _, xs = jax.lax.scan(body, x0, (ts, hs, eps))
    return jnp.concatenate((x0[None], xs))


def simulate(model, times, num, eps):
    ts, hs = mesh_times(times, num)
    return propagate(model.transition, model.initial_std * eps[0], ts, hs, eps[1:])


def innovations(model, times, num, xs):
    ts, hs = mesh_times(times, num)
    means, stds = jax.vmap(model.transition)(ts, xs[:-1], hs)
    if stds.ndim == 1:
        stds = stds[:, None]
    eps = (xs[1:] - means) / stds
    return jnp.concatenate((xs[:1] / model.initial_std, eps))


def log_observation(y, x, obs_sigma):
    return norm.logpdf(y, x, obs_sigma).sum(axis=-1)
