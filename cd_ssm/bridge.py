"""
Backward transform for a diagonal diffusion on a finite mesh.

The state is (u, e), with a Wiener path u and a separately stored endpoint e.
There are m - 1 random interior points. The last Wiener increment is ancillary.
"""
from typing import Callable
from functools import partial

from chex import Array
import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.stats import norm


def bridge_step(diffusion, t, x, e, remaining):
    """Conditional Brownian bridge step, freezing sigma at the left endpoint."""
    mean = x + (e - x) / remaining
    scale = diffusion(t, x) * jnp.sqrt((remaining - 1.) / remaining)
    return mean, scale


@partial(jnp.vectorize, signature="(m,d),(d),(d)->(k,d)", excluded=(0, 4, 5))
def to_path(
        diffusion: Callable,
        ws: Array,
        x0: Array,
        xT: Array,
        t0: Array,
        t: Array,
    ):
    """
    Map Wiener coordinates to the physical segment. Excludes x0, includes xT.

    ws:  (mesh_num + 1, D)
    x0:  (D,) Starting point
    xT:  (D,) End point
    t0:  Left observation time
    t:   Length of the interval
    """
    num = ws.shape[0] - 1
    if num == 1:
        return xT[None]

    dt = t / num
    ts = t0 + jnp.arange(num - 1) * dt
    dws = ws[1:-1] - ws[:-2]

    def _body(x_k, inps):
        t_k, dw_k, remaining = inps
        mean, scale = bridge_step(diffusion, t_k, x_k, xT, remaining)
        x_kp1 = mean + scale * dw_k
        return x_kp1, x_kp1

    _, xs = lax.scan(_body, x0, (ts, dws, jnp.arange(num, 1, -1)))
    return jnp.concatenate((xs, xT[None]))


def interior_parameters(diffusion, xs, t0, dt):
    """Conditional means and standard deviations at the interior points."""
    num = xs.shape[0] - 1
    h = dt / num
    ts = t0 + jnp.arange(num - 1) * h

    def get_params(t, x, remaining):
        mean, scale = bridge_step(diffusion, t, x, xs[-1], remaining)
        return mean, jnp.broadcast_to(scale * jnp.sqrt(h), x.shape)

    return jax.vmap(get_params)(ts, xs[:-2], jnp.arange(num, 1, -1))


def to_wiener(diffusion, xs, t0, dt, eps):
    """
    Invert the bridge given both endpoints. Draw the unused last increment
    independently, including when mesh_num = 1.
    """
    num = xs.shape[0] - 1
    h = dt / num
    mean, std = interior_parameters(diffusion, xs, t0, dt)
    noise = (xs[1:-1] - mean) / std
    dws = jnp.concatenate((noise, eps[None])) * jnp.sqrt(h)
    return jnp.concatenate((jnp.zeros_like(xs[:1]), jnp.cumsum(dws, axis=0)))


def log_transition(transition, diffusion, ep, u, e, t0, dt):
    """
    Density of (u, e) w.r.t. Wiener measure times Lebesgue measure.

    Divide the physical mesh density by the proposal density of the interior
    points only. The endpoint remains in the numerator. For one mesh step
    this reduces to the ordinary transition density.
    """
    num = u.shape[0] - 1
    h = dt / num
    segment = to_path(diffusion, u, ep, e, t0, dt)
    xs = jnp.concatenate((ep[None], segment))

    ts = t0 + jnp.arange(num) * h
    mean, std = jax.vmap(transition, in_axes=(0, 0, None))(ts, xs[:-1], h)
    if std.ndim == 1:
        std = std[:, None]
    log_p = norm.logpdf(xs[1:], mean, std)

    proposal_mean, proposal_std = interior_parameters(diffusion, xs, t0, dt)
    log_q = norm.logpdf(xs[1:-1], proposal_mean, proposal_std)
    return log_p[-1].sum() + (log_p[:-1] - log_q).sum()


def decode(diffusion, zs, times):
    """Return a single (1 + (T-1) * mesh_num, D) path without repeated endpoints."""
    us, es = zs
    transform = jax.vmap(to_path, in_axes=(None, 0, 0, 0, 0, 0))
    segments = transform(diffusion, us[1:], es[:-1], es[1:], times[:-1], jnp.diff(times))
    return jnp.concatenate((es[:1], segments.reshape(-1, es.shape[-1])))


def encode(key, diffusion, xs, times):
    """Convert a physical path to the backward variables under this diffusion."""
    T = times.shape[0]
    D = xs.shape[-1]
    num = (xs.shape[0] - 1) // (T - 1)
    es = xs[::num]
    segments = xs[1:].reshape(T - 1, num, D)
    segments = jnp.concatenate((es[:-1, None], segments), axis=1)
    eps = jax.random.normal(key, (T - 1, D), dtype=xs.dtype)

    transform = jax.vmap(to_wiener, in_axes=(None, 0, 0, 0, 0))
    us = transform(diffusion, segments, times[:-1], jnp.diff(times), eps)
    us = jnp.concatenate((jnp.zeros_like(us[:1]), us))
    return us, es
