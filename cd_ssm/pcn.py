from functools import partial

from chex import Array, PRNGKey

import jax
import jax.numpy as jnp
from jax.scipy.stats import norm

from cd_ssm import brownian
from cd_ssm.dynamics import innovations, simulate, log_observation


def propose(
        key: PRNGKey,
        xp: Array,
        rho: Array,
        dt: Array,
        N: Array
    ):
    """
    Propose N new paths according to:
         x = rho*xp + sqrt(1 - rho^2) * W(R^D)
    where W is a sample from the Wiener law on R^D

    Parameters
    ----------
    key: RNG
    xp:  Array  (mesh, D)
    rho: Array
    dt:  Array  The time delta
    N:   Array

    Returns
    -------
    x:   Array (N, mesh, D)
    """
    mesh, D = xp.shape[-2:]

    w0 = jnp.zeros((N, D), dtype=xp.dtype)
    w = brownian.simulate(key, w0, dt, mesh - 1, N)
    return rho * xp + jnp.sqrt((1 - rho) * (1 + rho)) * w


@partial(jnp.vectorize, signature="(m,d),(m,d),(),()->()")
def logpdf(
        xp: Array,
        x: Array,
        rho: Array,
        dt: Array,
    ):
    """
    Log-density of the discretised pCN proposal on a Brownian path.

    The proposal is
        x = rho * xp + sqrt(1 - rho^2) * w
    where w is a Brownian path started at 0.

    Hence, on the discretisation grid:
        x[0] = rho * xp[0]                      (deterministic)
        dx_k ~ N(rho * dxp_k, (1-rho^2)*subdt*I),   k=1,...,mesh-1

    Parameters
    ----------
    xp:  Array  (mesh, D)
    x:   Array  (mesh, D)
    rho: Array
    dt:  Array  The time delta
    """
    dxp = xp[1:] - xp[:-1]   # (mesh-1, D)
    dx  = x[1:]  - x[:-1]    # (mesh-1, D)

    mesh, D = xp.shape[-2:]
    subdt = dt / (mesh - 1)
    scale = jnp.sqrt(((1.0 - rho) * (1.0 + rho)) * subdt)

    return norm.logpdf(dx, rho * dxp, scale).sum()


def kernel(key, xs, model, ys, times, obs_sigma, rho):
    """
    Ordinary Metropolis pCN on the full set of prior innovations, including
    the initial state. The prior cancels in the acceptance ratio.
    """
    key_proposal, key_accept = jax.random.split(key)
    num = (xs.shape[0] - 1) // (ys.shape[0] - 1) if ys.shape[0] > 1 else 1
    eps = innovations(model, times, num, xs)
    noise = jax.random.normal(key_proposal, eps.shape, dtype=eps.dtype)
    proposal = rho * eps + jnp.sqrt((1 - rho) * (1 + rho)) * noise
    next_xs = simulate(model, times, num, proposal)

    log_ratio = log_observation(ys, next_xs[::num], obs_sigma).sum()
    log_ratio -= log_observation(ys, xs[::num], obs_sigma).sum()
    accept = jnp.log(jax.random.uniform(key_accept)) < log_ratio
    return jnp.where(accept, next_xs, xs), accept, jnp.isfinite(log_ratio)
