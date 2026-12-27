from chex import Array, PRNGKey
import jax.random as jr
import jax.numpy as jnp
from jax import lax


def simulate(
        key: PRNGKey,
        w0: Array,
        t: Array,
        num: Array,
        N: Array
    ):
    """
    Simulate independent Brownian motions on a regular grid.

    Parameters
    ----------
    key:        RNG
    w0:         The starting point. Shape (N, D) for N particles.
    t:          The amount of time that passes
    num:        The number of steps to take in dt time
    N:          The number of particles

    Returns
    ----------
    ws:         The resulting Brownian motion (N, num + 1, D)
    """

    eps = jr.normal(key, (num, N, *w0.shape[1:]), dtype=w0.dtype)
    dt = t / num

    def _body(w_k, eps_k):
        w_k_p_1 = w_k + jnp.sqrt(dt) * eps_k
        return w_k_p_1, w_k_p_1

    _, ws = lax.scan(_body, w0, eps)
    ws = jnp.concatenate((w0[None], ws))
    ws = jnp.swapaxes(ws, 0, 1)
    return ws
