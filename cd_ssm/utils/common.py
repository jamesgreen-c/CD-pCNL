from typing import Any

import jax
import jax.numpy as jnp
from chex import Array, PRNGKey


def barker_move(key: PRNGKey, weights: Array, k: Any = 0) -> tuple[Array, Array]:
    """
    Categorical trajectory selection. The weights are assumed to be normalised already.

    Parameters
    ----------
    key:
        Random number generator key.
    weights:
        Weights of the particles.
    k:
        Index of the reference particle. Not used for the Barker move.

    Returns
    -------
    l_T:
        New index of the ancestor of the reference particle.
    alpha:
        Probability of accepting new sample.
    """
    M = weights.shape[0]
    i = jax.random.choice(key, M, p=weights, shape=())
    return i, 1 - weights[k] if k is not None else 1.


def force_move(key: PRNGKey, weights: Array, k: int) -> [Array, float]:
    """
    Forced-move trajectory selection. The weights are assumed to be normalised already.

    Parameters
    ----------
    key:
        Random number generator key.
    weights:
        Log-weights of the particles.
    k:
        Index of the reference particle.

    Returns
    -------
    l_T:
        New index of the ancestor of the reference particle.
    alpha:
        Probability of accepting new sample.
    """
    # TODO: log space?
    M = weights.shape[0]
    key_1, key_2 = jax.random.split(key, 2)

    w_k = weights[k]
    temp = 1 - w_k

    rest_weights = weights.at[k].set(0)  # w_{-k}
    threshold = jnp.maximum(1 - jnp.exp(-M), 1 - 1e-12)
    rest_weights = jax.lax.cond(w_k < threshold, lambda: rest_weights / temp,
                                lambda: jnp.full((M,), 1 / M))  # w_{-k} / (1 - w_k)

    i = jax.random.choice(key_1, M, p=rest_weights, shape=())  # i ~ Cat(w_{-k} / (1 - w_k))
    u = jax.random.uniform(key_2, shape=())
    accept = u * (1 - weights[i]) < temp  # u < (1 - w_k) / (1 - w_i)

    alpha = jnp.nansum(temp * rest_weights / (1 - weights))
    i = jax.lax.select(accept, i, k)

    return i, jnp.clip(alpha, 0, 1.)
