"""
CD-pCN on the backward-transformed variables (u, e).
"""
from typing import Callable

import jax
from chex import Array, PRNGKey
from jax import numpy as jnp
from jax.tree_util import tree_map

from cd_ssm import pcn, pcn_langevin, t_csmc


def auxiliary_proposals(
        key: PRNGKey,
        x_star: tuple,
        ells: Array,
        rhos: Array,
        dts: Array,
        N: int,
        gradients=None,
    ):
    """
    Sample the auxiliaries and then the conditional particle cloud.

    x_star:     u_star (T, mesh + 1, D), e_star (T, D)
    ells:       Endpoint step sizes (T,)
    rhos:       Wiener correlations (T,)
    dts:        Interval lengths, including a zero at the initial time
    N:          Number of free particles
    gradients:  Optional gradients of the local log Q with respect to (u, e)
    """
    u_star, e_star = x_star
    T, D = e_star.shape

    key_aux_e, key_e, key_aux_u, key_u = jax.random.split(key, 4)
    keys_aux_u = jax.random.split(key_aux_u, T)
    keys_u = jax.random.split(key_u, T)

    # Endpoint proposals
    std = jnp.sqrt(0.5 * ells)
    eps_aux = jax.random.normal(key_aux_e, e_star.shape, dtype=e_star.dtype)
    aux_es = e_star + std[:, None] * eps_aux

    if gradients is not None:
        u_grad, e_grad = gradients
        aux_es = aux_es + 0.5 * ells[:, None] * e_grad

    eps = jax.random.normal(key_e, (T, N + 1, D), dtype=e_star.dtype)
    es = aux_es[:, None, :] + std[:, None, None] * eps

    # Wiener proposals. Remove only the singleton particle axis, even for D = 1.
    propose = jax.vmap(pcn.propose, in_axes=(0, 0, 0, 0, None))
    if gradients is None:
        aux_us = propose(keys_aux_u, u_star, rhos, dts, 1)
    else:
        propose_grad = jax.vmap(pcn_langevin.propose, in_axes=(0, 0, 0, 0, 0, None))
        aux_us = propose_grad(keys_aux_u, u_star, rhos, u_grad, dts, 1)

    aux_us = aux_us[:, 0]
    us = propose(keys_u, aux_us, rhos, dts, N + 1)
    return (aux_us, aux_es), (us, es)


def conditional_update(
        key, x_star, b_star, xs, G_0, G_t, resampling_func, ancestor_move_func, N, backward
    ):
    """
    With the auxiliaries fixed, the mutation law is independent of the
    parent. Use it as reference measure. The same increment G_t therefore
    applies to forward weighting and backward sampling.
    """
    x0 = tree_map(lambda x: x[0], xs)
    proposals = tree_map(lambda x: x[1:], xs)

    def M0_rvs(key, size):
        return x0

    def Mt_rvs(key, parent, particles):
        return particles

    M_0 = M0_rvs, lambda x: 0.
    M_t = Mt_rvs, (lambda parent, x, params: 0.), proposals
    return t_csmc.kernel(
        key, x_star, b_star, M_0, G_0, M_t, G_t,
        resampling_func, ancestor_move_func, N, backward
    )


def kernel(
        key: PRNGKey,
        x_star: tuple,
        b_star: Array,
        Gamma_0: tuple,
        Gamma_t: tuple,
        ells: Array,
        rho: Array,
        resampling_func: Callable,
        ancestor_move_func: Callable,
        N: int,
        backward: bool = False,
    ):
    """
    Algorithm 7. Gamma_0 and Gamma_t are the initial and subsequent log Q
    functions, each paired with its parameters (y, start time, dt).
    """
    T = x_star[1].shape[0]
    key_proposal, key_csmc = jax.random.split(key)
    dts = jnp.concatenate((jnp.atleast_1d(Gamma_0[1][-1]), Gamma_t[1][-1]))
    ells = jnp.broadcast_to(ells, (T,))
    rhos = jnp.broadcast_to(rho, (T,))

    _, xs = auxiliary_proposals(key_proposal, x_star, ells, rhos, dts, N)
    return conditional_update(
        key_csmc, x_star, b_star, xs, Gamma_0[0], Gamma_t,
        resampling_func, ancestor_move_func, N, backward
    )
