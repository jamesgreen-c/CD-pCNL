"""
CD-pCNL. Gradients enter the auxiliary draw and its change of measure.
The conditional mutation remains the ordinary CD-pCN proposal.
"""
from typing import Callable

import jax
from chex import Array, PRNGKey
from jax import numpy as jnp

from cd_ssm import pcn_langevin as pcnl
from cd_ssm.t_cd_pcn import auxiliary_proposals, conditional_update


def endpoint_log_ratio(e, aux_e, ell, grad):
    """
    log N(aux_e | e + ell/2 * grad, ell/2 I) - log N(aux_e | e, ell/2 I).
    """
    return jnp.sum(grad * (aux_e - e - 0.25 * ell * grad), axis=-1)


def corrected_increment(value_and_grad, up, ep, u, e, params):
    """
    Evaluate the auxiliary density at each candidate, including its parent.
    In the backward pass (u, e) is fixed but the gradient depends on ep.
    """
    ell, rho, aux_u, aux_e, orig_params = params
    dt = orig_params[-1]

    val, (u_grad, e_grad) = value_and_grad(up, ep, u, e, orig_params)
    val += endpoint_log_ratio(e, aux_e, ell, e_grad)
    val += pcnl.log_ratio(u, aux_u, rho, u_grad, dt)
    return val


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
    Algorithm 8, using the local gradients in (2.14)-(2.15).
    The initial point has a prior and an observation, but no bridge.
    """
    key_proposal, key_csmc = jax.random.split(key)
    u_star, e_star = x_star
    T = e_star.shape[0]

    Gamma_0, initial_params = Gamma_0
    Gamma_t, Gamma_params = Gamma_t
    dts = jnp.concatenate((jnp.atleast_1d(initial_params[-1]), Gamma_params[-1]))
    ells = jnp.broadcast_to(ells, (T,))
    rhos = jnp.broadcast_to(rho, (T,))

    # Gradients at the retained path, for the auxiliary draw only
    grad_0 = jax.grad(Gamma_0, 1)
    grad_t = jax.grad(Gamma_t, (2, 3))
    e_grad_0 = grad_0(u_star[0], e_star[0])
    u_grad, e_grad = jax.vmap(grad_t)(
        u_star[:-1], e_star[:-1], u_star[1:], e_star[1:], Gamma_params
    )
    gradients = (
        jnp.concatenate((jnp.zeros_like(u_star[:1]), u_grad)),
        jnp.concatenate((e_grad_0[None], e_grad)),
    )
    (aux_us, aux_es), xs = auxiliary_proposals(
        key_proposal, x_star, ells, rhos, dts, N, gradients
    )

    # Modified potentials
    value_grad_0 = jax.value_and_grad(Gamma_0, 1)
    value_grad_t = jax.value_and_grad(Gamma_t, (2, 3))

    def G_0_tilde(x):
        u, e = x
        val, grad = jax.vmap(value_grad_0)(u, e)
        return val + endpoint_log_ratio(e, aux_es[0], ells[0], grad)

    def G_t_tilde(xp, x, params):
        up, ep = xp
        u, e = x

        # The backward pass supplies one future particle for every candidate parent.
        u = jnp.broadcast_to(u, up.shape)
        e = jnp.broadcast_to(e, ep.shape)

        def evaluate(up_, ep_, u_, e_):
            return corrected_increment(value_grad_t, up_, ep_, u_, e_, params)

        return jax.vmap(evaluate)(up, ep, u, e)

    params = ells[1:], rhos[1:], aux_us[1:], aux_es[1:], Gamma_params
    return conditional_update(
        key_csmc, x_star, b_star, xs, G_0_tilde, (G_t_tilde, params),
        resampling_func, ancestor_move_func, N, backward
    )
