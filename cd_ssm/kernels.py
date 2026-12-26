"""
Kernel constructors for the continuous-discrete experiments.

All four kernels target the same physical mesh. Only the variables in
which the proposal is made differ.
"""
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.stats import norm

from cd_ssm import KERNELS, bridge, pcn, t_csmc, t_cd_pcn, t_cd_pcnl
from cd_ssm.dynamics import log_observation, propagate
from cd_ssm.utils.common import barker_move
from cd_ssm.utils.resamplings import multinomial


def get_particle_kernel(kernel, model, ys, times, obs_sigma, N, num, backward,
                        resampling_func=multinomial, ancestor_move_func=barker_move):
    """
    Return one conditional particle update.

    N:          Number of free particles, i.e. N + 1 including the reference.
    num:        Number of mesh steps between observations.
    times:      Observation times including the initial point.
    """
    D = ys.shape[1]
    initial_params = ys[0], times[0], jnp.zeros_like(times[0])
    params = ys[1:], times[:-1], jnp.diff(times)

    def log_prior(x):
        return norm.logpdf(x[1], 0., model.initial_std).sum(axis=-1)

    def Gamma_0(x):
        return log_prior(x) + log_observation(ys[0], x[1], obs_sigma)

    def log_transition(up, ep, u, e, params_t):
        _, t, dt = params_t
        return bridge.log_transition(model.transition, model.diffusion, ep, u, e, t, dt)

    def Gamma_t(up, ep, u, e, params_t):
        val = log_transition(up, ep, u, e, params_t)
        return val + log_observation(params_t[0], e, obs_sigma)

    def batched_transition(xp, x, params_t):
        up, ep = xp
        u, e = x
        u = jnp.broadcast_to(u, up.shape)
        e = jnp.broadcast_to(e, ep.shape)
        return jax.vmap(log_transition, in_axes=(0, 0, 0, 0, None))(up, ep, u, e, params_t)

    def batched_Gamma_t(xp, x, params_t):
        return batched_transition(xp, x, params_t) + log_observation(params_t[0], x[1], obs_sigma)

    options = dict(
        resampling_func=resampling_func,
        ancestor_move_func=ancestor_move_func,
        backward=backward,
        N=N,
    )

    if kernel == "csmc":
        # Bootstrap proposal. Simulate from the physical transition, then
        # express the segment in the same coordinates used for backward sampling.
        def M0_rvs(key, size):
            u = jnp.zeros((size, num + 1, D), dtype=ys.dtype)
            e = model.initial_std * jr.normal(key, (size, D), dtype=ys.dtype)
            return u, e

        def Mt_rvs(key, xp, params_t):
            _, t, dt = params_t
            h = dt / num
            ts = t + jnp.arange(num) * h
            hs = jnp.full((num,), h)
            eps = jr.normal(key, (N + 1, num + 1, D), dtype=ys.dtype)

            def sample(ep, noise):
                xs = propagate(model.transition, ep, ts, hs, noise[:-1])
                u = bridge.to_wiener(model.diffusion, xs, t, dt, noise[-1])
                return u, xs[-1]

            return jax.vmap(sample)(xp[1], eps)

        def forward_weight(xp, x, params_t):
            return log_observation(params_t[0], x[1], obs_sigma)

        def update(key, state, delta, rho):
            return t_csmc.kernel(
                key, *state, (M0_rvs, log_prior), Gamma_0,
                (Mt_rvs, batched_transition, params), (batched_Gamma_t, params),
                forward_weight=forward_weight, **options
            )

    elif kernel == "cd-pcn":
        def update(key, state, delta, rho):
            return t_cd_pcn.kernel(
                key, *state, (Gamma_0, initial_params), (batched_Gamma_t, params),
                delta, rho, **options
            )

    elif kernel == "cd-pcnl":
        def initial(u, e):
            return Gamma_0((u, e))

        def update(key, state, delta, rho):
            return t_cd_pcnl.kernel(
                key, *state, (initial, initial_params), (Gamma_t, params),
                delta, rho, **options
            )

    else:
        raise ValueError(f"Unknown particle kernel: {kernel}")

    return update


def get_kernel(kernel, model, ys, times, obs_sigma, N, num, backward=True, *,
               resampling_func=multinomial, ancestor_move_func=barker_move):
    """
    Common interface. State consists of the physical path, the backward
    variables and the reference indices. Global pCN needs only the path.
    """
    if kernel == "pcn":
        def init(key, xs):
            return xs, None, None

        def step(key, state, delta, rho):
            xs, accepted, valid = pcn.kernel(key, state[0], model, ys, times, obs_sigma, rho)
            return (xs, None, None), accepted * 1., valid

    else:
        update = get_particle_kernel(kernel, model, ys, times, obs_sigma, N, num, backward,
                                     resampling_func, ancestor_move_func)

        def init(key, xs):
            if ys.shape[0] == 1:
                zs = (jnp.zeros((1, num + 1, ys.shape[1]), dtype=xs.dtype), xs)
            else:
                zs = bridge.encode(key, model.diffusion, xs, times)
            return xs, zs, jnp.zeros(ys.shape[0], dtype=int)

        def step(key, state, delta, rho):
            _, zs, bs = state
            next_zs, next_bs, log_ws = update(key, (zs, bs), delta, rho)
            xs = next_zs[1] if ys.shape[0] == 1 else bridge.decode(model.diffusion, next_zs, times)
            rate = jnp.mean(next_bs != bs, dtype=ys.dtype)
            valid = jnp.all(jnp.isfinite(log_ws)) & jnp.all(jnp.isfinite(xs))
            return (xs, next_zs, next_bs), rate, valid

    return init, step
