"""
Continuous-discrete linear Gaussian model.

    dX_t = -phi X_t dt + x_sigma dW_t
    Y_k  = X(t_k) + y_sigma eps_k

Use the exact OU transition on every mesh step. The limit phi = 0 gives
the Gaussian random walk in Figure 1 of Corenflos and Finke at dt = 1.
"""
import numpy as np
import jax.numpy as jnp

from cd_ssm.dynamics import Dynamics


def transition_params(phi, sigma, dt, xp=np):
    """Return the autoregressive coefficient and innovation variance."""
    if phi == 0.:
        return xp.ones_like(dt), sigma**2 * dt

    A = xp.exp(-phi * dt)
    Q = -sigma**2 * xp.expm1(-2 * phi * dt) / (2 * phi)
    return A, Q


def get_dynamics(phi, x_sigma, initial_std):
    def transition(t, x, dt):
        A, Q = transition_params(phi, x_sigma, dt, jnp)
        return A * x, jnp.full_like(x, jnp.sqrt(Q))

    def diffusion(t, x):
        return jnp.full_like(x, x_sigma)

    return Dynamics(transition, diffusion, initial_std)


def get_data(seed, D, times, phi, x_sigma, y_sigma, initial_std):
    """
    Generate the endpoints before choosing a mesh. All kernels and mesh
    resolutions for a given seed see exactly the same observations.
    """
    rng = np.random.default_rng(seed)
    T = len(times)
    A, Q = transition_params(phi, x_sigma, np.diff(times))

    es = np.empty((T, D))
    es[0] = initial_std * rng.normal(size=D)
    for i in range(1, T):
        es[i] = A[i-1] * es[i-1] + np.sqrt(Q[i-1]) * rng.normal(size=D)

    ys = es + y_sigma * rng.normal(size=es.shape)
    return es, ys


def kalman_smoother(ys, times, phi, x_sigma, y_sigma, initial_std):
    """
    Independent coordinates have a common variance. Return smoothed means,
    marginal variances and the forward quantities needed for exact sampling.
    """
    T, D = ys.shape
    A, Q = transition_params(phi, x_sigma, np.diff(times))
    R = y_sigma**2
    means = np.zeros_like(ys)
    variances = np.empty(T)

    pred = np.zeros(D)
    var = initial_std**2
    for i in range(T):
        if i > 0:
            pred = A[i-1] * means[i-1]
            var = A[i-1]**2 * variances[i-1] + Q[i-1]
        gain = var / (var + R)
        means[i] = pred + gain * (ys[i] - pred)
        variances[i] = R * gain

    pred_var = A**2 * variances[:-1] + Q
    gains = A * variances[:-1] / pred_var
    cond_var = variances[:-1] * Q / pred_var
    offsets = means[:-1] * (Q / pred_var)[:, None]

    smooth_mean = means.copy()
    smooth_var = variances.copy()
    for i in range(T-2, -1, -1):
        smooth_mean[i] = offsets[i] + gains[i] * smooth_mean[i+1]
        smooth_var[i] = cond_var[i] + gains[i]**2 * smooth_var[i+1]

    return smooth_mean, smooth_var, (offsets, gains, cond_var)


def sample_path(rng, smoother, times, phi, x_sigma, num):
    """
    Sample the observation endpoints by FFBS, then sample each exact OU
    bridge conditional on both ends. No simulated truth is used.
    """
    mean, var, (offsets, gains, cond_var) = smoother
    T, D = mean.shape

    eps = rng.normal(size=(T, D))
    es = np.empty_like(mean)
    es[-1] = mean[-1] + np.sqrt(var[-1]) * eps[-1]
    for i in range(T-2, -1, -1):
        es[i] = offsets[i] + gains[i] * es[i+1] + np.sqrt(cond_var[i]) * eps[i]

    h = np.diff(times) / num
    A, Q = transition_params(phi, x_sigma, h)
    xs = np.empty(((T-1) * num + 1, D))
    xs[::num] = es

    x = es[:-1]
    for k in range(1, num):
        F, V = transition_params(phi, x_sigma, (num - k) * h)
        denom = F**2 * Q + V
        loc = (A * V / denom)[:, None] * x + (Q * F / denom)[:, None] * es[1:]
        x = loc + np.sqrt(Q * V / denom)[:, None] * rng.normal(size=loc.shape)
        xs[k::num] = x

    return xs
