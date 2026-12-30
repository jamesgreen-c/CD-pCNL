"""
Synthetic directed network with diagonal diffusion.

    dX_i = (-mu_i X_i + sum_j B_ij f(X_j)) dt + alpha_i s(X_i) dW_i
    Y_k  = X(t_k) + obs_sigma eps_k

A[i, j] = 1 denotes j -> i. Only the off-diagonal entries encode edges.
"""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from cd_ssm.dynamics import Dynamics


class Parameters(NamedTuple):
    mu: np.ndarray
    B: np.ndarray
    alpha: np.ndarray


def get_graph(rng, D, degree, graph):
    """Generate directed edges. The ring has one parent per node."""
    A = np.zeros((D, D), dtype=bool)
    nodes = np.arange(D)

    if graph == "ring":
        A[nodes, (nodes - 1) % D] = True

    elif graph == "erdos-renyi":
        A = rng.random((D, D)) < degree / (D - 1)
        np.fill_diagonal(A, False)

    elif graph == "block":
        groups = np.array_split(nodes, min(3, D // 2))
        for group in groups:
            p = np.full(D, .05)
            p[group] = .8
            A[group] = rng.random((len(group), D)) < p
        np.fill_diagonal(A, False)

    elif graph == "fixed":
        for i in nodes:
            parents = rng.choice(nodes[nodes != i], size=degree, replace=False)
            A[i, parents] = True

    else:
        raise ValueError(f"Unknown graph: {graph}")

    return A


def get_parameters(rng, D, degree, graph, kappa):
    """
    Sample a stable system with ||B||_2 = kappa * min(mu) if B is non-empty.
    This bound also works for tanh, since |tanh(x)| <= |x|.
    """
    A = get_graph(rng, D, degree, graph)
    mu = rng.uniform(.8, 1.2, D)
    alpha = rng.uniform(.45, .75, D)
    B = A * rng.uniform(.7, 1.3, (D, D))
    B *= rng.choice([-1., 1.], size=(D, D))

    if A.any():
        B *= kappa * mu.min() / np.linalg.norm(B, ord=2)

    return A, Parameters(mu, B, alpha)


def interaction(x, drift, xp=np):
    if drift == "linear":
        return x
    return xp.tanh(x)


def volatility(x, diffusion, clip, xp=np):
    if diffusion == "constant":
        return xp.ones_like(x)
    return clip * xp.tanh(xp.sqrt(1. + x**2) / clip)


def get_dynamics(theta, args):
    mu, B, alpha = theta

    def diffusion(t, x):
        return alpha * volatility(x, args.diffusion, args.clip, jnp)

    def transition(t, x, h):
        drift = -mu * x + B @ interaction(x, args.drift, jnp)
        return x + h * drift, jnp.sqrt(h) * diffusion(t, x)

    return Dynamics(transition, diffusion, args.initial_std)


def get_data(args):
    """
    Simulate the Euler model on a fine grid. The observation noise,
    driving noise and network use independent streams. If the inference
    grid is coarser, return the truth only at coinciding mesh points.
    """
    params_seed, process_seed, obs_seed = np.random.SeedSequence(args.seed).spawn(3)
    rng = np.random.default_rng(process_seed)
    A, theta = get_parameters(
        np.random.default_rng(params_seed), args.D, args.degree, args.graph, args.kappa
    )
    mu, B, alpha = theta
    num = args.sim_mesh
    h = args.dt / num

    if h * (mu.max() + np.linalg.norm(B, 2)) >= 1.:
        raise ValueError("Reduce --dt or increase --sim-mesh to resolve the dynamics.")

    # Couple coarser meshes by using the same underlying fine trajectory.
    xs = np.empty((1 + (args.T-1) * args.mesh_num, args.D))
    x = rng.normal(size=args.D) * args.initial_std
    xs[0] = x

    stride = num // args.mesh_num
    for k in range(1, (args.T-1) * num + 1):
        b = -mu * x + B @ interaction(x, args.drift)
        sigma = alpha * volatility(x, args.diffusion, args.clip)
        x = x + h * b + sigma * np.sqrt(h) * rng.normal(size=args.D)
        if k % stride == 0:
            xs[k // stride] = x

    es = xs[::args.mesh_num]
    ys = es + args.obs_sigma * np.random.default_rng(obs_seed).normal(size=es.shape)
    return xs, ys, A, theta


def initialise_path(ys, num):
    """Interpolate observations. Use no simulated states for initialisation."""
    fractions = np.arange(num) / num
    increments = ys[1:] - ys[:-1]
    segments = ys[:-1, None] + increments[:, None] * fractions[None, :, None]
    return np.concatenate((segments.reshape(-1, ys.shape[-1]), ys[-1:]))


def complete_data_loss(theta, paths, ys, times, args):
    """Mean negative log p_theta(X,Y) per mesh increment and coordinate.

    Paths have shape (draw, mesh point, node). The score is evaluated in
    physical coordinates, holding the smoothing samples fixed. Include the
    Gaussian normalisers, in particular the parameter-dependent diffusion.
    """
    import jax
    from jax.scipy.stats import norm
    from cd_ssm.dynamics import mesh_times, log_observation

    dynamics = get_dynamics(theta, args)
    ts, hs = mesh_times(times, args.mesh_num)

    def nll(xs):
        means, stds = jax.vmap(dynamics.transition)(ts, xs[:-1], hs)
        initial = norm.logpdf(xs[0], 0., dynamics.initial_std).sum()
        latent = norm.logpdf(xs[1:], means, stds).sum()
        observed = log_observation(ys, xs[::args.mesh_num], args.obs_sigma).sum()
        return -(initial + latent + observed) / xs[1:].size

    return jax.vmap(nll)(jax.lax.stop_gradient(paths)).mean()
