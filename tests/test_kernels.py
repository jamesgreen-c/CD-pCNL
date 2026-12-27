"""Independent density, bridge and invariant-law checks."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from numpy.testing import assert_allclose
from scipy.stats import norm

from cd_ssm import bridge, pcn, pcn_langevin
from cd_ssm.dynamics import Dynamics, innovations, simulate
from cd_ssm.kernels import get_kernel, KERNELS
from cd_ssm.t_cd_pcnl import corrected_increment, endpoint_log_ratio
from cd_ssm.utils.cov import covariance_product, wiener_covariance
from experiments.linear.model import get_dynamics


def test_auxiliary_densities():
    rng = np.random.default_rng(12)
    dt, rho, ell = .37, .85, .14
    C = wiener_covariance(dt, 7)
    u, aux = jnp.asarray(rng.normal(size=(2, 7, 3))).at[:, 0].set(0.)
    grad = jnp.asarray(rng.normal(size=(7, 3)))
    assert_allclose(covariance_product(grad, dt), C @ grad, atol=1.e-13)

    shift = (1. - rho) * C @ grad
    std = np.sqrt((1 - rho**2) * dt / 6)
    log_p = norm.logpdf(np.diff(aux - rho * u, axis=0), scale=std).sum()
    log_l = norm.logpdf(np.diff(aux - rho * u - shift, axis=0), scale=std).sum()
    assert_allclose(pcn.logpdf(u, aux, rho, dt), log_p)
    assert_allclose(pcn_langevin.logpdf(u, aux, rho, grad, dt), log_l)
    assert_allclose(pcn_langevin.log_ratio(u, aux, rho, grad, dt), log_l - log_p)
    assert pcn_langevin.log_ratio(u, aux, rho, 0. * grad, dt) == 0.

    # The reverse density needs the Radon-Nikodym factors of both Wiener laws.
    log_w = lambda x: norm.logpdf(np.diff(x, axis=0), scale=np.sqrt(dt / 6)).sum()
    reverse = pcn.logpdf(aux, u, rho, dt)
    assert_allclose(log_p + log_w(u), reverse + log_w(aux))

    e, aux_e, g = rng.normal(size=(3, 3))
    log_ratio = norm.logpdf(aux_e, e + ell * g / 2, np.sqrt(ell / 2)).sum()
    log_ratio -= norm.logpdf(aux_e, e, np.sqrt(ell / 2)).sum()
    assert_allclose(endpoint_log_ratio(e, aux_e, ell, g), log_ratio)


def test_proposal_mean_and_covariance():
    u = jnp.array([[0.], [.1], [.25], [-.4]])
    grad = jnp.array([[8.], [-1.], [2.], [.3]])
    rho, dt = .68, .7
    C = wiener_covariance(dt, 4)
    key = jax.random.PRNGKey(2)
    paths = pcn_langevin.propose(key, u, rho, grad, dt, 30000)
    assert_allclose(paths.mean(axis=0), rho * u + (1 - rho) * C @ grad, atol=.015)
    assert_allclose(np.cov(paths[:, :, 0].T), (1 - rho**2) * C, atol=.011)
    assert_allclose(pcn.propose(key, u, rho, dt, 3),
                    pcn_langevin.propose(key, u, rho, 0. * grad, dt, 3))


def nonlinear_model():
    def diffusion(t, x):
        return .65 + .15 * jnp.tanh(x + t)

    def transition(t, x, h):
        b = -x + .25 * jnp.tanh(x[::-1])
        return x + b * h, diffusion(t, x) * jnp.sqrt(h)

    return Dynamics(transition, diffusion, .5)


@pytest.mark.parametrize("num", [1, 2, 7])
def test_bridge_and_prior_round_trip(num):
    times = jnp.array([0., .03, .57, 1.1])
    model = nonlinear_model()
    key = jax.random.PRNGKey(123)
    eps = jax.random.normal(key, (num * 3 + 1, 2))
    xs = simulate(model, times, num, eps)
    assert_allclose(innovations(model, times, num, xs), eps, atol=1.e-12)

    u, e = bridge.encode(key, model.diffusion, xs, times)
    assert_allclose(bridge.decode(model.diffusion, (u, e), times), xs, atol=1.e-13)
    assert_allclose(e, xs[::num])
    assert_allclose(u[:, 0], 0.)
    changed = u.at[:, -1].add(100.)
    assert_allclose(bridge.decode(model.diffusion, (changed, e), times), xs, atol=1.e-13)


def test_brownian_transition_is_independent_of_bridge():
    model = get_dynamics(0., .75, 1.)
    ep, e = jnp.array([.3, -.1]), jnp.array([-.7, .15])
    dt = .37
    u = jnp.array([[0., 0.], [.4, -.2], [.6, -.5], [.7, -.2]])
    expected = norm.logpdf(e, ep, .75 * np.sqrt(dt)).sum()
    for w in (u, 2. * u, u[:2]):
        actual = bridge.log_transition(model.transition, model.diffusion, ep, w, e, 1., dt)
        assert_allclose(actual, expected, atol=1.e-12)


def test_nonlinear_change_of_variables():
    """Compare the finite-grid target with a direct Jacobian calculation."""
    model = nonlinear_model()
    ep, e = jnp.array([.1, -.1]), jnp.array([-.25, .2])
    dt, t0 = .6, .15
    noise = jnp.array([.3, -.4, .15, .6])
    h = dt / 3

    def transform(eta):
        dw = jnp.concatenate((jnp.zeros((1, 2)), eta.reshape(2, 2), jnp.zeros((1, 2))))
        return jnp.sqrt(h) * jnp.cumsum(dw, axis=0)

    def interior(eta):
        return bridge.to_path(model.diffusion, transform(eta), ep, e, t0, dt)[:-1].ravel()

    log_jac = np.linalg.slogdet(jax.jacfwd(interior)(noise))[1]
    xs = jnp.vstack((ep, interior(noise).reshape(2, 2), e))
    log_p = 0.
    for i in range(3):
        mean, std = model.transition(t0 + i * h, xs[i], h)
        log_p += norm.logpdf(xs[i+1], mean, std).sum()

    expected = log_p + log_jac - norm.logpdf(noise).sum()
    actual = bridge.log_transition(model.transition, model.diffusion, ep, transform(noise), e, t0, dt)
    assert_allclose(actual, expected, atol=1.e-12)


def test_parent_specific_langevin_correction():
    """Check two backward candidates against independent finite differences."""
    model = nonlinear_model()
    dt, rho, ell = .5, .61, .09
    u = jnp.array([[0.], [.12], [.03], [.38]])
    aux = jnp.array([[0.], [-.11], [.06], [.2]])
    e, aux_e = jnp.array([.31]), jnp.array([.04])
    params = ell, rho, aux, aux_e, (None, 0., dt)

    def log_q(up, ep, u, e, orig_params):
        return bridge.log_transition(model.transition, model.diffusion, ep, u, e, 0., dt)

    def finite_difference(z, f):
        eps = np.eye(z.size).reshape(-1, *z.shape) * 1.e-5
        return np.array([(f(z+d) - f(z-d)) / 2.e-5 for d in eps]).reshape(z.shape)

    value_grad = jax.value_and_grad(log_q, (2, 3))
    for ep in (jnp.array([-.2]), jnp.array([.5])):
        gu = finite_difference(u, jax.jit(lambda w: log_q(None, ep, w, e, None)))
        ge = finite_difference(e, jax.jit(lambda x: log_q(None, ep, u, x, None)))
        expected = log_q(None, ep, u, e, None)
        expected += pcn_langevin.logpdf(u, aux, rho, gu, dt) - pcn.logpdf(u, aux, rho, dt)
        expected += norm.logpdf(aux_e, e + .5 * ell * ge, np.sqrt(.5 * ell)).sum()
        expected -= norm.logpdf(e, aux_e, np.sqrt(.5 * ell)).sum()
        actual = corrected_increment(value_grad, None, ep, u, e, params)
        assert_allclose(actual, expected, atol=1.e-8)


@pytest.mark.parametrize("kernel", KERNELS)
def test_linear_invariance(kernel):
    """
    Draw independent full paths from a dense analytic posterior. Test the
    joint mean and covariance after one update, including bridge interiors.
    """
    T, num, n = 3, 3, 4096
    times = jnp.array([0., .4, 1.1])
    ys = jnp.array([[.3], [-.4], [.5]])
    grid = np.interp(np.arange(7), [0, 3, 6], times)
    phi, sigma, obs_sigma = .8, .9, .5
    s0 = sigma / np.sqrt(2 * phi)
    prior = s0**2 * np.exp(-phi * np.abs(grid[:, None] - grid))
    gain = np.linalg.solve(prior[::num, ::num] + np.eye(T) * obs_sigma**2, prior[::num]).T
    mean = (gain @ ys).ravel()
    cov = prior - gain @ prior[::num]

    rng = np.random.default_rng(411)
    xs = rng.multivariate_normal(mean, cov, size=n)
    model = get_dynamics(phi, sigma, s0)
    init, step = get_kernel(kernel, model, ys, times, obs_sigma, 3, num)

    def update(key, x):
        a, b = jax.random.split(key)
        state = init(a, x[:, None])
        new_state, move, valid = step(b, state, .18, .68)
        return new_state[0][:, 0], move, valid

    keys = jax.random.split(jax.random.PRNGKey(53), n)
    paths, moves, valid = jax.jit(jax.vmap(update))(keys, xs)
    assert np.all(valid)
    assert moves.mean() > .03
    assert_allclose(np.mean(paths, axis=0), mean, atol=.04)
    assert_allclose(np.cov(paths.T), cov, atol=.024)


@pytest.mark.parametrize("backward", [False, True])
def test_nonlinear_joint_invariance(backward):
    """
    Generate X, then Y | X. Conditional on Y, X is already a smoothing
    draw. A valid update preserves the joint law, including the residuals.
    """
    times = jnp.array([0., .15, .43, .62])
    model = nonlinear_model()
    num, D, obs_sigma = 3, 2, .35

    def update(key):
        k_x, k_y, k_init, k_step = jax.random.split(key, 4)
        eps = jax.random.normal(k_x, (10, D))
        xs = simulate(model, times, num, eps)
        ys = xs[::num] + obs_sigma * jax.random.normal(k_y, (4, D))
        init, step = get_kernel("cd-pcnl", model, ys, times, obs_sigma, 3, num, backward)
        state = init(k_init, xs)
        new, move, valid = step(k_step, state, .05, .65)
        residual = (ys - new[0][::num]) / obs_sigma
        white = innovations(model, times, num, new[0])
        return residual, white, move, valid

    keys = jax.random.split(jax.random.PRNGKey(1004), 4096)
    residuals, white, moves, valid = jax.jit(jax.vmap(update))(keys)
    assert np.all(valid)
    assert moves.mean() > .03
    assert_allclose(white.mean(axis=0), 0., atol=.075)
    assert_allclose(white.var(axis=0), 1., atol=.095)
    assert_allclose(residuals.mean(axis=0), 0., atol=.07)
    assert_allclose(residuals.var(axis=0), 1., atol=.09)
    assert_allclose(np.mean(residuals * white[:, ::num], axis=0), 0., atol=.065)
