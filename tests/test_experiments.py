"""Checks for the synthetic studies and run identity."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from experiments.distribute import configurations, command
from experiments.linear import model as linear
from experiments.network_sde import model, estimation
from experiments.network_sde.inference import experiment
from experiments.sampling import jumping_distances
from experiments.utils import completed, experiment_name, get_parser, save_results, validate


def arguments(study, *values):
    return validate(get_parser(study).parse_args(values))


def test_time_indexing_and_exact_smoother():
    times = np.array([0., .4, .43, 1.1])
    phi, sx, sy = .64, 1.2, .3
    s0 = sx / np.sqrt(2 * phi)
    es, ys = linear.get_data(32, 3, times, phi, sx, sy, s0)
    mean, var, _ = linear.kalman_smoother(ys, times, phi, sx, sy, s0)
    prior = s0**2 * np.exp(-phi * np.abs(times[:, None] - times))
    cov = np.linalg.inv(np.linalg.inv(prior) + np.eye(len(es)) / sy**2)
    assert_allclose(mean, cov @ ys / sy**2)
    assert_allclose(var, np.diag(cov))

    A, Q = linear.transition_params(0., sx, np.diff(times))
    assert_allclose(A, 1.)
    assert_allclose(Q, sx**2 * np.diff(times))


def test_esjd_uses_consecutive_draws():
    before = np.zeros((5, 2))
    first = np.ones_like(before)
    second = first.copy()
    second[0] += 2
    endpoint, path = jumping_distances(np.stack((first, second)), before, 2)
    assert_allclose(endpoint, [2., 8/3])
    assert_allclose(path, [2., 1.])


@pytest.mark.parametrize("graph", ["fixed", "ring", "erdos-renyi", "block"])
def test_network_coupling(graph):
    common = ["--graph", graph, "--D", "7", "--T", "16", "--sim-mesh", "8"]
    a = arguments("state_smoothing", *common, "--mesh-num", "2")
    b = arguments("graph_recovery", *common, "--mesh-num", "4")
    xs, ys, A, theta = model.get_data(a)
    xs2, ys2, A2, other = model.get_data(b)
    assert_array_equal(xs, xs2[::2])
    assert_array_equal(ys, ys2)
    assert_array_equal(A, A2)
    assert_array_equal(A, theta.B != 0)
    assert not A.diagonal().any()
    assert np.linalg.norm(theta.B, 2) < theta.mu.min()
    for item, expected in zip(theta, other):
        assert_array_equal(item, expected)
    if graph == "ring":
        assert A[1, 0] and not A[0, 1]


def test_complete_data_regression():
    """Compare sufficient statistics to weighted least squares on raw paths."""
    args = arguments("parameter_estimation", "--D", "4", "--T", "3001", "--mesh-num", "2")
    h = args.dt / args.mesh_num
    xs, _, A, _ = model.get_data(args)
    paths = np.stack((xs, xs[::-1].copy()))
    stats = estimation.sufficient_statistics(paths, h, args.drift, args.diffusion, args.clip)
    stats = estimation.mean_statistics(stats, 2)
    theta, _, _ = estimation.fit_parameters(stats, A, args.drift, h)

    for i in range(args.D):
        x = paths[:, :-1].reshape(-1, args.D)
        dx = np.diff(paths, axis=1).reshape(-1, args.D)[:, i]
        scale = args.clip * np.tanh(np.sqrt(1 + x[:, i]**2) / args.clip)
        design = np.column_stack((-x[:, i], np.tanh(x[:, A[i]])))
        design = np.sqrt(h) * design / scale[:, None]
        y = dx / (scale * np.sqrt(h))
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        assert_allclose(beta, np.r_[theta.mu[i], theta.B[i, A[i]]], rtol=1.e-8)
        assert_allclose(theta.alpha[i], np.sqrt(np.mean((y - design @ beta)**2)))
        assert_array_equal(theta.B[i, ~A[i]], 0.)


def test_adaptive_lasso_and_refit():
    beta = np.array([[1., 0., .1], [.8, 1., .04], [.03, -.75, 1.]])
    gram = np.repeat(np.eye(3)[None], 3, axis=0)
    stats = estimation.Statistics(gram, beta, np.full(3, 3.), 10)
    mu, B = estimation.split_coefficients(beta)
    pilot = model.Parameters(mu, B, np.ones(3))

    A, result = estimation.adaptive_lasso(stats, pilot, .05, .1, 1.)
    expected = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=bool)
    assert_array_equal(A, expected)
    assert_allclose(result["lambda_max"], .8**2)
    assert_allclose(result["B_lasso"][1, 0], .8 - .064 / .8)
    assert_allclose(result["B_lasso"][2, 1], -.75 + .064 / .75)

    refit, _, _ = estimation.fit_parameters(stats, A, "tanh", .05)
    assert_allclose(refit.B, B * A)
    empty, _ = estimation.adaptive_lasso(stats, pilot, .05, 1., 1.)
    assert not empty.any()

    metrics = estimation.graph_metrics(A, A.T)
    assert metrics["fp"] == 2 and metrics["fn"] == 2 and metrics["tp"] == 0


def test_run_identity(tmp_path):
    a = arguments("linear", "--D", "7", "--output", str(tmp_path))
    b = arguments("linear", "--D", "7", "--no-pbar")
    assert experiment_name(a) == experiment_name(b)
    for flag, value in (("--phi", ".4"), ("--dt", ".25"), ("--N", "15"),
                        ("--mesh-num", "3"), ("--rho", ".61"), ("--K", "10"), ("--M", "8")):
        c = arguments("linear", "--D", "7", flag, value)
        assert experiment_name(a) != experiment_name(c)

    path = tmp_path / experiment_name(a)
    save_results(path, a, {"esjd": 1.}, {"xs": np.eye(3)})
    assert completed(path, a)
    assert json.loads((path / "config.json").read_text())["D"] == 7
    assert_array_equal(np.load(path / "data.npz")["xs"], np.eye(3))
    with pytest.raises(OSError):
        save_results(path, a, {}, {})
    assert completed(path, b)


def test_paper_grid_and_forwarded_flags():
    cases = configurations("linear", [
        "--sweep", "paper", "--seeds", "12", "13", "--no-backward", "--no-pbar",
        "--dimensions", "2", "10", "--horizons", "25", "100", "--variances", ".01", "1",
    ])
    assert len(cases) == 5 * 4 * 2
    assert all(a.phi == 0 and a.N == 31 for a in cases)
    for args in cases:
        parsed = arguments("linear", *command(args)[4:])
        assert experiment_name(parsed) == experiment_name(args)


@pytest.mark.parametrize("study", ["state_smoothing", "parameter_estimation", "graph_recovery"])
def test_network_studies(study):
    options = ["--D", "3", "--T", "15", "--N", "3", "--M", "2", "--mesh-num", "2",
               "--burnin", "3", "--samples", "5", "--batch-size", "3", "--no-pbar",
               "--saved-paths", "2"]
    if study != "state_smoothing":
        options += ["--updates", "2", "--initial-burnin", "3", "--final-burnin", "3",
                    "--final-samples", "5"]
    if study == "graph_recovery":
        options += ["--pilot-updates", "1", "--lambda-fraction", "1"]
    args = arguments(study, *options)
    metrics, data = experiment(args)
    assert np.isfinite(metrics["state_rmse"])
    assert data["paths"].shape == (2, 2, 29, 3)
    assert data["endpoint_jumps"].shape == (2, 5)
    assert_array_equal(data["deltas"][:, 3:], np.repeat(data["deltas"][:, 3:4], 5, axis=1))
    if study == "state_smoothing":
        for name in ("B", "mu", "alpha"):
            assert_array_equal(data[name + "_fit"], data[name + "_true"])
    if study == "parameter_estimation":
        assert_array_equal(data["A_fit"], data["A_true"])
        assert not np.any(data["B_fit"][~data["A_true"]])
    if study == "graph_recovery":
        assert data["A_true"].any() and not data["A_fit"].any()
        assert not data["B_fit"].any()
        assert metrics["recall"] == 0.


def test_nonredundant_sweeps_and_penalty():
    cases = configurations("graph_recovery", [
        "--sweep", "penalty", "--fractions", ".05", ".2", "--kernel", "cd-pcn"
    ])
    assert len(cases) == 2 and cases[0].kernel == "cd-pcn"
    assert experiment_name(cases[0]) != experiment_name(cases[1])
    assert len(configurations("linear", ["--sweep", "paper"])) == 732
    cases = configurations("linear", ["--kernel", "pcn", "--sweep", "D", "--dimensions", "2"])
    assert len(cases) == 1 and cases[0].kernel == "pcn"


def test_unstable_or_invalid_inputs():
    with pytest.raises(ValueError):
        arguments("state_smoothing", "--kappa", "1")
    with pytest.raises(ValueError):
        arguments("state_smoothing", "--mesh-num", "3", "--sim-mesh", "4")
    with pytest.raises(ValueError):
        arguments("parameter_estimation", "--initial-alpha", "0")
    with pytest.raises(ValueError):
        arguments("linear", "--rho", "1")


def test_joint_linear_design():
    cases = configurations("linear", [])
    assert len(cases) == len(set(map(experiment_name, cases))) == 732
    assert all(a.K == 50 and a.M == 1000 and a.N == 31 for a in cases)
    assert len({c.D for c in cases if c.T == 25}) == 34
    horizons = set(np.logspace(0, 3, 75, dtype=int))
    assert {c.T for c in cases if c.D == 10 and c.x_sigma == 1.} == horizons | {25}
    assert len(configurations("linear", ["--sweep", "T", "--kernel", "pcn"])) == 59
    subset = [c for c in cases if c.T == 10 and c.D == 10 and c.kernel == "pcn"]
    assert len(subset) == 91
    assert all(c.x_sigma == c.initial_std for c in subset)
    assert_allclose(sorted(c.x_sigma**2 for c in subset), np.logspace(-6, 3, 91))
    assert experiment_name(arguments("linear")) == experiment_name(arguments("linear", "--verbose"))


@pytest.mark.parametrize("kernel", ["csmc", "pcn", "cd-pcn", "cd-pcnl"])
def test_single_observation(kernel):
    from experiments.linear.experiment import experiment as linear_experiment
    args = arguments("linear", "--kernel", kernel, "--T", "1", "--D", "1", "--M", "4",
                     "--K", "2", "--N", "3", "--no-pbar")
    metrics, data = linear_experiment(args)
    assert data["esjd"].shape == (2, 1)
    assert metrics["transitions"] == 8
    assert_allclose(metrics["esjd"], data["esjd"].mean())
    assert_allclose(metrics["esjd"], metrics["path_esjd"])
    assert_allclose(metrics["esjd_se"], data["esjd"].std(ddof=1) / np.sqrt(2))


def test_one_step_batching():
    from experiments.linear.experiment import experiment as linear_experiment
    args = arguments("linear", "--kernel", "pcn", "--T", "5", "--D", "2", "--K", "2",
                     "--M", "5", "--mesh-num", "3", "--no-pbar")
    _, full = linear_experiment(args)
    args.batch_size = 2
    _, split = linear_experiment(args)
    for field in ("esjd", "move_rate", "path_esjd"):
        assert_allclose(full[field], split[field], atol=1.e-12)


def test_linear_mesh_draws():
    import jax
    import jax.numpy as jnp
    from experiments.linear.experiment import draw_path
    times = jnp.array([0., .5, 1.5])
    ys = np.array([[.2], [-.1], [.7]])
    smoother = jax.device_put(linear.kalman_smoother(ys, np.asarray(times), .5, 1., .7, 1.))
    keys = jax.random.split(jax.random.key(55), 16000)
    paths = jax.vmap(lambda k: draw_path(k, smoother, times, .5, 1., 2))(keys)[:, :, 0]
    grid = np.array([0., .25, .5, 1., 1.5])
    prior = np.exp(-.5 * np.abs(grid[:, None] - grid))
    gain = np.linalg.solve(prior[::2, ::2] + .49 * np.eye(3), prior[::2]).T
    assert_allclose(paths.mean(0), (gain @ ys).ravel(), atol=.022)
    assert_allclose(np.cov(paths.T), prior - gain @ prior[::2], atol=.017)


def test_linear_particle_selection():
    import jax
    import jax.numpy as jnp
    from cd_ssm.utils.resamplings import killing
    from cd_ssm.utils.common import force_move

    keys = jax.random.split(jax.random.key(71), 10000)
    w = jnp.array([.1, .2, .7])
    parents = jax.vmap(lambda key: killing(key, w, 1, 2))(keys)
    assert np.all(parents[:, 2] == 1)
    assert_array_equal(killing(keys[0], jnp.ones(4)/4, 2, 2), np.arange(4))
    current = jax.random.choice(jax.random.key(15), 3, shape=(len(keys),), p=w)
    selected, _ = jax.vmap(lambda key, i: force_move(key, w, i))(keys, current)
    assert_allclose(np.bincount(selected, minlength=3)/len(selected), w, atol=.02)
    assert force_move(keys[0], jnp.array([1., 0.]), 0)[0] == 0
