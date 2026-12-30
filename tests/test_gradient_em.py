"""Independent score, optimiser and training-budget checks."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from experiments.distribute import command, configurations
from experiments.network_sde import model, estimation
from experiments.network_sde.config import Config
from experiments.network_sde.training import Trainer, physical
from experiments.network_sde.inference import experiment
from experiments.utils import get_parser, validate, experiment_name


def args_for(*flags):
    return validate(get_parser("parameter_estimation").parse_args([
        "--D", "3", "--T", "10", "--N", "3", "--mesh-num", "2", "--kernel", "pcn",
        "--updates", "4", "--initial-burnin", "2", "--samples", "1",
        "--final-burnin", "1", "--final-samples", "3", "--no-pbar", *flags]))


def test_score_matches_reference_regression_and_frozen_paths():
    args = args_for("--degree", "1")
    x, y, graph, theta = model.get_data(args)
    times = jnp.arange(args.T) * args.dt
    paths = jnp.asarray(np.stack([x, x[::-1]]))
    loss = lambda params, paths: model.complete_data_loss(params, paths, y, times, args)
    g, dx = jax.grad(loss, argnums=(0, 1))(theta, paths)
    assert_array_equal(dx, 0.)
    h = args.dt / args.mesh_num
    stats = estimation.sufficient_statistics(np.asarray(paths), h, args.drift, args.diffusion, args.clip)
    beta = theta.B + np.diag(theta.mu)
    residual = stats.square - 2 * (stats.cross * beta).sum(axis=1)
    residual += np.einsum("ij,ijk,ik->i", beta, stats.gram, beta)
    drift = np.einsum("ijk,ik->ij", stats.gram, beta) - stats.cross
    drift /= theta.alpha[:, None]**2 * stats.count * args.D
    assert_allclose(g.mu, np.diag(drift), atol=1.e-12)
    assert_allclose(g.B[graph], drift[graph], atol=1.e-12)
    assert_allclose(g.alpha, (1/theta.alpha - residual/stats.count/theta.alpha**3)/args.D,
                    atol=1.e-12)


def test_one_shared_adam_update_and_mask():
    args = args_for("--degree", "1")
    x, y, graph, _ = model.get_data(args)
    tr = Trainer(args, Config.from_args(args), y, np.arange(args.T)*args.dt)
    params, state = tr.init()
    xs = jnp.array(np.stack([x, x[::-1]]))
    _, g = tr.score(params, graph, xs)
    _, doubled = tr.score(params, graph, jnp.concatenate((xs, xs)))
    for k in g:
        assert_allclose(g[k], doubled[k], atol=1.e-12)
    assert_array_equal(g["B"][~graph], 0.)
    updated, _, _, _ = tr.update(params, state, g, graph)
    theta = physical(updated, graph)
    assert_array_equal(theta.B[~graph], 0.)
    assert np.any(theta.B[graph] != 0)
    assert np.all(theta.mu > 0) and np.all(theta.alpha > 0)
    assert tr.loss(updated, graph, xs) < tr.loss(params, graph, xs)


def test_one_draw_budget_and_storage():
    args = args_for("--M", "2", "--workers", "2", "--thin", "3", "--trace-em",
                    "--decay-rate", ".5", "--decay-steps", "2", "--saved-paths", "1")
    metrics, data = experiment(args)
    assert metrics["training_transitions"] == 2*(2+4)
    assert data["em_chain_move_rate"].shape == (4, 2)
    assert_array_equal(data["parameter_updates"], [0, 3, 4])
    assert_array_equal(data["em_trace_updates"], [3, 4])
    assert data["em_state_trace"].shape == (2, 2, 1, 3)
    assert_allclose(data["em_lr"][[0, 2]], [1.e-3, 5.e-4])
    assert data["paths"].shape[:2] == (2, 1)
    assert data["endpoint_jumps"].shape == (2, 3)
    assert_allclose(data["B_fit"], data["B_history"][-1])
    assert np.isfinite(data["em_loss"]).all()


def test_learning_launcher():
    case = configurations("parameter_estimation", [
        "--dimensions", "3", "--updates", "123", "--workers", "2", "--M", "3",
        "--samples", "1", "--initial-burnin", "2", "--final-samples", "27",
        "--lr", ".002", "--decay-steps", "30", "--decay-rate", ".7"])[0]
    parsed = validate(get_parser(case.study).parse_args(command(case)[4:]))
    assert experiment_name(case) == experiment_name(parsed)
    assert parsed.updates == 123 and parsed.burnin == 0 and parsed.final_samples == 27
    assert parsed.lr == .002 and parsed.initial_burnin == 2


@pytest.mark.parametrize("flags", [
    ("--lr","0"), ("--updates","0"), ("--initial-burnin","-1"),
    ("--final-samples","0"), ("--decay-steps","2"), ("--decay-rate","1.2","--decay-steps","10"),
])
def test_invalid_budgets(flags):
    with pytest.raises(ValueError):
        args_for(*flags)


def test_persistent_paths_and_uneven_group_weights():
    """Use a deterministic +1 transition to count actual steps and identify retained draws."""
    args = args_for("--M", "3", "--workers", "2", "--batch-size", "3",
                    "--updates", "2", "--burnin", "1", "--samples", "4", "--trace-em")
    x, y, graph, _ = model.get_data(args)
    trainer = Trainer(args, Config.from_args(args), y, np.arange(args.T) * args.dt)
    starts = np.stack([np.full_like(x, i) for i in (0, 10, 20)])

    def step(carry, theta, count):
        keys, (last,), delta, rho, i = carry
        xs = last[:, None] + jnp.arange(1, count + 1)[None, :, None, None]
        rates = jnp.ones(xs.shape[:2])
        return ((keys, (xs[:, -1],), delta, rho, i + count),
                (xs, rates, rates.astype(bool), None, None))

    def score(params, adjacency, paths):
        value = paths.mean()
        grads = jax.tree.map(jnp.zeros_like, params)
        grads["log_mu"] = jnp.full_like(params["log_mu"], value)
        return value, grads

    trainer.initialise = lambda keys, paths, theta: (paths,)
    trainer.sample_block = step
    trainer.score = score
    _, _, paths, _, data = trainer.fit(jax.random.PRNGKey(1), starts, graph)
    # First step discards two initial transitions and one per-step transition.
    # Step two resumes from seven, and only discards one.
    assert_array_equal(paths, starts + 12)
    assert_array_equal(data["em_state_trace"][:, 0, :, 0], [[4, 5, 6, 7], [9, 10, 11, 12]])
    assert_allclose(data["em_loss"], [15.5, 20.5])
    assert_allclose(data["em_grad_norm"], np.sqrt(args.D) * np.array([15.5, 20.5]))
