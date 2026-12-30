"""Network storage and parallel-chain regression tests."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from experiments.distribute import command, configurations
from experiments.network_sde.inference import experiment
from experiments.utils import get_parser, validate, experiment_name


def options(study, *extra):
    return validate(get_parser(study).parse_args([
        "--M", "3", "--T", "9", "--D", "3", "--mesh-num", "2", "--N", "3",
        "--burnin", "3", "--samples", "7", "--no-pbar", "--batch-size", "4",
        "--kernel", "pcn", *extra,
    ]))


@pytest.mark.parametrize("kernel", ["pcn", "csmc", "cd-pcn", "cd-pcnl"])
def test_parallel_traces_match_full_draws(kernel):
    args = options("state_smoothing", "--kernel", kernel, "--trace-nodes", "2", "0",
                   "--trace-times", "1", "8", "--saved-paths", "7")
    _, serial = experiment(args)
    args.workers = 2
    args.thin = 2
    args.saved_paths = 2
    _, grouped = experiment(args)
    assert_array_equal(grouped["trace_iterations"], [0, 2, 3, 5, 7, 9])
    assert_array_equal(grouped["path_iterations"], [7, 9])
    assert_allclose(grouped["paths"], serial["paths"][:, [4, 6]], atol=1.e-10)
    expected = serial["paths"][:, ::2, [2, 16], [2, 0]]
    assert_allclose(grouped["state_trace"][:, 2:], expected, atol=1.e-10)
    for k in ("mean_path", "std_path", "endpoint_jumps", "path_jumps", "rates", "trace"):
        assert_allclose(grouped[k], serial[k], atol=1.e-7)
    assert grouped["state_trace"].shape == (3, 6, 2)


@pytest.mark.parametrize("study", ["parameter_estimation", "graph_recovery"])
def test_parallel_mcem(study):
    extra = ["--pilot-updates", "1"] if study == "graph_recovery" else []
    args = options(study, "--updates", "3", "--initial-burnin", "3", "--final-burnin", "3",
                   "--final-samples", "7", *extra)
    _, serial = experiment(args)
    args.workers = 3
    args.trace_em = True
    args.thin = 12
    _, data = experiment(args)
    assert "paths" not in data and "em_state_trace" not in serial
    assert_array_equal(data["trace_nodes"], [0, 1, 2])
    assert_array_equal(data["trace_times"], [0, 4, 8])
    assert_array_equal(data["trace_iterations"], [0, 3])
    count = 3
    assert data["em_state_trace"].shape == (len(data["em_trace_updates"]), 3, 7, 3)
    assert data["em_elapsed_seconds"].shape == (count + 1,)
    assert np.all(np.diff(data["em_elapsed_seconds"]) > 0)
    for name in ("mu_history", "B_history", "alpha_history"):
        assert_allclose(data[name], serial[name][data["parameter_updates"]], atol=1.e-9)
    for name in ("mean_path", "em_move_rate", "em_loss", "em_grad_norm"):
        assert_allclose(data[name], serial[name], atol=1.e-9)


def test_distributor_roundtrip():
    cases = configurations("graph_recovery", [
        "--M", "4", "--workers", "2", "--trace-nodes", "4", "0", "--trace-times", "3", "1",
        "--thin", "10", "--trace-em", "--sweep", "D"])
    for case in cases:
        forwarded = validate(get_parser(case.study).parse_args(command(case)[4:]))
        assert experiment_name(case) == experiment_name(forwarded)
        assert forwarded.trace_nodes == [4, 0] and forwarded.trace_times == [3, 1]
        assert forwarded.workers == 2 and forwarded.thin == 10 and forwarded.trace_em


@pytest.mark.parametrize("flags", [
    ["--workers", "0"], ["--thin", "0"], ["--trace-nodes", "0", "0"],
    ["--trace-nodes", "3"], ["--trace-times", "1"], ["--trace-times", "0", "1", "9"],
])
def test_invalid_trace_options(flags):
    with pytest.raises(ValueError):
        options("state_smoothing", *flags)
