"""Select run directories directly and keep plots beside their source data."""
import json
from argparse import Namespace

import numpy as np
import pytest

from experiments import analysis


def write_run(root, study="parameter_estimation", name="cd-pcnl,D=2,seed=1234,abcd"):
    run = root / study / name
    run.mkdir(parents=True)
    config = dict(study=study, protocol_version=2, kernel="cd-pcnl",
                  D=2, T=3, K=2, seed=1234, mesh_num=2, phi=0.,
                  initial_std=1., x_sigma=1.)
    (run / "config.json").write_text(json.dumps(config))
    (run / "metrics.json").write_text(json.dumps(dict(B_rmse=.2, esjd=.3)))
    np.savez(run / "data.npz", esjd=np.ones((2, 3)), times=np.arange(3))
    return run


def options(output, **kwargs):
    return Namespace(**dict(output=str(output), run=None, plots=None, kernel=None,
                            mesh_num=None, metric="B_rmse") | kwargs)


def test_single_run_relative_and_absolute_paths(tmp_path, monkeypatch):
    run = write_run(tmp_path / "results")
    write_run(tmp_path / "results", name="cd-pcnl,D=2,seed=1235,efgh")
    monkeypatch.chdir(tmp_path)
    for path in [run, run.relative_to(tmp_path)]:
        args = options("unused", run=str(path))
        records = analysis.read_results(args, "parameter_estimation")
        assert len(records) == 1
        assert records[0][0].resolve() == run
        assert analysis.summary_plot_folder(args, records, "parameter_estimation").resolve() == run / "plots"
    assert not (tmp_path / "plots").exists()


def test_study_root_and_legacy_hash(tmp_path):
    root = tmp_path / "results"
    run = write_run(root)
    other = write_run(root, name="cd-pcnl,D=2,seed=1235,efgh")
    for output in (root, run.parent):
        args = options(output)
        records = analysis.read_results(args, "parameter_estimation")
        assert {r[0] for r in records} == {run, other}
        assert analysis.summary_plot_folder(args, records, "parameter_estimation") == run.parent / "plots"
        for path, _, _ in records:
            assert analysis.run_plot_folder(args, path, "parameter_estimation") == path / "plots"
    args = options(root, run="abcd")
    assert [r[0] for r in analysis.read_results(args, "parameter_estimation")] == [run]


def test_linear_direct_path_and_explicit_override(tmp_path):
    run = write_run(tmp_path / "results", "linear")
    args = options("unused", run=str(run), metric="esjd")
    records = analysis.read_results(args, "linear")
    assert analysis.summary_plot_folder(args, records, "linear") == run / "plots"
    args.plots = str(tmp_path / "custom")
    assert analysis.summary_plot_folder(args, records, "linear") == tmp_path / "custom" / "linear" / run.name


def test_invalid_run_path_and_wrong_study(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(SystemExit, match="Run directory does not exist"):
        analysis.read_results(options("unused", run=str(missing)), "parameter_estimation")
    run = write_run(tmp_path / "results")
    with pytest.raises(SystemExit, match="belongs to"):
        analysis.read_results(options("unused", run=str(run)), "graph_recovery")
