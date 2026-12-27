"""Aggregate independent one-step runs without pooling different simulation designs."""
from copy import copy
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from experiments.analysis import analysis, plot_comparisons, plt


def new_plot_folder(args, records):
    """Save plots alongside the selected experiment results."""
    folder = Path(args.plots) / "linear" if args.plots else records[0][0].parent / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def check_run(path, config, metrics, metric):
    """Ignore incomplete writes and invalid arrays before building the summary."""
    for field in ("D", "T", "K", "kernel", "seed", "mesh_num", "phi", "initial_std", "x_sigma"):
        if field not in config:
            raise ValueError(f"missing {field}")
    if not np.isfinite(metrics[metric]):
        raise ValueError(f"invalid {metric}")
    k, t = config["K"], config["T"]
    shapes = {"esjd": (k, t), "times": (t,)}
    if metric in ("move_rate", "path_esjd"):
        shapes[metric] = (k,)
    try:
        with np.load(path / "data.npz", allow_pickle=False) as data:
            for name, shape in shapes.items():
                arr = data[name]
                if arr.shape != shape or not np.isfinite(arr).all():
                    raise ValueError(f"invalid {name} array")
    except BadZipFile as exc:
        raise ValueError("damaged data.npz") from exc


def dataset_values(data, config, metric):
    if metric in ("esjd", "esjd_per_dim"):
        jumps = data["esjd"].mean(axis=1)
        return jumps / config["D"] if metric == "esjd_per_dim" else jumps
    return data[metric]


def plot_linear(args, records, folder):
    prepared = []
    for path, config, metrics in records:
        values = dict(metrics)
        with np.load(path / "data.npz", allow_pickle=False) as data:
            if args.metric != "esjd_per_second":
                values[args.metric] = dataset_values(data, config, args.metric)
            if args.details or args.run:
                target = folder / path.name
                target.mkdir(exist_ok=True)
                jumps = data["esjd"]
                t = data["times"]
                mean = jumps.mean(axis=0)
                fig, ax = plt.subplots(figsize=(7, 3.5))
                ax.plot(t, mean, color="#2377ac", marker="." if len(t) < 30 else None)
                if len(jumps) > 1:
                    se = jumps.std(axis=0, ddof=1) / np.sqrt(len(jumps))
                    ax.fill_between(t, mean-se, mean+se, color="#2377ac", alpha=.17)
                ax.set(xlabel="Observation time", ylabel="Mean squared jumping distance", ylim=(0., None))
                fig.tight_layout()
                fig.savefig(target / "esjd_by_time.png", dpi=180)
                plt.close(fig)
        prepared.append((path, config, values))

    if args.x not in ("all", "scaling", "variance"):
        plot_comparisons(args, prepared, folder)
        return

    # The T=10, D=10, unit-variance point is intentionally in both figures.
    variance = [r for r in prepared if r[1]["T"] == r[1]["D"] == 10
                and r[1]["phi"] == 0 and r[1]["initial_std"] == r[1]["x_sigma"]]
    scaling = [r for r in prepared if r[1]["x_sigma"] == 1. and
               (r[1]["T"] == args.T or r[1]["D"] == args.D)]
    if args.x in ("all", "variance"):
        if not variance:
            print("No completed prior-variance configurations yet (D=T=10).")
        elif len({r[1]["x_sigma"] for r in variance}) == 1:
            print("Only one prior-variance value available so far; plotting the available points.")
    plotted = False
    for axis, subset in (("scaling", scaling), ("variance", variance)):
        if args.x not in ("all", axis) or not subset:
            continue
        view = copy(args)
        view.x = axis
        plot_comparisons(view, subset, folder)
        plotted = True
    if args.x == "all":
        # Preserve off-grid pilot runs even when other panels have started.
        used = {r[0] for r in scaling + variance}
        remaining = [r for r in prepared if r[0] not in used]
        if remaining:
            view = copy(args)
            view.x = "D"
            plot_comparisons(view, remaining, folder)
            plotted = True
    if not plotted:
        if args.x == "variance":
            raise SystemExit("No variance results at D=T=10.")
        view = copy(args)
        view.x = "scaling"
        if len({r[1]["T"] for r in prepared}) == 1:
            view.T = prepared[0][1]["T"]
        if len({r[1]["D"] for r in prepared}) == 1:
            view.D = prepared[0][1]["D"]
        plot_comparisons(view, prepared, folder)


if __name__ == "__main__":
    analysis("linear")
