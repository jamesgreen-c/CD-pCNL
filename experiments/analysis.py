"""Read saved configurations and plot matched sweeps with uncertainty across seeds."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from matplotlib.ticker import MaxNLocator

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.utils import KERNELS


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 12,
    "font.size": 11,
})

LABELS = {
    "csmc": "CSMC",
    "pcn": "pCN",
    "cd-pcn": "CD-pCN",
    "cd-pcnl": "CD-pCNL",
}
COLOURS = {
    "csmc": "#36454f",
    "pcn": "#c27219",
    "cd-pcn": "#2377ac",
    "cd-pcnl": "#9b3555",
}
MARKERS = dict(zip(KERNELS, ("o", "s", "^", "D")))
METRICS = {
    "esjd": "Mean squared jumping distance",
    "path_esjd": "Time-averaged path ESJD",
    "esjd_per_dim": "Endpoint ESJD per dimension",
    "esjd_per_second": "Endpoint ESJD per kernel second",
    "move_rate": "Fraction moved",
    "state_rmse": "Endpoint RMSE",
    "path_rmse": "Path RMSE",
    "kalman_rmse": "RMSE against Kalman smoother",
    "B_rmse": "Interaction RMSE",
    "mu_rmse": "Mean reversion RMSE",
    "alpha_rmse": "Diffusion RMSE",
    "edge_rmse": "RMSE on true edges",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 score",
    "hamming": "Misclassified directed edges",
}
AXES = {
    "D": "Dimension, $D$",
    "T": "Observation count, $T$",
    "mesh_num": "Mesh steps per interval",
    "kappa": r"Interaction strength, $\kappa$",
    "variance": r"Prior variance rate, $\sigma_x^2$",
    "lambda_fraction": r"$\lambda / \lambda_{\max}$",
}


def result_paths(args, study):
    """Select an explicit run directory or discover runs under the results root."""
    if args.run:
        path = Path(args.run).expanduser()
        if path.is_dir():
            return [path]
        if path.is_absolute() or path.parent != Path(".") or path.exists():
            raise SystemExit(f"Run directory does not exist or is not a directory: {path}")

    output = Path(args.output).expanduser()
    root = output if output.name == study else output / study
    return [p for p in sorted(root.glob("*,D=*,seed=*,*"))
            if p.is_dir() and (not args.run or p.name.endswith(args.run))]


def read_results(args, study):
    records = []
    for path in result_paths(args, study):
        try:
            config = json.loads((path / "config.json").read_text())
            if config.get("study") != study:
                if args.run:
                    raise SystemExit(f"{path} belongs to {config.get('study')}, not {study}.")
                continue
            if study == "linear" and config.get("protocol_version") != 2:
                continue
            if args.kernel and config["kernel"] != args.kernel:
                continue
            if args.mesh_num and config["mesh_num"] != args.mesh_num:
                continue
            metrics = json.loads((path / "metrics.json").read_text())
            if study == "linear":
                from experiments.linear.analysis import check_run
                check_run(path, config, metrics, args.metric)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError) as exc:
            if study != "linear":
                raise
            print(f"Skipping incomplete or unreadable run {path.name} ({exc})")
            continue
        records.append((path, config, metrics))
    if not records:
        raise SystemExit(f"No matching results for {args.run or args.output} ({study}).")
    return records


def run_plot_folder(args, path, study):
    """Keep detailed figures next to their data, unless explicitly overridden."""
    return (Path(args.plots).expanduser() / study / path.name
            if args.plots else path / "plots")


def summary_plot_folder(args, records, study):
    """A selected run gets its own summary. Sweeps get a study-level summary."""
    if args.run and len(records) == 1:
        return run_plot_folder(args, records[0][0], study)
    return (Path(args.plots).expanduser() / study
            if args.plots else records[0][0].parent / "plots")


def save_summary(records, path):
    rows = []
    for directory, config, metrics in records:
        row = dict(run=directory.name, **config)
        for name, value in metrics.items():
            row["final_" + name if name in config else name] = value
        rows.append(row)

    names = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def group_results(records, axes):
    """Separate incompatible settings instead of pooling them as replicates."""
    excluded = set(axes)
    excluded.update(("seed", "kernel"))
    if "variance" in axes:
        excluded.update(("x_sigma", "initial_std"))

    groups = defaultdict(list)
    for path, config, metrics in records:
        fixed = {key: value for key, value in config.items() if key not in excluded}
        groups[json.dumps(fixed, sort_keys=True)].append((path, config, metrics))
    return groups


def plot_sweep(ax, records, x, metric, fixed=None):
    """Pool independent datasets for linear jumps, or independent seeds for run summaries."""
    values = defaultdict(lambda: defaultdict(dict))
    for _, config, metrics in records:
        if fixed and any(config[key] != value for key, value in fixed.items()):
            continue
        if metric not in metrics:
            continue
        point = config["x_sigma"]**2 if x == "variance" else config[x]
        repeats = values[config["kernel"]][point]
        if config["seed"] in repeats:
            raise ValueError("Multiple runs at one sweep point. Select a more specific output root.")
        repeats[config["seed"]] = metrics[metric]

    for kernel in KERNELS:
        if kernel not in values:
            continue
        points = sorted(values[kernel])
        ys = [np.asarray(list(values[kernel][p].values())).ravel() for p in points]
        mean = np.array([np.mean(y) for y in ys])
        se = np.array([np.std(y, ddof=1) / np.sqrt(len(y)) if len(y) > 1 else 0. for y in ys])
        colour = COLOURS[kernel]
        ax.plot(points, mean, marker=MARKERS[kernel], color=colour,
                label=("CD-CSMC" if records[0][1]["study"] == "linear" and kernel == "csmc"
                       else LABELS[kernel]), lw=1.6, ms=2.8 if records[0][1]["study"] == "linear" else 5)
        ax.fill_between(points, mean - se, mean + se, color=colour, alpha=.14, lw=0.)

    if x in ("D", "T", "mesh_num"):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    if x == "variance":
        ax.set_xscale("log")
    if fixed:
        title = ", ".join(f"{key} = {v}" for key, v in fixed.items())
        ax.set_title(title)
    ax.set_xlabel(AXES[x])
    ax.grid(axis="y", alpha=.2)
    ax.set_ylim(bottom=0.)
    if metric in ("f1", "precision", "recall", "move_rate"):
        ax.set_ylim(0., 1.04)
    return bool(values)


def plot_comparisons(args, records, folder):
    panels = args.x == "scaling"
    axes = ["D", "T"] if panels else [args.x]
    groups = group_results(records, axes)
    written = 0
    for fixed, group in groups.items():
        selections = [(axes[0], None)]
        if panels:
            selections = [("D", {"T": args.T}), ("T", {"D": args.D})]
        selections = [
            (x, condition) for x, condition in selections
            if any(args.metric in m and all(c[k] == v for k, v in (condition or {}).items())
                   for _, c, m in group)
        ]
        if not selections:
            continue

        fig, axs = plt.subplots(1, len(selections), figsize=(5.2 * len(selections), 3.9),
                                sharey=True, squeeze=False)
        handles = {}
        for ax, (x, condition) in zip(axs[0], selections):
            panel = group
            if panels and x == "T" and group[0][1]["study"] == "linear":
                from experiments.distribute import LINEAR_HORIZONS
                # The full log grid omits 25, which is present in the D sweep.
                times = {c["T"] for _, c, _ in group if c["D"] == args.D}
                if times == set(LINEAR_HORIZONS) | {25}:
                    panel = [r for r in group if r[1]["T"] in LINEAR_HORIZONS]
            plot_sweep(ax, panel, x, args.metric, condition)
            lines, labels = ax.get_legend_handles_labels()
            handles.update(zip(labels, lines))

        axs[0, 0].set_ylabel(METRICS[args.metric])
        fig.legend(handles.values(), handles.keys(), loc="upper center",
                   ncol=len(handles), frameon=False)
        fig.tight_layout(rect=(0, 0, 1, .9))

        label = f"{args.metric}_vs_{args.x}"
        if len(groups) > 1:
            label += "_" + hashlib.sha256(fixed.encode()).hexdigest()[:8]
        fig.savefig(folder / f"{label}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)
        written += 1
    if not written:
        raise SystemExit("No matching metric or fixed D/T slice. See --help for selection options.")


def plot_path(config, data, folder, node):
    t = data["times"]
    xs = data["mean_path"][:, node]
    sd = data["std_path"][:, node]
    grid = np.linspace(t[0], t[-1], len(xs))
    fig, ax = plt.subplots(figsize=(10, 3.5))
    if config["study"] == "linear":
        ax.plot(t, data["true_es"][:, node], "k--", label="True endpoints", lw=1.)
        ax.plot(t, data["kalman_mean"][:, node], color="#c27219", label="Kalman mean", lw=1.2)
    else:
        ax.plot(grid, data["true_path"][:, node], "k--", label="Latent path", lw=1.)

    ax.scatter(t, data["ys"][:, node], c="#9b3555", s=9, label="Observations", alpha=.65)
    ax.fill_between(grid, xs - 2 * sd, xs + 2 * sd, color="#2377ac", alpha=.16, lw=0,
                    label="Mean ± 2 SD")
    ax.plot(grid, xs, color="#2377ac", label="Smoothing mean", lw=1.)
    ax.set(xlabel="Time", ylabel=f"State {node}")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.), ncol=5, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(folder / f"path_{node}.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def analysis(study, extra_plots=None):
    linear = study == "linear"
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--input", "--output", "--results", dest="output", default="results",
                        help="Results root or its study subdirectory.")
    parser.add_argument("--plots", help="Optional alternative parent directory for plots.")
    parser.add_argument("--kernel", choices=KERNELS)
    parser.add_argument("--run", help="Path to a run directory (or its configuration hash).")
    parser.add_argument("--mesh-num", type=int)
    parser.add_argument("--D", type=int, default=10, help="Fixed D in the second scaling panel.")
    parser.add_argument("--T", type=int, default=25, help="Fixed T in the first scaling panel.")
    parser.add_argument("--node", type=int, default=0)
    default_metric = {
        "linear": "esjd",
        "state_smoothing": "state_rmse",
        "parameter_estimation": "B_rmse",
        "graph_recovery": "f1",
    }
    metrics = ("esjd", "esjd_per_dim", "esjd_per_second", "path_esjd", "move_rate") if linear else METRICS
    parser.add_argument("--metric", choices=metrics, default=default_metric[study])
    choices = ["D", "T", "scaling", "mesh_num"]
    choices += ["variance", "all"] if linear else ["kappa"]
    if study == "graph_recovery":
        choices.append("lambda_fraction")
    parser.add_argument("--x", choices=choices, default="all" if linear else "D")
    parser.add_argument("--details", action=argparse.BooleanOptionalAction, default=not linear)
    args = parser.parse_args()

    records = read_results(args, study)
    folder = summary_plot_folder(args, records, study)
    folder.mkdir(exist_ok=True, parents=True)
    save_summary(records, folder / "summary.csv")

    if linear:
        from experiments.linear.analysis import plot_linear
        plot_linear(args, records, folder)
        print(f"Plotted {len(records)} completed run(s) in {folder}")
        return

    if args.details or args.run:
        for path, config, _ in records:
            target = run_plot_folder(args, path, study)
            target.mkdir(exist_ok=True, parents=True)
            if not 0 <= args.node < config["D"]:
                parser.error("Choose a valid node index.")
            with np.load(path / "data.npz", allow_pickle=False) as data:
                plot_path(config, data, target, args.node)
                if extra_plots:
                    extra_plots(config, data, target)

    if args.x == "scaling":
        if len({c["T"] for _, c, _ in records}) == 1:
            args.T = records[0][1]["T"]
        if len({c["D"] for _, c, _ in records}) == 1:
            args.D = records[0][1]["D"]
    plot_comparisons(args, records, folder)
    print(f"Plotted {len(records)} runs in {folder}")
