"""Network diagnostics for a single run."""
import numpy as np
from matplotlib.ticker import MaxNLocator
from experiments.analysis import plt


def matrix_ticks(ax, D):
    ticks = np.arange(0, D, max(1, int(np.ceil(D / 10))))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)


def parameter_plot(config, data, folder):
    """Trace convergence of the Monte Carlo EM estimates against known truth."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    names = [("mu", r"$\mu$"), ("B", "$B$"), ("alpha", r"$\alpha$")]
    for ax, (name, title) in zip(axes, names):
        residuals = data[name + "_history"] - data[name + "_true"]
        errors = np.sqrt(np.mean(residuals.reshape(len(residuals), -1)**2, axis=1))
        updates = data.get("parameter_updates", np.arange(len(errors)))
        ax.plot(updates, errors, color="#2377ac", marker="." if len(errors) < 60 else None)
        if config["study"] == "graph_recovery":
            ax.axvline(config.get("pilot_updates", config.get("pilot_iterations")), ls="--", color="#9b3555", label="Support selected")
        ax.set(xlabel="Parameter update", title=title, ylim=(0., None))
        ax.grid(axis="y", alpha=.2)

    axes[0].set_ylabel("RMSE")
    if config["study"] == "graph_recovery":
        axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(folder / "parameters.png", dpi=190)
    plt.close(fig)


def state_trace_plot(config, data, folder):
    """Pair each smoothed coordinate with its fixed-time, per-chain trace."""
    if "state_trace" in data:
        nodes, indices = data["trace_nodes"], data["trace_times"]
        iterations, traces = data["trace_iterations"], data["state_trace"]
    elif "trace" in data:
        # Version 1 saved only the post-warm-up midpoint of the first node.
        nodes, indices = [0], [config["T"] // 2]
        traces = data["trace"][:, :, None]
        iterations = config["burnin"] + np.arange(traces.shape[1])
    else:
        return
    times, ys = data["times"], data["ys"]
    truth, mean, sd = data["true_path"], data["mean_path"], data["std_path"]
    grid = np.linspace(times[0], times[-1], len(mean))
    keep = iterations >= config.get("final_burnin", config["burnin"])
    fig, axes = plt.subplots(len(nodes), 2, figsize=(12, 2.65 * len(nodes) + .55),
                             width_ratios=(2.1, 1), squeeze=False, sharex="col")
    for row, (node, index) in enumerate(zip(nodes, indices)):
        left, right = axes[row]
        low = mean[:, node] - 2 * sd[:, node]
        high = mean[:, node] + 2 * sd[:, node]
        left.fill_between(grid, low, high, color="#b6d6ec", alpha=.7, label="Mean ± 2 SD")
        left.plot(grid, truth[:, node], "k--", lw=.85, label="Latent path")
        left.scatter(times, ys[:, node], s=8, color="#9b3555", alpha=.65, label="Observations")
        left.plot(grid, mean[:, node], color="#0072b2", lw=1.1, label="Smoothing mean")
        left.axvline(times[index], color=".35", ls=":", lw=1.1)
        left.set_ylabel(f"State {node}")
        right.set_title(f"Node {node} at t = {times[index]:g}", loc="left", fontsize=11)
        for chain, values in enumerate(traces):
            right.plot(iterations[keep], values[keep, row], lw=.8, marker=".", ms=2,
                       alpha=.85, label=f"Chain {chain+1}")
        for ax in (left, right):
            ax.grid(alpha=.18)
            ax.margins(x=.02)
    axes[-1, 0].set_xlabel("Time")
    axes[-1, 1].set_xlabel("MCMC iteration")
    axes[0, 0].legend(loc="lower center", bbox_to_anchor=(.5, 1.08), ncol=4, frameon=False, fontsize=9)
    axes[0, 1].legend(loc="lower center", bbox_to_anchor=(.5, 1.12),
                      ncol=min(4, len(traces)), frameon=False, fontsize=9, columnspacing=1.)
    fig.tight_layout()
    fig.savefig(folder / "state_paths_and_traces.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def parameter_trace_plot(config, data, folder):
    """Actual shared MCEM estimates, separate from conditional MCMC draws."""
    nodes = data["trace_nodes"] if "trace_nodes" in data else np.arange(min(3, config["D"]))
    mu, alpha, B = (data[k + "_history"] for k in ("mu", "alpha", "B"))
    true_mu, true_alpha, true_B = (data[k + "_true"] for k in ("mu", "alpha", "B"))
    fig, axes = plt.subplots(len(nodes), 3, figsize=(11, 2.35 * len(nodes) + .6),
                             squeeze=False, sharex=True)
    for row, i in enumerate(nodes):
        # Select edges only for display, after inference. Break all-zero ties
        # by taking the first off-diagonal source.
        strengths = np.abs(true_B[i])
        strengths[i] = -1.
        j = np.argmax(strengths)
        series = [(mu[:, i], true_mu[i], rf"$\mu_{{{i}}}$"),
                  (alpha[:, i], true_alpha[i], rf"$\alpha_{{{i}}}$"),
                  (B[:, i, j], true_B[i, j], rf"$B_{{{i},{j}}}$  ({j} → {i})")]
        for ax, (values, truth, title) in zip(axes[row], series):
            updates = data.get("parameter_updates", np.arange(len(values)))
            ax.plot(updates, values, marker="." if len(values) < 60 else None,
                    ms=5, lw=1.1, color="#2377ac", label="Estimate")
            ax.axhline(truth, ls="--", lw=1., color=".2", label="True value")
            if config["study"] == "graph_recovery":
                ax.axvline(config.get("pilot_updates", config.get("pilot_iterations")), ls=":", color="#9b3555", label="Support selected")
            ax.set_title(title, fontsize=12)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=.18)
    for ax in axes[-1]:
        ax.set_xlabel("Parameter update")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - .38 / fig.get_figheight()))
    fig.savefig(folder / "parameter_traces.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def learning_trace_plot(config, data, folder):
    """One point per chain and saved update, averaged over that E-step's draws."""
    nodes, times = data["trace_nodes"], data["trace_times"]
    updates = data["em_trace_updates"]
    truth = data["true_path"]
    traces = data["em_state_trace"].mean(axis=2)
    fig, axes = plt.subplots(len(nodes), 1, figsize=(9, 2.1 * len(nodes) + .6),
                             sharex=True, squeeze=False, layout="constrained")
    for j, (node, t) in enumerate(zip(nodes, times)):
        ax = axes[j, 0]
        for m, values in enumerate(traces[:, :, j].T):
            ax.plot(updates, values, lw=.85, marker=".", ms=3, label=f"Chain {m+1}")
        ax.axhline(truth[t * config["mesh_num"], node],
                   ls="--", lw=1., color=".25", label="Latent value")
        if "pilot_updates" in config:
            ax.axvline(config["pilot_updates"], ls=":", color="#9b3555")
        ax.set_ylabel("E-step mean")
        ax.set_title(f"Node {node} at t = {data['times'][t]:g}", loc="left", fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=.18)
    axes[0, 0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=min(5, traces.shape[1]+1),
                      frameon=False, fontsize=9)
    axes[-1, 0].set_xlabel("Parameter update")
    fig.savefig(folder / "learning_state_traces.png", dpi=190)
    plt.close(fig)


def network_plots(config, data, folder):
    state_trace_plot(config, data, folder)
    study = config["study"]
    if study == "state_smoothing":
        return
    if "em_trace_updates" in data:
        learning_trace_plot(config, data, folder)
    if "em_loss" in data:
        fig, axes = plt.subplots(2, 2, sharex=True, figsize=(10, 5.5), layout="constrained")
        series = [("em_loss", "Complete-data loss"), ("em_grad_norm", "Gradient norm"),
                  ("em_chain_move_rate", "Move rate per chain"), ("em_lr", "Learning rate")]
        for ax, (key, label) in zip(axes.flat, series):
            values = data[key]
            indices = np.arange(1, len(values) + 1)
            if key == "em_chain_move_rate" and config["kernel"] == "pcn" and len(values) >= 50:
                # With one draw, each global pCN rate is a binary accept indicator.
                width = min(50, len(values) // 5)
                sums = np.vstack((np.zeros(values.shape[1]), values.cumsum(axis=0)))
                values = (sums[width:] - sums[:-width]) / width
                indices = indices[width-1:]
                label = f"Move rate ({width}-update mean)"
            lines = ax.plot(indices, values, lw=1., marker="." if len(indices) == 1 else None)
            if key == "em_chain_move_rate" and 1 < len(lines) <= 5:
                ax.legend(lines, [f"Chain {i+1}" for i in range(len(lines))],
                          frameon=False, fontsize=8, ncol=2)
            ax.set_ylabel(label)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=.18)
            if "pilot_updates" in config:
                ax.axvline(config["pilot_updates"], ls=":", color="#9b3555")
        for ax in axes[-1]:
            ax.set_xlabel("Parameter update")
        fig.savefig(folder / "learning.png", dpi=190)
        plt.close(fig)
    parameter_plot(config, data, folder)
    parameter_trace_plot(config, data, folder)

    names = [("B_true", "True weights"), ("B_fit", "Fitted weights")]
    if study == "graph_recovery":
        names.insert(1, ("B_lasso", "Adaptive LASSO"))

    scale = max(.01, max(np.abs(data[name]).max() for name, _ in names))
    fig, axes = plt.subplots(1, len(names), figsize=(3.7 * len(names), 3.6), layout="constrained")
    for ax, (name, title) in zip(axes, names):
        image = ax.imshow(data[name], vmin=-scale, vmax=scale, cmap="RdBu_r", interpolation="nearest")
        ax.set(title=title, xlabel="Source node")
        matrix_ticks(ax, config["D"])
    axes[0].set_ylabel("Receiving node")
    fig.colorbar(image, ax=axes, shrink=.7)
    fig.savefig(folder / "interactions.png", dpi=190)
    plt.close(fig)

    if study == "graph_recovery":
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.8), layout="constrained")
        for ax, key, title in zip(axes, ("A_true", "A_fit"), ("True adjacency", "Estimated adjacency")):
            ax.imshow(data[key], vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
            ax.set(title=title, xlabel="Source node")
            matrix_ticks(ax, config["D"])
        axes[0].set_ylabel("Receiving node")
        fig.savefig(folder / "adjacency.png", dpi=190)
        plt.close(fig)
