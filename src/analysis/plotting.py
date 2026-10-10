"""Small export-based plots; no model loading or hard-coded experiment paths."""

from pathlib import Path
import numpy as np


def graph_comparison(graphs, output_path):
    """Plot equally scaled graph matrices supplied as {title: square array}."""
    import matplotlib.pyplot as plt

    if not graphs:
        raise ValueError("Provide at least one graph")
    arrays = [np.asarray(value) for value in graphs.values()]
    if any(
        a.ndim != 2 or a.shape[0] != a.shape[1] or not np.isfinite(a).all()
        for a in arrays
    ):
        raise ValueError("Graphs must be finite square arrays")
    low, high = min(a.min() for a in arrays), max(a.max() for a in arrays)
    fig, axes = plt.subplots(
        1,
        len(arrays),
        figsize=(4 * len(arrays), 3.5),
        squeeze=False,
        layout="constrained",
    )
    for ax, title, array in zip(axes.ravel(), graphs, arrays):
        artist = ax.imshow(array, vmin=low, vmax=high, cmap="viridis")
        ax.set(title=title, xlabel="Target", ylabel="Source")
    fig.colorbar(artist, ax=list(axes.ravel()), shrink=0.8)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    return output


def trajectories(values, output_path, labels=None):
    """Plot [time, channel] trajectories; input may be a group mean or a subject."""
    import matplotlib.pyplot as plt

    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("values must have shape [time, channel]")
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for i in range(values.shape[1]):
        ax.plot(
            np.arange(len(values)),
            values[:, i],
            label=labels[i] if labels is not None else str(i),
        )
    ax.set(xlabel="Transition index", ylabel="Causal flow")
    ax.legend(ncol=3)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output


def group_distributions(groups, output_path, ylabel="Value"):
    """Compare supplied subject-level values without treating time points as subjects."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.boxplot([np.asarray(a).ravel() for a in groups.values()], labels=list(groups))
    ax.set_ylabel(ylabel)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output


def ranked_contributions(names, scores, output_path, top=20):
    """Plot the largest absolute ROI/edge contributions with their signed values."""
    import matplotlib.pyplot as plt

    scores = np.asarray(scores)
    names = np.asarray(names)
    order = np.argsort(np.abs(scores))[-top:]
    fig, ax = plt.subplots(figsize=(7, max(3, len(order) * 0.24)), layout="constrained")
    ax.barh(names[order], scores[order])
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Contribution")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output


def scale_selection(table, output_path, metric="selection_score"):
    """Plot method/K selection summaries supplied as a pandas DataFrame."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for method, rows in table.groupby("method"):
        rows = rows.sort_values("K")
        ax.plot(rows["K"], rows[metric], marker="o", label=method)
    ax.set(xlabel="Number of hierarchical units", ylabel=metric)
    ax.legend()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output
