"""Matplotlib views of training results."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from .evolve import Result

__all__ = ["summary", "curves", "gains_over_time", "gains_per_record", "sweep_bars"]


def summary(results: dict[str, list[Result]]) -> pd.DataFrame:
    """Final metrics of every variant, averaged over its seeds."""
    rows = {}
    for label, runs in results.items():
        frame = pd.DataFrame([{k: v for k, v in run.final.items() if isinstance(v, float)} for run in runs])
        rows[label] = {"solved": sum(run.solved_at is not None for run in runs) / len(runs), **frame.mean()}
    return pd.DataFrame(rows).T


def curves(results: dict[str, list[Result]], metrics=("loss", "accuracy", "relevant", "distractor")):
    """Mean over seeds of every metric per generation, one line per variant."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        for label, runs in results.items():
            frame = pd.DataFrame([pd.Series(run[metric], dtype=float) for run in runs])
            if frame.notna().any().any():
                frame = frame.ffill(axis=1)         # runs stopped early keep their last value
                ax.plot(range(1, frame.shape[1] + 1), frame.mean(), label=label)
        ax.set_title(metric)
        ax.set_xlabel("generation")
        if metric == "loss":
            ax.set_yscale("log")
    axes[0][0].legend()
    fig.tight_layout()
    return fig


def _names(result: Result, size: int) -> list[str]:
    return result.task.features if size == result.task.inputs else [str(i) for i in range(size)]


def gains_over_time(result: Result, title: str = ""):
    """Gate gain of every feature per generation: best genome (left) and population mean (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
    for ax, key, name in zip(axes, ("feature_gain", "population_gain"), ("best genome", "population")):
        data = [row[key].tolist() for row in result.history]
        features = _names(result, len(data[0]))
        image = ax.imshow(list(zip(*data)), aspect="auto", vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
        ax.set_yticks(range(len(features)), features)
        ax.set_xlabel("generation")
        ax.set_title(f"{title} {name}".strip())
    fig.colorbar(image, ax=axes, label="gain")
    return fig


def gains_per_record(result: Result, title: str = "", limit: int = 64):
    """Inputs, gate gains and filtered inputs of the final best genome, one row per record."""
    split = result.task.train
    x = split.x[:limit].cpu()
    gains = result.gains[:limit]
    panels = [("input", x, "coolwarm", -1), ("gain", gains, "viridis", 0)]
    if gains.shape[1] == x.shape[1]:
        panels.append(("input x gain", x * gains, "coolwarm", -1))
    height = max(2.5, 0.22 * len(x) + 1)
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(3.6 * len(panels) + 2.5, height),
                             gridspec_kw={"width_ratios": [3] * len(panels) + [1.5]})
    for ax, (name, data, cmap, low) in zip(axes, panels):
        image = ax.imshow(data, aspect="auto", vmin=low, vmax=1, cmap=cmap, interpolation="nearest")
        features = _names(result, data.shape[1])
        ax.set_xticks(range(len(features)), features, rotation=90)
        ax.set_title(f"{title} {name}".strip())
        fig.colorbar(image, ax=ax)
    ax = axes[-1]
    rows = range(len(x))
    ax.scatter(split.y[:limit].cpu(), rows, marker="o", facecolors="none", edgecolors="black", label="target")
    ax.scatter(result.outputs[:limit], rows, marker="x", color="red", label="output")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(len(x) - 0.5, -0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def sweep_bars(frame: pd.DataFrame, metric: str = "solved"):
    """One bar chart per swept option, grouped by task."""
    options = list(frame["option"].unique())
    columns = min(4, len(options))
    rows = -(-len(options) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 2.8 * rows), squeeze=False)
    for ax, option in zip(axes.flat, options):
        part = frame[frame["option"] == option]
        table = part.pivot(index="value", columns="task", values=metric).reindex(part["value"].unique())
        table.plot.bar(ax=ax, rot=0, legend=False)
        ax.set_title(f"{option}: {metric}")
        ax.set_xlabel("")
    for ax in axes.flat[len(options):]:
        ax.axis("off")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    return fig
