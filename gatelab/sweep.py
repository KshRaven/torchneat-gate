"""Change one ``Gate`` option at a time against a common base to find good defaults."""
from __future__ import annotations

from statistics import median
from typing import Iterable

import pandas as pd

from .evolve import Settings, train
from .report import Progress, say
from .tasks import Task

__all__ = ["OPTIONS", "run_variants", "compare", "sweep", "best_values"]

# option -> values to try
OPTIONS: dict[str, list] = {
    "static": [False, True],
    "mode": ["hard", "soft", "ste"],
    "temperature": [0.5, 1.0, 2.0],
    "levels": [2, 4, 8],
    "margin": [0.0, 2.0, 6.0],
    "weight_scale": [1.0, 2.0, 4.0],
    "normalize": [False, True],
    "init_open": [None, 0.5, 0.9],
    "bound": [None, 8.0],
    "noise": [0.0, 0.25, 0.5, 1.0],
    "noise_learn": [False, True],
    "dynamic_mode": ["elementwise", "linear"],
    "rank": [None, 1, 2],
    "input_stat": ["value", "abs", "square"],
    "input_norm": [True, False],
    "dynamic_range": [1.0, 2.0, 4.0],
    "dynamic_scale": [0.5, 1.0, 2.0],
    "min_open": [0, 1],
    "rescale": [False, True],
}

# options that only act together with another one
NEEDS: dict[str, dict] = {
    "temperature": {"mode": "soft"},
    "rank": {"dynamic_mode": "linear"},
    "noise_learn": {"noise": 0.5},
}


def run_variants(
    task: Task, variants: dict[str, dict | None], settings: Settings | None = None,
    seeds: Iterable[int] = range(3), progress: Progress | None = None,
) -> dict:
    """``{label: [result per seed]}``. The setup of each variant is printed with its first seed."""
    settings, seeds = settings or Settings(), list(seeds)
    progress = progress or Progress(len(variants) * len(seeds))
    return {
        label: [train(task, gate, settings, seed, label=label, progress=progress, describe=seed == seeds[0])
                for seed in seeds]
        for label, gate in variants.items()
    }


def compare(
    tasks: Iterable[Task], variants: dict[str, dict | None], settings: Settings | None = None,
    seeds: Iterable[int] = range(5), progress: Progress | None = None,
) -> pd.DataFrame:
    """One row per task and variant, averaged over the seeds."""
    settings = settings or Settings(stop_when_solved=True, verbose=1)
    tasks, seeds, rows = list(tasks), list(seeds), []
    progress = progress or Progress(len(tasks) * len(variants) * len(seeds))
    for task in tasks:
        for label, results in run_variants(task, variants, settings, seeds, progress).items():
            solved = [r.solved_at for r in results if r.solved_at]
            row = dict(
                task=task.name, variant=label, solved=len(solved) / len(seeds),
                generations=median(solved) if solved else float("nan"),
            )
            for name in ("loss", "accuracy", "test_accuracy", "relevant", "distractor"):
                values = [r.final[name] for r in results if name in r.final]
                row[name] = sum(values) / len(values) if values else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def sweep(
    tasks: Iterable[Task], options: Iterable[str] | None = None, base: dict | None = None,
    settings: Settings | None = None, seeds: Iterable[int] = range(5),
) -> pd.DataFrame:
    """Try every value of ``options`` on top of ``base`` (``{}``: the library defaults)."""
    tasks, seeds, base = list(tasks), list(seeds), dict(base or {})
    options = list(options or OPTIONS)
    progress = Progress(sum(len(OPTIONS[name]) for name in options) * len(tasks) * len(seeds))
    say(f"sweep: {len(options)} options, {len(tasks)} tasks, {len(seeds)} seeds = {progress.total} runs")
    frames = []
    for number, name in enumerate(options, 1):
        say(f"\n--- option {number}/{len(options)}: {name} {OPTIONS[name]} ---")
        variants = {str(value): {**base, **NEEDS.get(name, {}), name: value} for value in OPTIONS[name]}
        frame = compare(tasks, variants, settings, seeds, progress).rename(columns={"variant": "value"})
        frame.insert(0, "option", name)
        say(frame.to_string(index=False))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def best_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Best value of every option across tasks: most solved, then fewest generations, then accuracy."""
    stats = frame.groupby(["option", "value"], sort=False)[["solved", "generations", "test_accuracy"]].mean()
    ranked = stats.reset_index().sort_values(
        ["solved", "generations", "test_accuracy"], ascending=[False, True, False], na_position="last")
    return ranked.groupby("option", sort=False).head(1).sort_values("option").reset_index(drop=True)
