"""Change one ``Gate`` option at a time against a common base to find good defaults."""
from __future__ import annotations

from statistics import median
from typing import Callable, Iterable

import pandas as pd

from .evolve import Settings, train
from .tasks import Task

__all__ = ["OPTIONS", "compare", "sweep", "best_values"]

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


def compare(
    tasks: Iterable[Task], variants: dict[str, dict | None], settings: Settings | None = None,
    seeds: Iterable[int] = range(5), report: Callable[[dict], None] | None = None,
) -> pd.DataFrame:
    """One row per task and variant, averaged over the seeds."""
    settings = settings or Settings(stop_when_solved=True)
    seeds, rows = list(seeds), []
    for task in tasks:
        for label, gate in variants.items():
            results = [train(task, gate, settings, seed) for seed in seeds]
            solved = [r.solved_at for r in results if r.solved_at]
            row = dict(
                task=task.name, variant=label, solved=len(solved) / len(seeds),
                generations=median(solved) if solved else float("nan"),
            )
            for name in ("loss", "accuracy", "test_accuracy", "relevant", "distractor"):
                values = [r.final[name] for r in results if name in r.final]
                row[name] = sum(values) / len(values) if values else float("nan")
            rows.append(row)
            if report:
                report(row)
    return pd.DataFrame(rows)


def sweep(
    tasks: Iterable[Task], options: Iterable[str] | None = None, base: dict | None = None,
    settings: Settings | None = None, seeds: Iterable[int] = range(5),
    report: Callable[[dict], None] | None = None,
) -> pd.DataFrame:
    """Try every value of ``options`` on top of ``base`` (``{}``: the library defaults)."""
    tasks, seeds, base = list(tasks), list(seeds), dict(base or {})
    frames = []
    for name in options or OPTIONS:
        variants = {str(value): {**base, **NEEDS.get(name, {}), name: value} for value in OPTIONS[name]}
        frame = compare(tasks, variants, settings, seeds, report).rename(columns={"variant": "value"})
        frame.insert(0, "option", name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def best_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Best value of every option across tasks: most solved, then fewest generations, then accuracy."""
    stats = frame.groupby(["option", "value"], sort=False)[["solved", "generations", "test_accuracy"]].mean()
    ranked = stats.reset_index().sort_values(
        ["solved", "generations", "test_accuracy"], ascending=[False, True, False], na_position="last")
    return ranked.groupby("option", sort=False).head(1).sort_values("option").reset_index(drop=True)
