"""Compare gate variants and option grids over the tasks.

    python bench.py                                   # every task, baseline / static / dynamic
    python bench.py --tasks context --variants dynamic linear --seeds 0 1 2
    python bench.py --variants dynamic --grid init_open=0.7,0.9 noise=0,0.5 --set penalty=0.05
    python bench.py --list
    python bench.py --plain                           # line output instead of the live view
"""
from __future__ import annotations

import argparse
import ast
import csv
import itertools
import statistics
from pathlib import Path

from rich.console import Console

print("loading torch and torchneat ...", flush=True)

from functional.info import TASK_INFO, changes, sections, show
from functional.tasks import TASKS
from functional.train import DEFAULTS, run_seeds
from functional.ui import Dashboard
from functional.variants import VARIANTS

METRICS = ("loss", "accuracy", "open", "precision", "chance", "recall", "evaluate", "seconds")


def value(text: str):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _cell(values: list[float]) -> str:
    """Mean, with the standard deviation across seeds when there are several."""
    spread = f" ±{statistics.stdev(values):.3f}" if len(values) > 1 else ""
    return f"{statistics.mean(values):.3f}{spread}"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--variants", nargs="+", default=["baseline", "static", "dynamic"], choices=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--grid", nargs="*", default=[], help="gate option=v1,v2 ... (all combinations)")
    parser.add_argument("--set", nargs="*", default=[], help=f"training setting=value, one of {', '.join(DEFAULTS)}")
    parser.add_argument("--output", default="results/results.csv")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--plain", action="store_true", help="progress as lines instead of the live view")
    args = parser.parse_args(argv)
    if args.list:
        print("tasks:", ", ".join(TASKS), "\nvariants:", ", ".join(VARIANTS))
        return

    settings = {k: value(v) for k, v in (item.split("=", 1) for item in args.set)}
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        parser.error(f"unknown settings: {sorted(unknown)}")
    axes = {k: [value(v) for v in vs.split(",")] for k, vs in (item.split("=", 1) for item in args.grid)}

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["task", "variant", "options", "seed", *METRICS]
    jobs = []
    for task, name in itertools.product(args.tasks, args.variants):
        base = VARIANTS[name]
        combos = [()] if base.get("gate") is None else list(itertools.product(*axes.values()))
        for combo in combos:
            extra = dict(zip(axes, combo))
            model = dict(base)
            if base.get("gate") is not None:
                model["gate"] = {**base["gate"], **extra}
            label = " ".join(f"{k}={v}" for k, v in extra.items())
            notes = {"task": TASK_INFO[task], "gate": changes(name, extra)}
            jobs.append((task, name, label, model, notes))

    used = {**DEFAULTS, **settings}
    header = (f"{len(jobs)} batches of {len(args.seeds)} seeds, {used['generations']} generations of {used['genomes']} genomes "
              f"on {used['device']}, results in {path}")
    groups: dict[tuple, list[dict]] = {}
    show(Console(), sections(args.tasks, args.variants, settings, args.seeds, axes))
    with path.open("w", newline="") as file, \
            Dashboard(len(jobs), used["generations"], header, METRICS, args.plain) as view:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for task, name, label, model, notes in jobs:
            view.begin(task, name, label, args.seeds, notes)
            rows = run_seeds(task, model, args.seeds, settings, report=view.report)
            for seed, metrics in zip(args.seeds, rows):
                writer.writerow(dict(task=task, variant=name, options=label, seed=seed, **metrics))
            file.flush()
            groups[task, name, label] = rows
            view.finish(task, name, label, args.seeds, rows)

    print("\n| task | variant | options | " + " | ".join(METRICS[:-1]) + " |")
    print("|" + "---|" * (3 + len(METRICS) - 1))
    for (task, name, label), rows in groups.items():
        cells = [_cell([r[k] for r in rows]) if k in rows[0] else "-" for k in METRICS[:-1]]
        print(f"| {task} | {name} | {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
