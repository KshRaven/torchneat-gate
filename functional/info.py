"""Descriptions and settings shown at the start of a run."""
from __future__ import annotations

from rich.console import Console
from rich.table import Table
from rich.text import Text
from torchneat.nn.layers.gate import GATE_OPTIONS

from .train import DEFAULTS, neat_settings
from .variants import PRESET, VARIANTS

__all__ = ["TASK_INFO", "VARIANT_INFO", "METRIC_INFO", "TEST_INFO", "changes", "sections", "show"]

TASK_INFO = {
    "noise":   "4 fixed features of 32 carry the label (static selection)",
    "context": "a flag picks which of two blocks carries the label (input dependent selection)",
    "routing": "a one-hot code picks one of four blocks (several routes)",
    "xor":     "sign of a product of 2 features of 16 (non-linear rule)",
}
VARIANT_INFO = {
    "baseline":    "no gate, the reference for loss and accuracy",
    "library":     "mn.Gate defaults",
    "static":      "one learned mask for every input",
    "dynamic":     "mask computed from each input",
    "linear":      "linear dynamic scorer",
    "lowrank":     "linear scorer of rank 4",
    "ste":         "straight-through gate",
    "soft":        "soft gate",
    "levels4":     "4 gate levels",
    "rescale":     "rescaled output",
    "quiet":       "no gate noise",
    "norm":        "with layer normalisation",
    "residual":    "with the residual path",
    "embed":       "gate on the embedded features",
}
METRIC_INFO = {
    "loss":      "cross entropy on the test split",
    "accuracy":  "correct test predictions",
    "open":      "share of open gates",
    "precision": "open gates that are relevant features",
    "chance":    "precision of a random selection",
    "recall":    "relevant features that are open",
    "evaluate":  "seconds of the seed batch spent evaluating genomes",
    "seconds":   "training time of the seed batch, evaluation and evolution",
}
TEST_INFO = {
    "test_shapes_and_seed":                "tasks have consistent shapes and repeat for the same seed",
    "test_irrelevant_features_do_not_matter": "every sample of a task depends on the same number of features",
    "test_short_run":                      "2 generations of 8 genomes for baseline, dynamic and embed on context",
    "test_batched_seeds":                  "two seeds trained in one population report separately",
}


def _gate_values(options: dict) -> dict:
    return {"static": False, "dim": -1, "groups": None, "mode": "hard", "levels": 2, **GATE_OPTIONS, **options}


def changes(name: str, extra: dict | None = None) -> str:
    """Gate and model options of a variant that differ from the preset."""
    model = VARIANTS[name]
    if model.get("gate") is None:
        return "no gate"
    preset = _gate_values(PRESET)
    gate = _gate_values({**model["gate"], **(extra or {})})
    found = {k: v for k, v in gate.items() if v != preset.get(k)}
    found.update({k: v for k, v in model.items() if k != "gate"})
    return " ".join(f"{k}={v}" for k, v in found.items()) or "preset"


def sections(
    tasks, variants, settings: dict | None = None, seeds=(0,), grid: dict | None = None,
) -> list[tuple[str, tuple[str, ...], list[tuple]]]:
    """``(title, columns, rows)`` for everything a benchmark session uses."""
    used = {**DEFAULTS, **(settings or {}), "seed": ", ".join(map(str, seeds))}
    result = [
        ("benchmark", ("setting", "value"), list(used.items())),
        ("NEAT", ("section", "setting", "value"),
         [(section, k, v) for section, values in neat_settings({**used, "seed": seeds[0]}).items()
          for k, v in values.items()]),
    ]
    if any(VARIANTS[name].get("gate") is not None for name in variants):
        result.append(("gate preset", ("option", "value"), list(_gate_values(PRESET).items())))
    if grid:
        result.append(("gate grid", ("option", "values"), [(k, ", ".join(map(str, v))) for k, v in grid.items()]))
    result += [
        ("variants", ("variant", "description", "differs from preset"),
         [(name, VARIANT_INFO.get(name, ""), changes(name)) for name in variants]),
        ("tasks", ("task", "label depends on"), [(name, TASK_INFO.get(name, "")) for name in tasks]),
        ("metrics (test split, best genome, gate noise off)", ("metric", "meaning"), list(METRIC_INFO.items())),
    ]
    return result


def show(console: Console, data: list[tuple[str, tuple[str, ...], list[tuple]]]) -> None:
    for title, columns, rows in data:
        table = Table(title=title, title_justify="left", title_style="bold cyan")
        for column in columns:
            table.add_column(column, overflow="fold")
        for row in rows:
            table.add_row(*(Text(str(cell)) for cell in row))
        console.print(table)
