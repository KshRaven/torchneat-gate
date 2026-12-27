"""NEAT optimisation of one variant on one task, with the classification loss as the direct fitness."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
import torchneat as tn
from torchneat.utils.storage import set_storage_location

from .model import BenchModel
from .tasks import make_task

__all__ = ["run", "neat_settings", "DEFAULTS"]

DEFAULTS = dict(
    genomes=128, generations=50, records=1024, batch=512, dim=32, penalty=0.05, seed=0, device="cpu",
    weight_std=0.5, mutate_power=0.1, darwin=0.5,
)


def neat_settings(settings: dict) -> dict[str, dict]:
    """NEAT configuration values by config section."""
    return {
        "general": dict(min_pop_size=settings["genomes"], seed=settings["seed"]),
        "genome": dict(
            init_type="normal", weight_init_mean=0.0, weight_init_std=settings["weight_std"],
            weight_min_value=-np.inf, weight_max_value=np.inf, weight_mutate_power=settings["mutate_power"],
            weight_mutate_rate=0.60, weight_replace_rate=0.00, single_structural_mutation=False,
        ),
        "reproduction": dict(
            min_species_size=settings["genomes"], purge=1, survival_threshold=0.50, darwin_multiplier=0.50,
            elitism=0.50,
        ),
        "species": dict(compatibility_threshold=np.inf),
        "stagnation": dict(max_stagnation=1, species_elitism=1),
    }


def _config(settings: dict, directory: Path) -> tn.Config:
    config = tn.Config("gatebench", str(directory / "configs"))
    for section, values in neat_settings(settings).items():
        for name, value in values.items():
            setattr(getattr(config, section), name, value)
    config.save(verbose=False)
    return config


def _selection(gains: torch.Tensor, relevant: torch.Tensor) -> tuple[float, float]:
    """Precision and recall of the open gates against the relevant features."""
    opened = gains > 0
    hit = (opened & relevant).sum().item()
    return hit / max(opened.sum().item(), 1), hit / max(relevant.sum().item(), 1)


def run(
    task_name: str, model_options: dict, settings: dict | None = None, output: str = "storage",
    report: Callable[[str, int, dict], None] | None = None, capture: dict | None = None,
) -> dict:
    """Train and return the metrics of the last generation's best genome (test split, gate noise off).

    ``report(stage, generation, metrics)`` is called at every setup step and after every generation.
    ``capture`` receives ``gains`` and ``relevant`` (records, features) of the final best genome for plotting.
    """
    report = report or (lambda *_: None)
    settings = {**DEFAULTS, **(settings or {})}
    device = settings["device"]
    tn.set_device(device)
    directory = Path(output)
    set_storage_location(str(directory) + "/")
    torch.manual_seed(settings["seed"])

    report("building task data", 0, {})
    task = make_task(task_name, settings["records"], settings["seed"], device)
    report("building model", 0, {})
    model = BenchModel(task.features, task.classes, settings["dim"], device=device, **model_options)
    report("creating population", 0, {})
    population = tn.Population(settings["genomes"], model, _config(settings, directory), init_reporter=False)
    result: dict = {}

    @torch.no_grad()
    def evaluate(pop: tn.Population, **_):
        keys = list(pop.genomes)
        model.train()                                   # gate noise on while genomes are compared
        index = torch.randperm(len(task.train.y), device=device)[:settings["batch"]]
        x = task.train.x[index].unsqueeze(0).expand(len(keys), -1, -1)
        y = task.train.y[index]
        logits, gains = model(x, keys=keys)
        loss = F.cross_entropy(logits.flatten(0, 1), y.repeat(len(keys)), reduction="none").view(len(keys), -1).mean(1)
        score = loss if gains is None else loss + settings["penalty"] * (gains > 0).float().mean((1, 2))
        for key, value in zip(keys, score.tolist()):
            pop.genomes[key].fitness = -value

        model.eval()
        best = [keys[int(score.argmin())]]
        logits, gains = model(task.test.x.unsqueeze(0), keys=best)
        result.update(
            loss=F.cross_entropy(logits[0], task.test.y).item(),
            accuracy=(logits[0].argmax(-1) == task.test.y).float().mean().item(),
        )
        if gains is not None:
            result["open"] = (gains > 0).float().mean().item()
            if model.where == "input":
                result["precision"], result["recall"] = _selection(gains[0], task.test.relevant)
                result["chance"] = task.test.relevant.float().mean().item()   # precision of a random selection
                if capture is not None:
                    capture.update(gains=gains[0, :64].cpu(), relevant=task.test.relevant[:64].cpu())

    start = time.perf_counter()
    report(f"first generation on {device}", 0, {})
    for generation in range(settings["generations"]):
        population.run(evaluate, generations=1, verbose=False)
        report("evolving", generation + 1, result)
    result["seconds"] = round(time.perf_counter() - start, 1)
    return result
