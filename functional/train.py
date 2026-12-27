"""NEAT optimisation of one variant on one task, with the classification loss as the direct fitness.

Seeds are trained together: each one is a genus of a single population with its own task data, so one forward pass
evaluates every genome of every seed while reproduction stays within a seed."""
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

__all__ = ["run", "run_seeds", "neat_settings", "DEFAULTS"]

DEFAULTS = dict(
    genomes=256, generations=40, records=512, batch=256, test_records=2048, dim=32, penalty=0.2, seed=0, device="auto",
    weight_std=0.5, mutate_power=0.1, darwin=0.5, log_every=5,
    log_fitness=True,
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
            elitism=0.50, cross_threshold=0.0,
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


def run(
    task_name: str, model_options: dict, settings: dict | None = None, output: str = "storage",
    report: Callable[[str, int, dict], None] | None = None, capture: dict | None = None,
) -> dict:
    """``run_seeds`` for the single seed in ``settings``."""
    seed = {**DEFAULTS, **(settings or {})}["seed"]
    return run_seeds(task_name, model_options, [seed], settings, output, report, capture)[0]


def run_seeds(
    task_name: str, model_options: dict, seeds: list[int], settings: dict | None = None, output: str = "storage",
    report: Callable[[str, int, dict], None] | None = None, capture: dict | None = None, history: list | None = None,
) -> list[dict]:
    """Train every seed at once and return, per seed, the metrics of its best genome (test split, gate noise off).

    ``report(stage, generation, metrics)`` is called at every setup step and after every generation, with the metrics
    averaged over the seeds. ``history`` receives one entry per seed every ``log_every`` generations. ``capture``
    receives ``gains`` and ``relevant`` (records, features) of the last seed's final best genome for plotting.
    ``seconds`` and ``evaluate`` are those of the whole batch.
    """
    report = report or (lambda *_: None)
    settings = {**DEFAULTS, **(settings or {}), "seed": seeds[0]}
    device = settings["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tn.set_device(device)                               # NEAT backend: reproduction and parameter updates
    directory = Path(output)
    set_storage_location(str(directory) + "/")
    torch.manual_seed(seeds[0])

    report("building task data", 0, {})
    tasks = [make_task(task_name, settings["records"], seed, device, test=settings["test_records"]) for seed in seeds]
    train_x, train_y = (torch.stack([getattr(task.train, name) for task in tasks]) for name in ("x", "y"))
    test_x, test_y, relevant = (torch.stack([getattr(task.test, name) for task in tasks])
                                for name in ("x", "y", "relevant"))
    report("building model", 0, {})
    model = BenchModel(tasks[0].features, tasks[0].classes, settings["dim"], device=device, **model_options)
    report("creating population", 0, {})
    population = tn.Population(
        settings["genomes"], model, _config(settings, directory), init_reporter=False, genera=len(seeds),
    )
    results: list[dict] = [{} for _ in seeds]
    state = {"generation": 0, "evaluate": 0.0}

    @torch.no_grad()
    def evaluate(pop: tn.Population, **_):
        began = time.perf_counter()
        slot_of = {genus: slot for slot, genus in enumerate(pop.genera)}
        keys = list(pop.genomes)
        slots = [slot_of[pop.genomes[key].genus] for key in keys]
        rows = torch.tensor(slots, device=device)
        model.train()                                   # gate noise on while genomes are compared
        index = torch.randperm(train_y.shape[1], device=device)[:settings["batch"]]
        x = train_x[:, index][rows]                     # (genomes of all seeds, batch, features)
        y = train_y[:, index][rows]
        logits, gains = model(x, keys=keys)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view(len(keys), -1).mean(1)
        # log10 widens the gaps between low losses, which parent selection weights by value
        score = loss.clamp_min(1e-12).log10() if settings["log_fitness"] else loss
        if gains is not None:
            score = score + settings["penalty"] * (gains > 0).float().mean((1, 2))
        values = score.tolist()                          # one transfer for the whole population
        for key, value in zip(keys, values):
            pop.genomes[key].fitness = -value

        generation = state["generation"]
        if generation % settings["log_every"] == 0 or generation == settings["generations"]:
            best: list = [None] * len(seeds)
            for value, key, slot in zip(values, keys, slots):
                if best[slot] is None or value < best[slot][0]:
                    best[slot] = (value, key)
            measure([key for _, key in best])
            if history is not None:
                history.extend({"seed": s, "generation": generation, **r} for s, r in zip(seeds, results))
        state["evaluate"] += time.perf_counter() - began

    def measure(best: list[int]) -> None:
        """One forward pass for the best genome of every seed."""
        model.eval()
        logits, gains = model(test_x, keys=best)
        names = ["loss", "accuracy"]
        columns = [
            F.cross_entropy(logits.flatten(0, 1), test_y.flatten(), reduction="none").view_as(test_y).mean(1),
            (logits.argmax(-1) == test_y).float().mean(1),
        ]
        if gains is not None:
            names.append("open")
            columns.append((gains > 0).float().mean((1, 2)))
            if model.where == "input":
                opened = (gains > 0).expand_as(relevant)
                hit = (opened & relevant).sum((1, 2))
                names += ["precision", "recall", "chance"]      # chance: precision of a random selection
                columns += [
                    hit / opened.sum((1, 2)).clamp_min(1), hit / relevant.sum((1, 2)).clamp_min(1),
                    relevant.float().mean((1, 2)),
                ]
                if capture is not None and state["generation"] == settings["generations"]:
                    capture.update(gains=gains[-1, :64].cpu(), relevant=relevant[-1, :64].cpu())
        for result, row in zip(results, torch.stack(columns, 1).tolist()):
            result.update(zip(names, row))

    start = time.perf_counter()
    report(f"first generation on {device} (NEAT backend: {tn.get_device()})", 0, {})
    for generation in range(settings["generations"]):
        state["generation"] = generation + 1
        population.run(evaluate, generations=1, verbose=False)
        mean = {name: sum(r[name] for r in results) / len(results) for name in results[0]}
        report("evolving", generation + 1, mean)
    seconds, spent = round(time.perf_counter() - start, 1), round(state["evaluate"], 1)
    for result in results:
        result.update(evaluate=spent, seconds=seconds)      # the rest of `seconds` is evolution
    return results
