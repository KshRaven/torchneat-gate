"""NEAT training of one model on one task, recording what the gate does every generation."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torchneat as tn
from torch import Tensor
from torchneat.utils.storage import set_storage_location

from .models import MODELS
from .tasks import Split, Task

__all__ = ["Settings", "Result", "train"]


@dataclass(frozen=True)
class Settings:
    # model
    model: str = "dense"            # "dense" | "route"
    hidden: int = 8
    layers: int = 1
    norm: bool = False
    gate_at: str = "input"          # "input" | "embed"
    levels: int | None = None       # BinaryStepper levels of the output
    # evolution
    genomes: int = 128
    generations: int = 100
    weight_std: float = 1.0
    mutate_power: float = 0.5
    mutate_rate: float = 0.6
    darwin: float = 0.5
    survival: float = 0.5
    elitism: float = 0.5
    # fitness = -(log10(mse) + penalty * mean gate gain)
    penalty: float = 0.1
    log_fitness: bool = True
    stop_when_solved: bool = False
    # runtime
    device: str = "cpu"
    dtype: torch.dtype = torch.float32
    storage: str = "storage"

    def replace(self, **changes) -> "Settings":
        return replace(self, **changes)


@dataclass
class Result:
    """Metrics of the best genome of every generation, gate noise off.

    ``history`` has one dict per generation: ``generation``, ``loss``, ``accuracy``, ``test_accuracy``, ``passed``
    (mean gain), ``relevant`` and ``distractor`` (mean gain on relevant and irrelevant inputs), ``feature_gain``
    (best genome, per gated feature) and ``population_gain`` (whole population, per gated feature).
    """
    task: Task
    seed: int
    history: list[dict] = field(default_factory=list)
    gains: Tensor | None = None         # (records, gated features) of the final best genome
    outputs: Tensor | None = None       # (records,) of the final best genome
    solved_at: int | None = None        # first generation with every training record correct

    def __getitem__(self, name: str) -> list:
        return [row.get(name, float("nan")) for row in self.history]

    @property
    def final(self) -> dict:
        return self.history[-1]


def _config(settings: Settings, seed: int) -> tn.Config:
    directory = Path(settings.storage)
    set_storage_location(str(directory) + "/")
    config = tn.Config("gatelab", str(directory / "configs"))
    sections = {
        "general": dict(min_pop_size=settings.genomes, seed=seed),
        "genome": dict(
            init_type="normal", weight_init_mean=0.0, weight_init_std=settings.weight_std,
            weight_min_value=-np.inf, weight_max_value=np.inf, weight_mutate_power=settings.mutate_power,
            weight_mutate_rate=settings.mutate_rate, weight_replace_rate=0.0, single_structural_mutation=False,
        ),
        "reproduction": dict(
            min_species_size=settings.genomes, purge=1, survival_threshold=settings.survival,
            darwin_multiplier=settings.darwin, elitism=settings.elitism, cross_threshold=0.0,
        ),
        "species": dict(compatibility_threshold=np.inf),
        "stagnation": dict(max_stagnation=1, species_elitism=1),
    }
    for section, values in sections.items():
        for name, value in values.items():
            setattr(getattr(config, section), name, value)
    config.save(verbose=False)
    return config


def _accuracy(outputs: Tensor, target: Tensor, base: int) -> Tensor:
    """Share of records whose output is closest to the target level."""
    level = lambda v: torch.round((v + 1.0) * 0.5 * (base - 1)).clamp(0, base - 1)
    return (level(outputs) == level(target)).float().mean(-1)


def train(
    task: Task, gate: dict | None = None, settings: Settings | None = None, seed: int = 0,
    report: Callable[[dict], None] | None = None,
) -> Result:
    """Evolve a model on ``task``. ``gate`` holds ``mn.Gate`` arguments; ``None`` trains without a gate."""
    settings = settings or Settings()
    tn.set_device(settings.device)
    torch.manual_seed(seed)
    task = task.to(settings.device, settings.dtype)
    if gate is not None and "init_open" in gate:
        gate = {"init_std": settings.weight_std, **gate}
    model = MODELS[settings.model](
        task.inputs, settings.hidden, settings.layers, gate=gate, gate_at=settings.gate_at, norm=settings.norm,
        levels=settings.levels, device=settings.device, dtype=settings.dtype,
    )
    population = tn.Population(settings.genomes, model, _config(settings, seed), init_reporter=False, genera=1)
    result = Result(task, seed)
    noisy = model.gate is not None and model.gate.noise > 0

    def forward(split: Split, keys: list):
        return model(split.x.expand(len(keys), -1, -1), keys=keys)

    def score(outputs: Tensor, gains: Tensor | None) -> tuple[Tensor, Tensor]:
        loss = (outputs - task.train.y).square().mean(-1)
        value = loss.clamp_min(1e-12).log10() if settings.log_fitness else loss
        if gains is not None:
            value = value + settings.penalty * gains.mean((1, 2))
        return value, loss

    @torch.no_grad()
    def evaluate(pop: tn.Population, **_):
        keys = list(pop.genomes)
        model.train()                       # gate noise on while genomes are compared
        outputs, gains = forward(task.train, keys)
        value, loss = score(outputs, gains)
        for key, fitness in zip(keys, value.tolist()):
            pop.genomes[key].fitness = -fitness

        model.eval()
        if noisy:
            outputs, gains = forward(task.train, keys)
            value, loss = score(outputs, gains)
        best = int(value.argmin())
        test_outputs, _ = forward(task.test, [keys[best]])
        row = dict(
            generation=len(result.history) + 1,
            loss=loss[best].item(),
            accuracy=_accuracy(outputs[best], task.train.y, task.base).item(),
            test_accuracy=_accuracy(test_outputs[0], task.test.y, task.base).item(),
        )
        if gains is not None:
            gain = gains[best].float()
            row.update(
                passed=gain.mean().item(),
                feature_gain=gain.mean(0).cpu(),
                population_gain=gains.float().mean((0, 1)).cpu(),
            )
            if settings.gate_at == "input":
                relevant = task.train.relevant
                row["relevant"] = gain[relevant].mean().item()
                if not relevant.all():
                    row["distractor"] = gain[~relevant].mean().item()
            result.gains = gain.cpu()
        result.outputs = outputs[best].cpu()
        result.history.append(row)
        if result.solved_at is None and row["accuracy"] == 1.0:
            result.solved_at = row["generation"]
        if report:
            report(row)

    for _ in range(settings.generations):
        population.run(evaluate, generations=1, verbose=False)
        if settings.stop_when_solved and result.solved_at:
            break
    return result
