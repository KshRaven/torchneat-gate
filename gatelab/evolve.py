"""NEAT training of one model on one task, recording what the gate does every generation."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torchneat as tn
from torch import Tensor
from torchneat.utils.storage import set_storage_location

from .models import MODELS
from .report import Progress, duration, say, show_model, show_setup
from .tasks import Split, Task

__all__ = ["Settings", "Result", "neat_settings", "train"]

_compiled = False       # numba kernels are compiled on first use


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
    # output
    verbose: int = 2                # 0 silent, 1 one line per run, 2 setup, model and generations
    log_every: int = 10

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


def neat_settings(settings: Settings, seed: int) -> dict[str, dict]:
    """NEAT configuration values by config section."""
    return {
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


def _config(sections: dict[str, dict], storage: str) -> tn.Config:
    directory = Path(storage)
    set_storage_location(str(directory) + "/")
    config = tn.Config("gatelab", str(directory / "configs"))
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
    report: Callable[[dict], None] | None = None, label: str = "", progress: Progress | None = None,
    describe: bool = True,
) -> Result:
    """Evolve a model on ``task``. ``gate`` holds ``mn.Gate`` arguments; ``None`` trains without a gate."""
    global _compiled
    settings = settings or Settings()
    loud, detail = settings.verbose >= 1, settings.verbose >= 2
    start = time.perf_counter()
    name = " | ".join(filter(None, [progress.position if progress else "", task.name, label, f"seed {seed}"]))
    if loud:
        say(f"\n> {name}")
    tn.set_device(settings.device)
    torch.manual_seed(seed)
    task = task.to(settings.device, settings.dtype)
    if gate is not None and "init_open" in gate:
        gate = {"init_std": settings.weight_std, **gate}
    neat = neat_settings(settings, seed)
    if detail and describe:
        show_setup(task, gate, settings, neat)
        say("  building model")
    model = MODELS[settings.model](
        task.inputs, settings.hidden, settings.layers, gate=gate, gate_at=settings.gate_at, norm=settings.norm,
        levels=settings.levels, device=settings.device, dtype=settings.dtype,
    )
    if loud and (detail or not _compiled):
        say(f"  creating population of {settings.genomes} genomes on {settings.device}")
    population = tn.Population(settings.genomes, model, _config(neat, settings.storage), init_reporter=False, genera=1)
    if detail and describe:
        show_model(model)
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

        number = row["generation"]
        first_solve = result.solved_at == number
        if detail and (number == 1 or number % max(1, settings.log_every) == 0
                       or number == settings.generations or first_solve):
            spent = time.perf_counter() - began
            left = spent / number * (settings.generations - number)
            gates = "".join(f" | {key} {row[key]:.2f}" for key in ("passed", "relevant", "distractor") if key in row)
            say(f"  gen {number:4}/{settings.generations} | loss {row['loss']:.4f} | acc {row['accuracy']:.0%}"
                f" | test {row['test_accuracy']:.0%}{gates} | {duration(spent)} elapsed, {duration(left)} left"
                + (" | solved" if first_solve else ""))

    if loud and not _compiled:
        say("  generation 1: numba compiles its kernels on first use, so this one takes longer")
    began = time.perf_counter()
    for _ in range(settings.generations):
        population.run(evaluate, generations=1, verbose=False)
        _compiled = True
        if settings.stop_when_solved and result.solved_at:
            break
    if loud:
        solved = f"solved at generation {result.solved_at}" if result.solved_at else "not solved"
        final = result.final
        say(f"  finished in {duration(time.perf_counter() - start)}: {solved}, "
            f"loss {final['loss']:.4f}, accuracy {final['accuracy']:.0%}")
    if progress:
        line = progress.finish()
        if loud:
            say(f"  {line}")
    return result
