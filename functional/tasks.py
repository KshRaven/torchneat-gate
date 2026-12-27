"""Synthetic classification tasks with a known set of relevant input features per sample."""
from __future__ import annotations

from typing import Callable, NamedTuple

import torch
from torch import Tensor

__all__ = ["Split", "Task", "TASKS", "make_task"]


class Split(NamedTuple):
    x: Tensor           # (records, features)
    y: Tensor           # (records,) class index
    relevant: Tensor    # (records, features) bool: features the label depends on


class Task(NamedTuple):
    train: Split
    test: Split
    features: int
    classes: int


def _noise(rng: torch.Generator, records: int, informative: int = 4, distractors: int = 28, test: int | None = None):
    """A fixed subset carries the label, the rest is noise (static selection)."""
    features = informative + distractors
    teacher = torch.randn(informative, 3, generator=rng)
    order = torch.randperm(features, generator=rng)[:informative]

    def sample(n: int) -> Split:
        x = torch.randn(n, features, generator=rng)
        relevant = torch.zeros(n, features, dtype=torch.bool)
        relevant[:, order] = True
        return Split(x, (x[:, order] @ teacher).argmax(-1), relevant)

    return sample(records), sample(test or records), features, 3


def _context(rng: torch.Generator, records: int, width: int = 8, test: int | None = None):
    """A flag picks which of two blocks carries the label (input dependent selection)."""
    features = 1 + 2 * width
    teachers = torch.randn(2, width, 3, generator=rng)

    def sample(n: int) -> Split:
        x = torch.randn(n, features, generator=rng)
        side = torch.randint(0, 2, (n,), generator=rng)
        x[:, 0] = side.float() * 2.0 - 1.0
        blocks = x[:, 1:].view(n, 2, width)
        chosen = blocks[torch.arange(n), side]
        relevant = torch.zeros(n, features, dtype=torch.bool)
        relevant[:, 0] = True
        relevant[:, 1:].view(n, 2, width)[torch.arange(n), side] = True
        return Split(x, torch.einsum("nw,nwc->nc", chosen, teachers[side]).argmax(-1), relevant)

    return sample(records), sample(test or records), features, 3


def _routing(rng: torch.Generator, records: int, blocks: int = 4, width: int = 4, test: int | None = None):
    """A one-hot code routes one of several blocks to the output."""
    features = blocks + blocks * width
    teacher = torch.randn(width, 3, generator=rng)

    def sample(n: int) -> Split:
        x = torch.randn(n, features, generator=rng)
        route = torch.randint(0, blocks, (n,), generator=rng)
        x[:, :blocks] = torch.nn.functional.one_hot(route, blocks).float() * 2.0 - 1.0
        chosen = x[:, blocks:].view(n, blocks, width)[torch.arange(n), route]
        relevant = torch.zeros(n, features, dtype=torch.bool)
        relevant[:, :blocks] = True
        relevant[:, blocks:].view(n, blocks, width)[torch.arange(n), route] = True
        return Split(x, (chosen @ teacher).argmax(-1), relevant)

    return sample(records), sample(test or records), features, 3


def _xor(rng: torch.Generator, records: int, distractors: int = 14, test: int | None = None):
    """Sign of a product of two features among noise (needs the non-linearity)."""
    features = 2 + distractors
    pair = torch.randperm(features, generator=rng)[:2]

    def sample(n: int) -> Split:
        x = torch.randn(n, features, generator=rng)
        relevant = torch.zeros(n, features, dtype=torch.bool)
        relevant[:, pair] = True
        return Split(x, (x[:, pair[0]] * x[:, pair[1]] > 0).long(), relevant)

    return sample(records), sample(test or records), features, 2


TASKS: dict[str, Callable] = {"noise": _noise, "context": _context, "routing": _routing, "xor": _xor}


def make_task(name: str, records: int = 2048, seed: int = 0, device: str = "cpu", **options) -> Task:
    if name not in TASKS:
        raise ValueError(f"Unknown task '{name}', use one of {tuple(TASKS)}")
    train, test, features, classes = TASKS[name](torch.Generator().manual_seed(seed), records, **options)
    move = lambda split: Split(*(t.to(device) for t in split))
    return Task(move(train), move(test), features, classes)
