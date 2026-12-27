"""Truth-table problems with a known set of relevant inputs per record."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import torch
from torch import Tensor

__all__ = ["Split", "Task", "encode", "xor", "multiplexer"]


@dataclass(frozen=True)
class Split:
    x: Tensor           # (records, features) in [-1, 1]
    y: Tensor           # (records,) target in [-1, 1]
    relevant: Tensor    # (records, features) bool: inputs the target depends on

    def to(self, device: str, dtype: torch.dtype) -> "Split":
        return Split(self.x.to(device, dtype), self.y.to(device, dtype), self.relevant.to(device))


@dataclass(frozen=True)
class Task:
    name: str
    base: int                   # number of distinct input and target levels
    features: list[str]         # input names, for tables and plots
    train: Split
    test: Split                 # same rules, fresh distractor values

    @property
    def inputs(self) -> int:
        return len(self.features)

    def to(self, device: str, dtype: torch.dtype) -> "Task":
        return replace(self, train=self.train.to(device, dtype), test=self.test.to(device, dtype))


def encode(digits: Tensor, base: int) -> Tensor:
    """Digits ``0 .. base-1`` spread evenly over [-1, 1]."""
    return digits.float() * 2.0 / (base - 1) - 1.0


def _table(length: int, base: int) -> Tensor:
    """Every combination of ``length`` base-``base`` digits."""
    return torch.tensor(list(itertools.product(range(base), repeat=length)))


def xor(inputs: int = 2, base: int = 2, distractors: int = 0, repeats: int | None = None,
        seed: int = 0, device: str = "cpu") -> Task:
    """Sum of the inputs modulo ``base`` (XOR for base 2), with optional random inputs that do not matter.

    Without distractors the records are the truth table itself. With distractors every row of the table appears
    ``repeats`` times (default 8) with different random values in the extra inputs.
    """
    if inputs < 2 or base < 2 or distractors < 0:
        raise ValueError("Expected inputs >= 2, base >= 2 and distractors >= 0")
    repeats = repeats or (8 if distractors else 1)
    table = _table(inputs, base).repeat(repeats, 1)
    y = encode(table.sum(1) % base, base)
    rng = torch.Generator().manual_seed(seed)

    def split() -> Split:
        noise = torch.randint(0, base, (len(table), distractors), generator=rng)
        x = encode(torch.cat([table, noise], 1), base)
        relevant = torch.zeros_like(x, dtype=torch.bool)
        relevant[:, :inputs] = True
        return Split(x.to(device), y.to(device), relevant.to(device))

    features = [f"x{i}" for i in range(inputs)] + [f"d{i}" for i in range(distractors)]
    name = f"xor{inputs}" + (f"-base{base}" if base > 2 else "") + (f"+{distractors}d" if distractors else "")
    return Task(name, base, features, split(), split())


def multiplexer(select: int = 1, base: int = 2, device: str = "cpu") -> Task:
    """``select`` address bits choose which of ``2 ** select`` data inputs is the output.

    Only the address bits and the chosen data input are relevant to a record.
    """
    if select < 1 or base < 2:
        raise ValueError("Expected select >= 1 and base >= 2")
    lines = 2 ** select
    address = _table(select, 2)
    data = _table(lines, base)
    a = address.repeat_interleave(len(data), 0)
    d = data.repeat(len(address), 1)
    index = (a * (2 ** torch.arange(select - 1, -1, -1))).sum(1)
    rows = torch.arange(len(a))

    x = torch.cat([encode(a, 2), encode(d, base)], 1)
    y = encode(d[rows, index], base)
    relevant = torch.zeros_like(x, dtype=torch.bool)
    relevant[:, :select] = True
    relevant[rows, select + index] = True
    split = Split(x.to(device), y.to(device), relevant.to(device))
    features = [f"s{i}" for i in range(select)] + [f"d{i}" for i in range(lines)]
    return Task(f"mux{lines}" + (f"-base{base}" if base > 2 else ""), base, features, split, split)
