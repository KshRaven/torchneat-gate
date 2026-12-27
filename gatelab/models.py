"""Small evolvable dense networks with an optional gate."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchneat.nn as mn
from torch import Tensor

__all__ = ["BinaryStepper", "DenseNet", "RouteNet", "MODELS", "PRESET"]

# Starting point that lets gates move within a short run; compare against the library defaults (an empty dict).
PRESET = dict(margin=2.0, weight_scale=2.0, dynamic_range=4.0, noise=0.25, normalize=True)


class BinaryStepper(mn.NeatModule):
    """Turns ``outputs * bits`` raw values into ``outputs`` values on ``levels`` evenly spaced steps of [-1, 1].

    Each raw value passes through tanh and acts as one bit; the bits form a binary number that is binned into
    ``levels``, so resolution comes from the number of saturated outputs instead of their precision.
    """

    def __init__(self, outputs: int, levels: int):
        if levels < 2:
            raise ValueError(f"levels must be >= 2, got {levels}")
        bits = int(levels - 1).bit_length()
        super().__init__(outputs=outputs, levels=levels)
        self.outputs, self.levels, self.bits = outputs, levels, bits

    def forward(self, tensor: Tensor, keys=None) -> Tensor:
        bits = ((torch.tanh(tensor) + 1.0) * 0.5).unflatten(-1, (self.outputs, self.bits))
        weights = 2.0 ** torch.arange(self.bits - 1, -1, -1, device=tensor.device, dtype=tensor.dtype)
        state = (bits * weights).sum(-1)
        index = torch.floor((state + 0.5) * self.levels / 2 ** self.bits).clamp(0, self.levels - 1)
        return index / (self.levels - 1) * 2.0 - 1.0


class DenseNet(mn.Model):
    """``inputs -> [gate] -> dense -> [gate] -> dense x layers -> dense -> output``.

    Args:
        inputs: number of input features.
        hidden: width of the hidden layers.
        layers: hidden layers after the input layer.
        gate: ``mn.Gate`` keyword arguments, ``{}`` for the library defaults, ``None`` for no gate.
        gate_at: ``"input"`` gates the raw inputs, ``"embed"`` gates the output of the input layer.
        norm: apply layer normalisation before every activation.
        levels: snap the output to this many levels with a ``BinaryStepper``; ``None`` uses tanh.
        activation: module class applied after every layer except the last.
    """

    def __init__(
        self, inputs: int, hidden: int = 8, layers: int = 1, gate: dict | None = None, gate_at: str = "input",
        norm: bool = False, levels: int | None = None, activation: type[nn.Module] = nn.Tanh,
        device: str = "cpu", dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if gate_at not in ("input", "embed"):
            raise ValueError(f"'gate_at' must be 'input' or 'embed', got '{gate_at}'")
        self.gate_at = gate_at
        width = self._width(hidden)
        size = inputs if gate_at == "input" else hidden
        self.gate = None if gate is None else mn.Gate(size, device=device, dtype=dtype, **gate)
        self.embed = mn.Linear(inputs, hidden, True, device, dtype)
        self.blocks = nn.ModuleList([mn.Linear(width, width, True, device, dtype) for _ in range(layers)])
        self.norms = nn.ModuleList([
            mn.LayerNorm(width, device=device, dtype=dtype) if norm else nn.Identity() for _ in range(layers + 1)
        ])
        self.activation = activation()
        bits = 1 if levels is None else int(levels - 1).bit_length()
        self.head = mn.Linear(width, bits, True, device, dtype)
        self.stepper = None if levels is None else BinaryStepper(1, levels)

    def _width(self, hidden: int) -> int:
        return hidden

    def _branch(self, h: Tensor) -> Tensor:
        return h

    def _merge(self, h: Tensor) -> Tensor:
        return h

    def forward(self, x: Tensor, keys=None) -> tuple[Tensor, Tensor | None]:
        """``x`` is ``(genomes, records, inputs)``; returns ``(output (genomes, records), gains or None)``."""
        gains = None
        if self.gate is not None and self.gate_at == "input":
            x, gains = self.gate(x, keys=keys, return_mask=True)
        h = self.embed(x, keys=keys)
        if self.gate is not None and self.gate_at == "embed":
            h, gains = self.gate(h, keys=keys, return_mask=True)
        h = self._branch(h)
        h = self._activate(h, 0, keys)
        for i, block in enumerate(self.blocks, 1):
            h = self._activate(block(h, keys=keys), i, keys)
        out = self.head(self._merge(h), keys=keys)
        out = torch.tanh(out) if self.stepper is None else self.stepper(out, keys=keys)
        return out.squeeze(-1), gains

    def _activate(self, h: Tensor, index: int, keys) -> Tensor:
        norm = self.norms[index]
        if isinstance(norm, mn.NeatModule):
            h = norm(h, keys=keys)
        return self.activation(h)


class RouteNet(DenseNet):
    """``DenseNet`` whose hidden layers run on two halves of the embedding and subtract them before the head.

    The halves sit on a new dimension after the record axis, ``(genomes, records, 2, hidden // 2)``, so both share
    the hidden weights and are computed in one pass.
    """

    def _width(self, hidden: int) -> int:
        if hidden % 2:
            raise ValueError(f"RouteNet needs an even 'hidden', got {hidden}")
        return hidden // 2

    def _branch(self, h: Tensor) -> Tensor:
        return h.unflatten(-1, (2, h.shape[-1] // 2))

    def _merge(self, h: Tensor) -> Tensor:
        return h[..., 0, :] - h[..., 1, :]


MODELS = {"dense": DenseNet, "route": RouteNet}
