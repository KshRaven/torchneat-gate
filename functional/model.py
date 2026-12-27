"""One evolvable classifier with the gate either on the raw inputs or on the embedded features."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchneat.nn as mn
from torch import Tensor

__all__ = ["BenchModel"]


class BenchModel(mn.Model):
    """``input -> [gate] -> embed -> [gate] -> block -> head``.

    ``gate``: ``None`` (baseline) or ``mn.Gate`` keyword arguments. ``where``: ``"input"`` gates the raw features, so
    the selection can be compared with the task's relevant features; ``"embed"`` gates the projection.
    """

    def __init__(
        self, inputs: int, classes: int, dim: int = 32, gate: dict | None = None, where: str = "input",
        normalize: bool = False, residual: bool = False, activation: type[nn.Module] = nn.SiLU,
        device: str = "cpu", dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if where not in ("input", "embed"):
            raise ValueError(f"'where' must be 'input' or 'embed', got '{where}'")
        self.where, self.residual = where, residual
        size = inputs if where == "input" else dim
        self.gate = None if gate is None else mn.Gate(size, device=device, dtype=dtype, **gate)
        self.embed = mn.Polynomial(inputs, dim, 1, True, device, dtype)
        self.norm = mn.LayerNorm(dim, bias=False, device=device, dtype=dtype) if normalize else None
        self.hidden = mn.Polynomial(dim, dim, 1, True, device, dtype)
        self.activation = activation()
        self.head = mn.Polynomial(dim, classes, 1, True, device, dtype)

    def forward(self, x: Tensor, keys=None) -> tuple[Tensor, Tensor | None]:
        """Returns ``(logits, gains)``; ``gains`` is ``None`` without a gate."""
        gains = None
        if self.gate is not None and self.where == "input":
            x, gains = self.gate(x, keys=keys, return_mask=True)
        h = self.embed(x, keys=keys)
        if self.gate is not None and self.where == "embed":
            h, gains = self.gate(h, keys=keys, return_mask=True)
        if self.norm is not None:
            h = self.norm(h, keys=keys)
        out = self.activation(self.hidden(h, keys=keys))
        return self.head(h + out if self.residual else out, keys=keys), gains
