"""Named model set-ups. Every entry holds ``BenchModel`` keyword arguments."""
from __future__ import annotations

__all__ = ["PRESET", "VARIANTS"]

PRESET = dict(
    margin=6.0, weight_scale=2.0, dynamic_range=2.0, noise=0.5, bound=4.0, init_open=0.9, init_std=0.25,
    normalize=True, noise_learn=True,
)


def _gated(**options) -> dict:
    return dict(gate={**PRESET, **options})


VARIANTS: dict[str, dict] = {
    "baseline":     dict(gate=None),
    "library":      dict(gate=dict()),
    "static":       _gated(static=True),
    "dynamic":      _gated(static=False),
    "linear":       _gated(dynamic_mode="linear"),
    "lowrank":      _gated(dynamic_mode="linear", rank=4),
    "ste":          _gated(mode="ste"),
    "soft":         _gated(mode="soft"),
    "levels4":      _gated(levels=4),
    "rescale":      _gated(rescale=True),
    "quiet":        _gated(noise=0.0, noise_learn=False),
    "no_norm":      {**_gated(), "normalize": False},
    "no_residual":  {**_gated(), "residual": False},
    "embed":        {**_gated(), "where": "embed"},
}
