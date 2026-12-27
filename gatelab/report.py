"""Console output: environment, configuration, model and progress."""
from __future__ import annotations

import shutil
import time

import torch
import torchneat
from torchneat.nn.layers.gate import GATE_OPTIONS

__all__ = ["say", "duration", "gpu_report", "show_data", "show_setup", "show_model", "Progress", "Plan"]


def say(text: str = "") -> None:
    print(text, flush=True)


def duration(seconds: float) -> str:
    minutes, seconds = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def _pairs(title: str, values: dict, width: int = 110) -> None:
    say(f"  {title}")
    line = "   "
    for name, value in values.items():
        item = f" {name}={value}"
        if len(line) + len(item) > width:
            say(line)
            line = "   "
        line += item
    say(line)


def gpu_report() -> bool:
    """Print every layer of the GPU stack and return whether torchneat can use it."""
    say(f"torchneat {torchneat.__version__} | torch {torch.__version__}")
    if shutil.which("nvidia-smi") is None:
        say("GPU: nvidia-smi not found, this runtime has no NVIDIA GPU")
        return False
    from torchneat._cuda import driver_cuda_version
    version = driver_cuda_version()
    say(f"GPU: driver supports CUDA {'.'.join(map(str, version)) if version else 'unknown'}")
    say(f"  torch.cuda available: {torch.cuda.is_available()}")
    try:
        import cupy
        say(f"  cupy {cupy.__version__}: {cupy.cuda.runtime.getDeviceCount()} device(s)")
    except Exception as error:
        say(f"  cupy failed: {type(error).__name__}: {error}")
    try:
        from numba import cuda
        available = cuda.is_available()
        say(f"  numba.cuda from {cuda.__file__}: available={available}")
        if not available:
            say(f"    {cuda.cuda_error()}")
    except Exception as error:
        say(f"  numba.cuda failed: {type(error).__name__}: {error}")
    usable = torchneat.cuda_is_available()
    say(f"  torchneat.cuda_is_available(): {usable}")
    return usable


def show_data(task, rows: int = 8) -> None:
    say(f"  data: {task.name} | {len(task.train.x)} train / {len(task.test.x)} test records | "
        f"inputs {', '.join(task.features)} | {task.base} levels")
    for x, y in zip(task.train.x[:rows].tolist(), task.train.y[:rows].tolist()):
        say("    " + " ".join(f"{v:+.1f}" for v in x) + f"  ->  {y:+.1f}")
    if len(task.train.x) > rows:
        say(f"    ... {len(task.train.x) - rows} more")


def show_model(model) -> None:
    say(str(model))
    total = 0
    say("  evolved parameters per genome:")
    for name, parameter in model.named_parameters():
        shape = tuple(parameter.data.shape[1:])
        count = parameter.data[0].numel()
        total += count
        say(f"    {name:24} {str(shape):14} {count}")
    say(f"    {'total':39} {total}")


def show_setup(task, gate: dict | None, settings, neat: dict) -> None:
    show_data(task)
    _pairs("training", vars(settings))
    if gate is None:
        say("  gate: none")
    else:
        defaults = dict(static=False, mode="hard", levels=2, **GATE_OPTIONS)
        _pairs("gate (* differs from the library default)",
               {f"{'*' if name in gate and gate[name] != value else ''}{name}": gate.get(name, value)
                for name, value in defaults.items()})
    for section, values in neat.items():
        _pairs(f"NEAT {section}", values)


class Progress:
    """Position and time estimate over a known number of training runs."""

    def __init__(self, total: int):
        self.total, self.done, self.start = total, 0, time.perf_counter()

    @property
    def position(self) -> str:
        return f"run {self.done + 1}/{self.total}"

    def finish(self) -> str:
        self.done += 1
        elapsed = time.perf_counter() - self.start
        left = elapsed / self.done * (self.total - self.done)
        return f"{self.done}/{self.total} runs done, {duration(elapsed)} elapsed, about {duration(left)} left"


class Plan:
    """Numbered steps of a notebook."""

    def __init__(self, *titles: str):
        self.titles = titles
        say("plan:")
        for number, title in enumerate(titles, 1):
            say(f"  {number:2}. {title}")

    def step(self, number: int) -> None:
        say(f"\n=== step {number}/{len(self.titles)}: {self.titles[number - 1]} ===")
