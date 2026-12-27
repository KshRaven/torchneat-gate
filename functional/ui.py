"""Live terminal view of a benchmark session."""
from __future__ import annotations

import time

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

__all__ = ["Dashboard"]

PANEL_ROWS = 16                 # lines taken by the run panel and the table frame
BLOCKS = "▁▂▃▄▅▆▇█"
PLAIN_EVERY = 5.0               # seconds between progress lines when the output is not a terminal


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"


def _spark(values: list[float], width: int = 48) -> str:
    if not values:
        return ""
    step = max(len(values) / width, 1.0)
    picked = [values[int(i * step)] for i in range(min(len(values), width))]
    low, high = min(picked), max(picked)
    return "".join(BLOCKS[int((v - low) / max(high - low, 1e-12) * (len(BLOCKS) - 1))] for v in picked)


class Dashboard:
    """Context manager. `begin` starts a run, `report` is its progress callback, `finish` records it."""

    def __init__(self, runs: int, generations: int, header: str, metrics: tuple[str, ...], plain: bool = False):
        self.console = Console()
        self.plain = plain or not self.console.is_terminal
        self.runs, self.generations = runs, generations
        self.header, self.metrics = header, metrics
        self.rows: list[tuple] = []
        self.history: list[float] = []
        self.label, self.stage, self.current = "", "starting", {}
        self.notes: dict[str, str] = {}
        self.generation = self.done = 0
        self.started = self.run_started = self._printed = time.perf_counter()
        self.spinner = Spinner("dots")
        self.live: Live | None = None

    def __enter__(self) -> Dashboard:
        self.console.print(self.header)
        if not self.plain:
            # the alternate screen redraws cleanly when the window is resized or short
            self.live = Live(get_renderable=self._render, console=self.console, screen=True, refresh_per_second=8)
            self.live.start()
        return self

    def __exit__(self, *exc) -> None:
        if self.live is not None:
            self.live.stop()
            if self.rows:
                self.console.print(self._table(self.rows))

    def begin(self, task: str, variant: str, options: str, seeds: list[int], notes: dict[str, str] | None = None) -> None:
        self.notes = notes or {}
        self.label = f"{task} / {variant}" + (f" [{options}]" if options else "") + f" / seeds {', '.join(map(str, seeds))}"
        self.stage, self.current, self.history, self.generation = "starting", {}, [], 0
        self.run_started = time.perf_counter()
        if self.plain:
            self.console.print(f"run {self.done + 1}/{self.runs}: {self.label}", markup=False, highlight=False)
            for name, note in self.notes.items():
                self.console.print(f"  {name}: {note}", markup=False, highlight=False)

    def report(self, stage: str, generation: int, values: dict) -> None:
        changed = stage != self.stage
        self.stage, self.generation, self.current = stage, generation, dict(values)
        if "loss" in values:
            self.history.append(values["loss"])
        now = time.perf_counter()
        if self.plain and (changed or now - self._printed >= PLAIN_EVERY or generation == self.generations):
            self._printed = now
            self.console.print(
                f"  {stage}: generation {generation}/{self.generations} {self._values(self.current)} "
                f"({_clock(now - self.run_started)})", markup=False, highlight=False,
            )

    def finish(self, task: str, variant: str, options: str, seeds: list[int], results: list[dict]) -> None:
        self.done += 1
        self.generation = 0
        for seed, result in zip(seeds, results):
            self.rows.append((task, variant, options, str(seed),
                              *(f"{result[k]:.3f}" if k in result else "-" for k in self.metrics)))
            if self.plain:
                line = f"[green]✓[/] {task:8} {variant:12} {options} seed={seed}  {self._values(result)}"
                self.console.print(line, highlight=False)

    def _values(self, values: dict) -> str:
        return "  ".join(f"{k}={values[k]:.3f}" for k in self.metrics if k in values)

    def _render(self) -> Group:
        now = time.perf_counter()
        total = self.runs * self.generations
        done = self.done * self.generations + self.generation
        elapsed = now - self.started
        left = _clock(elapsed / done * (total - done)) if done else "--"

        info = Table.grid(padding=(0, 1))
        info.add_column(style="bold cyan", no_wrap=True)
        info.add_column(no_wrap=True, overflow="ellipsis")
        self.spinner.update(text=Text(f"{self.stage}  ({_clock(now - self.run_started)})"))
        info.add_row("run", Text(f"{min(self.done + 1, self.runs)}/{self.runs}  {self.label}"))
        for name, note in self.notes.items():
            info.add_row(name, Text(note))
        info.add_row("status", self.spinner)
        info.add_row("generation", self._bar(self.generation, self.generations))
        info.add_row("overall", self._bar(done, total))
        info.add_row("time", f"elapsed {_clock(elapsed)}   remaining {left}")
        info.add_row("metrics", self._values(self.current) or "waiting for the first generation")
        info.add_row("loss", Text(_spark(self.history), style="yellow"))
        parts = [Text(self.header, overflow="ellipsis", no_wrap=True), Panel(info, title="gate bench", border_style="cyan")]

        shown = self.console.height - PANEL_ROWS
        if self.rows and shown > 0:
            parts.append(self._table(self.rows[-shown:]))
        return Group(*parts)

    def _table(self, rows: list[tuple]) -> Table:
        table = Table(title="finished", expand=False)
        for name in ("task", "variant", "options", "seed", *self.metrics):
            table.add_column(name, no_wrap=True, overflow="ellipsis")
        for row in rows:
            table.add_row(*(Text(cell) for cell in row))
        return table

    def _bar(self, done: int, total: int) -> Table:
        row = Table.grid(padding=(0, 1))
        width = max(10, min(40, self.console.width - 40))
        row.add_row(ProgressBar(total=max(total, 1), completed=done, width=width),
                    f"{done}/{total} ({100 * done / max(total, 1):.0f}%)")
        return row
