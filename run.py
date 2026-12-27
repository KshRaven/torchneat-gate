"""Command line entry point.

    python run.py xor --gate static=False noise=0.25 --set genomes=100 --seeds 0 1 2
    python run.py xor --inputs 3 --base 3 --set levels=3
    python run.py mux --gate dynamic_mode=linear --set model=route
    python run.py xor --distractors 4 --sweep mode levels noise
"""
from __future__ import annotations

import argparse
import ast

from gatelab.evolve import Settings
from gatelab.sweep import OPTIONS, best_values, compare, sweep
from gatelab.tasks import multiplexer, xor


def parse(pairs: list[str]) -> dict:
    values = {}
    for pair in pairs:
        name, _, text = pair.partition("=")
        try:
            values[name] = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            values[name] = text
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["xor", "mux"])
    parser.add_argument("--inputs", type=int, help="xor inputs (default 2) or mux address bits (default 1)")
    parser.add_argument("--base", type=int, default=2)
    parser.add_argument("--distractors", type=int, default=0)
    parser.add_argument("--gate", nargs="*", default=[], help="gate option=value")
    parser.add_argument("--set", nargs="*", default=[], help="training setting=value")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--sweep", nargs="*", help=f"options to sweep (no names: all): {', '.join(OPTIONS)}")
    parser.add_argument("--output", help="CSV file for the results")
    args = parser.parse_args()

    if args.task == "xor":
        task = xor(args.inputs or 2, args.base, args.distractors)
    else:
        task = multiplexer(args.inputs or 1, args.base)
    settings = Settings(**{"stop_when_solved": True, **parse(args.set)})
    gate = parse(args.gate)

    def report(row: dict) -> None:
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

    if args.sweep is None:
        frame = compare([task], {"none": None, "gate": gate}, settings, args.seeds, report)
    else:
        frame = sweep([task], args.sweep or None, gate, settings, args.seeds, report)
        print("\n" + best_values(frame).to_string(index=False))
    if args.output:
        frame.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
