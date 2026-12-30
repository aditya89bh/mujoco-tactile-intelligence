"""Command-line entry point: ``tactile-bench``."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
from collections.abc import Sequence
from pathlib import Path

from tactile_intelligence.config import load_config
from tactile_intelligence.experiments.episode import run_episode
from tactile_intelligence.experiments.provenance import save_run

STUDIES = {
    "physics": ("phase_01", "physics"),
    "tuning": ("phase_01", "tuning"),
    "baseline": ("phase_01", "baseline"),
    "arm-physics": ("phase_02", "arm_physics"),
    "arm-benchmark": ("phase_02", "arm_benchmark"),
    "incipient-slip": ("phase_02", "incipient_slip"),
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tactile-bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run one episode headless and record it")
    run.add_argument("config", type=Path)
    run.add_argument("--output", type=Path, default=Path("runs"))

    view = commands.add_parser("view", help="play one episode (on macOS run with mjpython)")
    view.add_argument("config", type=Path)
    view.add_argument("--speed", type=float, default=1.0, help="1 is real time")

    render = commands.add_parser("render", help="save a still image of an episode")
    render.add_argument("config", type=Path)
    render.add_argument("--time", type=float, default=1.8, help="simulated time in seconds")
    render.add_argument("--output", type=Path, default=Path("bench.png"))

    study = commands.add_parser("study", help="run a study and overwrite its results")
    study.add_argument("name", choices=tuple(STUDIES))
    study.add_argument("--output", type=Path, default=None)
    study.add_argument("--workers", type=int, default=None)

    figures = commands.add_parser("figures", help="draw the report figures (needs matplotlib)")
    figures.add_argument("--results", type=Path, default=Path("results/phase_01"))
    figures.add_argument("--output", type=Path, default=Path("docs/figures"))
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(arguments)
    if options.command == "run":
        result = run_episode(load_config(options.config))
        print(json.dumps(dataclasses.asdict(result.metrics), indent=2))
        print(f"recorded in {save_run(result, options.output)}")
    elif options.command == "view":
        from tactile_intelligence.visualisation import view_episode

        shown = view_episode(load_config(options.config), options.speed)
        print("stopped early" if shown is None else f"outcome: {shown.metrics.outcome}")
    elif options.command == "render":
        from tactile_intelligence.visualisation import render_episode

        render_episode(load_config(options.config), options.output, options.time)
    elif options.command == "study":
        phase, module = STUDIES[options.name]
        study = importlib.import_module(f"tactile_intelligence.studies.{module}")
        study.run(options.output or Path("results") / phase, options.workers)
    else:
        from tactile_intelligence.studies import figures

        figures.run(options.results, options.output)
    return 0
