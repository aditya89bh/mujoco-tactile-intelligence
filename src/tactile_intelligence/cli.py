"""Command-line entry point: ``tactile-bench``."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
from collections.abc import Sequence
from pathlib import Path

from tactile_intelligence.config import TactileConfig, load_config, load_manipulation
from tactile_intelligence.detection.detectors import DetectorDesign
from tactile_intelligence.experiments.episode import run_episode
from tactile_intelligence.experiments.manipulation import run_manipulation
from tactile_intelligence.experiments.provenance import save_run

DESIGNS = (
    Path("results/phase_04/detector_designs.json"),
    Path("results/phase_04b/turn_detector_designs.json"),
)
STUDIES = {
    "physics": ("phase_01", "physics"),
    "tuning": ("phase_01", "tuning"),
    "baseline": ("phase_01", "baseline"),
    "arm-physics": ("phase_02", "arm_physics"),
    "arm-benchmark": ("phase_02", "arm_benchmark"),
    "incipient-slip": ("phase_02", "incipient_slip"),
    "brush-validation": ("phase_03", "brush_validation"),
    "tactile-gates": ("phase_03", "tactile_gates"),
    "tactile-calibration": ("phase_03", "tactile_calibration"),
    "tactile-sweeps": ("phase_03", "tactile_sweeps"),
    "arm-tactile": ("phase_03", "arm_tactile"),
    "labelled-episodes": ("phase_03", "labelled_episodes"),
    "slip-observability": ("phase_03", "slip_observability"),
    "slip-recording": ("phase_04", "slip_recording"),
    "slip-diagnosis": ("phase_04", "slip_diagnosis"),
    "slip-truth": ("phase_04", "slip_truth"),
    "signal-processing": ("phase_04", "signal_processing"),
    "slip-detection": ("phase_04", "slip_detection"),
    "grip-response": ("phase_04", "grip_response"),
    "false-alarms": ("phase_04", "false_alarms"),
    "off-centre": ("phase_04b", "offcentre"),
    "fingertip-designs": ("phase_04b", "rotation_gates"),
    "turn-signals": ("phase_04b", "turn_signals"),
    "turn-recording": ("phase_04b", "turn_recording"),
    "turn-detection": ("phase_04b", "turn_detection"),
    "adaptive-stability": ("phase_05", "adaptive_validation"),
    "adaptive-pilot": ("phase_05", "adaptive_pilot"),
    "adaptive-tuning": ("phase_05", "adaptive_tuning"),
    "adaptive-comparison": ("phase_05", "adaptive_comparison"),
    "adaptive-tables": ("phase_05", "adaptive_tables"),
    "adaptive-sensors": ("phase_05", "adaptive_sensors"),
    "adaptive-limits": ("phase_05", "adaptive_limits"),
    "adaptive-latency": ("phase_05", "adaptive_latency"),
    "adaptive-robustness": ("phase_05", "adaptive_robustness"),
    "adaptive-examples": ("phase_05", "adaptive_examples"),
    "motion-stability": ("phase_05b", "motion_validation"),
    "motion-pilot": ("phase_05b", "motion_pilot"),
    "motion-tuning": ("phase_05b", "motion_tuning"),
    "motion-comparison": ("phase_05b", "motion_comparison"),
    "motion-latency": ("phase_05b", "motion_latency"),
    "motion-sensitivity": ("phase_05b", "motion_sensitivity"),
    "motion-examples": ("phase_05b", "motion_examples"),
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

    lab = commands.add_parser("lab", help="run one task in the Panda laboratory")
    lab.add_argument("config", type=Path)
    lab.add_argument("--video", type=Path, help="save an annotated mp4 (needs ffmpeg)")
    lab.add_argument(
        "--turning", action="store_true", help="plot the angle in the hand, not the displacement"
    )
    lab.add_argument("--still", type=Path, help="save a png")
    lab.add_argument("--camera", default=None, help="named camera, such as overview or top")
    lab.add_argument("--time", type=float, default=0.0, help="simulated time of the still")
    lab.add_argument("--forces", action="store_true", help="draw contact forces in the still")
    lab.add_argument("--view", action="store_true", help="play it in the interactive viewer")

    tactile = commands.add_parser("tactile", help="run a bench episode with tactile fingertips")
    tactile.add_argument("config", type=Path)
    tactile.add_argument("--video", type=Path, help="save an mp4 with maps and labels")
    tactile.add_argument(
        "--moderate-errors", action="store_true", help="give the taxels the assumed sensor errors"
    )
    tactile.add_argument(
        "--detector", help='show a slip detector in the video, such as "D3 distribution"'
    )
    tactile.add_argument(
        "--turning", action="store_true", help="show the object's angle, not its displacement"
    )
    tactile.add_argument("--view", action="store_true", help="show the pressure maps live")
    tactile.add_argument("--record", type=Path, help="save the labelled episode as npz")

    study = commands.add_parser("study", help="run a study and overwrite its results")
    study.add_argument("name", choices=tuple(STUDIES))
    study.add_argument("--output", type=Path, default=None)
    study.add_argument("--workers", type=int, default=None)

    figures = commands.add_parser("figures", help="draw the report figures (needs matplotlib)")
    figures.add_argument("--results", type=Path, default=Path("results"))
    figures.add_argument("--output", type=Path, default=Path("docs/figures"))
    return parser


def _laboratory(options: argparse.Namespace) -> None:
    from tactile_intelligence import laboratory_media, visualisation

    config = load_manipulation(options.config)
    if options.still:
        laboratory_media.render_still(
            config,
            options.still,
            options.camera or "overview",
            options.time,
            forces=options.forces,
        )
        return
    if options.video:
        result = laboratory_media.render_video(
            config, options.video, options.camera or "task", turning=options.turning
        )
    elif options.view:
        shown = visualisation.view_task(config)
        if shown is None:
            print("stopped early")
            return
        result = shown
    else:
        result = run_manipulation(config)
    print(f"status: {result.status} {result.detail}".rstrip())
    if result.metrics is not None:
        print(json.dumps(dataclasses.asdict(result.metrics), indent=2))


def _tactile(options: argparse.Namespace) -> None:
    from tactile_intelligence.experiments.tactile_episodes import record_episode

    config = load_config(options.config)
    if options.moderate_errors:
        from tactile_intelligence.studies.tactile_calibration import IMPERFECT

        tactile = dataclasses.replace(config.tactile or TactileConfig(), errors=IMPERFECT)
        config = dataclasses.replace(config, tactile=tactile)
    if options.video:
        from tactile_intelligence.tactile_media import render_video

        detector = None
        if options.detector:
            from tactile_intelligence.studies.slip_detection import load_designs

            designs: dict[str, DetectorDesign] = {}
            for path in filter(Path.exists, DESIGNS):
                designs |= load_designs(path, "moderate", "risk")
            detector = (options.detector, designs[options.detector])
        episode = render_video(config, options.video, detector=detector, turning=options.turning)
    elif options.view:
        from tactile_intelligence.tactile_media import watch

        episode = watch(config)
    else:
        episode = record_episode(config)
    if options.record:
        options.record.parent.mkdir(parents=True, exist_ok=True)
        episode.trace.save(options.record)
    print(json.dumps(dataclasses.asdict(episode.result.metrics), indent=2))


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
    elif options.command == "lab":
        _laboratory(options)
    elif options.command == "tactile":
        _tactile(options)
    elif options.command == "study":
        phase, module = STUDIES[options.name]
        study = importlib.import_module(f"tactile_intelligence.studies.{module}")
        study.run(options.output or Path("results") / phase, options.workers)
    else:
        from tactile_intelligence.studies import (
            adaptive_figures,
            figures,
            laboratory_figures,
            motion_figures,
            slip_figures,
            tactile_figures,
            turn_figures,
        )

        figures.run(options.results / "phase_01", options.output)
        laboratory_figures.run(options.results / "phase_02", options.output)
        tactile_figures.run(options.results / "phase_03", options.output)
        slip_figures.run(options.results / "phase_04", options.output)
        turn_figures.run(options.results / "phase_04b", options.output)
        adaptive_figures.run(options.results / "phase_05", options.output)
        motion_figures.run(options.results / "phase_05b", options.output)
    return 0
