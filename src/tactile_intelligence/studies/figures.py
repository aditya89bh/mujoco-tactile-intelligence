"""Report figures, drawn from the committed study results."""

from __future__ import annotations

import csv
import dataclasses
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from tactile_intelligence.config import ControllerConfig, ControllerKind, ExperimentConfig
from tactile_intelligence.experiments.episode import run_episode

# Colour-blind-checked categorical order; markers repeat the identity.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MARKERS = ("o", "s", "^")

Rows = list[dict[str, str]]


def read(path: Path) -> Rows:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def style(axes: Axes, title: str, x: str, y: str) -> None:
    axes.set_title(title, loc="left", fontsize=10, color=INK)
    axes.set_xlabel(x, color=MUTED, fontsize=9)
    axes.set_ylabel(y, color=MUTED, fontsize=9)
    axes.grid(color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)


def legend(axes: Axes, **options: Any) -> None:
    axes.legend(frameon=False, fontsize=8, labelcolor=INK, **options)


def save(figure: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if figure.get_layout_engine() is None:
        figure.tight_layout()
    # A fixed Software tag keeps the file independent of the matplotlib version string.
    figure.savefig(path, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(figure)


def friction_limit(rows: Rows, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(6.4, 3.6))
    grid = [r for r in rows if r["label"] == "grid"]
    # A small sideways offset keeps equal results from hiding each other.
    for shape, colour, marker, offset in zip(
        ("cuboid", "cylinder", "sphere"),
        (BLUE, ORANGE, AQUA),
        MARKERS,
        (0.94, 1.0, 1.06),
        strict=True,
    ):
        chosen = [r for r in grid if r["shape"] == shape]
        axes.scatter(
            [offset * float(r["analytical_lift_n"]) for r in chosen],
            [float(r["measured_over_lift_limit"]) for r in chosen],
            s=36, color=colour, marker=marker, edgecolors="white", linewidths=0.8, label=shape,
        )  # fmt: skip
    axes.axhline(1, color=MUTED, linewidth=1)
    axes.set_xscale("log")
    axes.set_xticks([1, 2, 5, 10, 15], labels=["1", "2", "5", "10", "15"])
    axes.minorticks_off()
    axes.set_ylim(0.9, 1.05)
    style(
        axes,
        "Measured minimum grip force follows the Coulomb model",
        "analytical requirement at peak lift acceleration (N per finger)",
        "measured / analytical",
    )
    legend(axes, loc="lower right")
    save(figure, path)


def sliding_ripple(rows: Rows, path: Path) -> None:
    figure, panels = plt.subplots(1, 3, figsize=(9.6, 3.4), sharey=True)
    pads = ("stiff", "constant soft", "progressive")
    for axes, shape in zip(panels, ("cuboid", "cylinder", "sphere"), strict=True):
        for pad, colour, marker in zip(pads, (ORANGE, AQUA, BLUE), MARKERS, strict=True):
            chosen = [
                r for r in rows if (r["pad"], r["shape"], r["mass_kg"]) == (pad, shape, "0.1")
            ]
            speed = [(float(r["speed_low_mm_s"]) * float(r["speed_high_mm_s"])) ** 0.5
                     for r in chosen]  # fmt: skip
            ripple = [100 * float(r["normal_over_command_std"]) for r in chosen]
            axes.plot(speed, ripple, color=colour, linewidth=2, marker=marker, label=pad)
        axes.set_xscale("log")
        axes.set_xticks([5, 10, 20, 50, 100], labels=["5", "10", "20", "50", "100"])
        axes.minorticks_off()
        style(axes, shape, "sliding speed (mm/s)", "normal-force ripple (% of command)")
        axes.label_outer()
    legend(panels[0], loc="upper left")
    save(figure, path)


def baseline(rows: Rows, path: Path) -> None:
    figure, (success, error) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    chosen = [r for r in rows if r["drive"] == "uncalibrated"]
    target = [float(r["target_n"]) for r in chosen]
    pairs = int(chosen[0]["pairs"])
    series = (("c0", "C0 fixed effort", ORANGE, -0.3), ("c1", "C1 force loop", BLUE, 0.3))
    for (name, label, colour, shift), marker in zip(series, MARKERS[:2], strict=True):
        x = [t + shift for t in target]
        held = [100 * int(r[f"{name}_held"]) / pairs for r in chosen]
        low = [h - 100 * float(r[f"{name}_low"]) for h, r in zip(held, chosen, strict=True)]
        high = [100 * float(r[f"{name}_high"]) - h for h, r in zip(held, chosen, strict=True)]
        # At 100 % the interval's upper end can round to just below the estimate.
        bars = [[max(0.0, v) for v in low], [max(0.0, v) for v in high]]
        success.errorbar(
            x, held, yerr=bars, color=colour, marker=marker, linestyle="none", label=label
        )
        error.plot(
            target,
            [float(r[f"{name}_hold_force_error_n"]) for r in chosen],
            color=colour, linewidth=2, marker=marker, label=label,
        )  # fmt: skip
    success.set_ylim(0, 105)
    for axes in (success, error):
        axes.set_xticks(target)
    style(
        success,
        f"Objects held (n = {pairs} pairs, 95 % CI)",
        "target force (N per finger)",
        "held (%)",
    )
    style(error, "Hold-force error (RMS)", "target force (N per finger)", "error (N)")
    legend(success, loc="lower right")
    legend(error, loc="upper left")
    save(figure, path)


def grasp_response(path: Path) -> None:
    """One illustrative episode per controller with a drive that is 15 % too strong."""
    figure, axes = plt.subplots(figsize=(7.2, 3.6))
    kinds: tuple[tuple[ControllerKind, str, str], ...] = (
        ("c0_fixed", "C0 fixed effort", ORANGE),
        ("c1_force", "C1 force loop", BLUE),
    )
    base = ExperimentConfig()
    gripper = dataclasses.replace(base.gripper, effort_gain=1.15)
    for kind, label, colour in kinds:
        controller = ControllerConfig(kind=kind, target_force_n=10.0)
        trace = run_episode(
            dataclasses.replace(base, gripper=gripper, controller=controller)
        ).trace
        force = trace["truth/pad_normal_n"].mean(axis=1)
        axes.plot(trace["time_s"], force, color=colour, linewidth=2, label=label)
    axes.axhline(10, color=MUTED, linewidth=1)
    axes.text(2.78, 10.15, "target", color=MUTED, fontsize=8, ha="right")
    sequence, start = base.sequence, 0.0
    durations = (
        sequence.settle_s, sequence.grasp_s, sequence.lift_s, sequence.hold_s, sequence.release_s,
    )  # fmt: skip
    axes.set_ylim(0, 14.5)
    for name, duration in zip(("", "grasp", "lift", "hold", "release"), durations, strict=True):
        axes.axvline(start, color=AXIS, linewidth=0.8)
        axes.text(start + 0.02, 13.9, name, color=MUTED, fontsize=8, va="top")
        start += duration
    style(axes, "Grip force with a drive gain of 1.15", "time (s)", "normal force per finger (N)")
    legend(axes, loc="lower center")
    save(figure, path)


def run(results: Path, output: Path) -> None:
    friction_limit(read(results / "friction_limit.csv"), output / "friction_limit.png")
    sliding_ripple(read(results / "sliding_ripple.csv"), output / "sliding_ripple.png")
    baseline(read(results / "baseline_comparison.csv"), output / "baseline.png")
    grasp_response(output / "grasp_response.png")
