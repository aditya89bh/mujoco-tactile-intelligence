"""Phase 03 report figures. Two of them replay a short run; the rest read the results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from tactile_intelligence.analysis.partial_slip import winkler_slip_fraction
from tactile_intelligence.analysis.slip_labels import SlipState
from tactile_intelligence.config import load_config
from tactile_intelligence.environments.fingertip_rig import RigConfig
from tactile_intelligence.experiments.tactile_episodes import record_episode
from tactile_intelligence.studies.figures import (
    AQUA,
    BLUE,
    INK,
    MARKERS,
    MUTED,
    ORANGE,
    Rows,
    legend,
    read,
    save,
    style,
)
from tactile_intelligence.studies.rig_experiments import SETTLE_S, follow, matching_brush, path
from tactile_intelligence.tactile_media import STATE_COLOURS, STATES, contact_states

DASHED = (0, (4, 3))
LOAD = "tangential load / friction limit"


def brush(rows: Rows, output: Path) -> None:
    figure, (share, shift) = plt.subplots(1, 2, figsize=(8.2, 3.4))
    for axes, value, theory, title in (
        (share, "sliding_share", "theory_share", "Sliding share of the patch"),
        (shift, "shift_um", "theory_shift_um", "Object shift (µm)"),
    ):
        for elements, colour in (("8", BLUE), ("16", ORANGE), ("80", AQUA)):
            chosen = [r for r in rows if r["elements"] == elements]
            load = [float(r["load"]) for r in chosen]
            axes.plot(
                load, [float(r[value]) for r in chosen], color=colour, linewidth=1.6,
                label=f"{elements} x {elements} bristles",
            )  # fmt: skip
        axes.plot(
            load, [float(r[theory]) for r in chosen], color=INK, linewidth=1.2, linestyle=DASHED,
            label="closed form",
        )  # fmt: skip
        style(axes, title, LOAD, "")
    legend(share, loc="upper left")
    save(figure, output)


def taxels(sliding: Rows, output: Path) -> None:
    """Slip progression, a load cycle, and the grip force while sliding."""
    config, normal = RigConfig(), 10.0
    limit = config.friction * normal
    figure, (share, cycle, force) = plt.subplots(1, 3, figsize=(11, 3.5))

    ramp = follow(config, path([(0, 0), (1, 1.02 * limit)], normal), SETTLE_S + 1.0)
    load = ramp.column("shear_n") / limit
    after = ramp.column("time_s") >= SETTLE_S
    model = matching_brush(config)
    expected = []
    for shear in ramp.column("shear_n"):
        model.update(normal, np.array([shear, 0.0]))
        expected.append(model.slip_fraction)
    share.plot(load[after], ramp.column("sliding")[after], color=BLUE, linewidth=2, label="taxels")
    share.plot(
        load[after], np.array(expected)[after], color=ORANGE, linewidth=1.2, linestyle=DASHED,
        label="brush model, same grid",
    )  # fmt: skip
    share.plot(
        load[after], [winkler_slip_fraction(q) for q in load[after]], color=MUTED, linewidth=1,
        label="continuous theory",
    )  # fmt: skip
    style(share, "Share of taxels at the friction limit", LOAD, "")
    legend(share, loc="upper left")

    points = [(0.0, 0.0), (0.5, 0.8 * limit), (1.0, 0.0), (1.5, 0.8 * limit)]
    loop = follow(config, path(points, normal), SETTLE_S + 1.5)
    after = loop.column("time_s") >= SETTLE_S
    model = matching_brush(config)
    shifts = []
    for shear in loop.column("shear_n"):
        model.update(normal, np.array([shear, 0.0]))
        shifts.append(model.shift[0] * 1e6)
    load = loop.column("shear_n") / limit
    start = loop.column("shift_m")[after][0]
    cycle.plot(
        load[after], (loop.column("shift_m")[after] - start) * 1e6, color=BLUE, linewidth=2,
        label="taxels",
    )  # fmt: skip
    cycle.plot(
        load[after], np.array(shifts)[after], color=ORANGE, linewidth=1.2, linestyle=DASHED,
        label="brush model",
    )  # fmt: skip
    style(cycle, "Object shift, load to 80 % and back (µm)", LOAD, "")
    legend(cycle, loc="upper left")

    for pad, colour, marker in (("rigid", ORANGE, "o"), ("compliant", BLUE, "s")):
        chosen = [r for r in sliding if r["pad"] == pad and r["protocol"] == "on the tip"]
        force.scatter(
            [(float(r["speed_low_mm_s"]) * float(r["speed_high_mm_s"])) ** 0.5 for r in chosen],
            [100 * (float(r["normal_over_command_mean"]) - 1) for r in chosen],
            s=34, color=colour, marker=marker, edgecolors="white", linewidths=0.8,
            label="rigid pads" if pad == "rigid" else "taxels",
        )  # fmt: skip
    force.axhline(0, color=MUTED, linewidth=1)
    force.set_xscale("log")
    force.set_xticks([5, 10, 20, 50, 100], labels=["5", "10", "20", "50", "100"])
    force.minorticks_off()
    style(force, "Artificial grip-force change while sliding (%)", "sliding speed (mm/s)", "")
    legend(force, loc="upper left")
    save(figure, output)


def patches(output: Path) -> None:
    """The same instants as the sensor reports them and as the simulator knows them."""
    config = load_config(Path("configs/tactile/gross_slip.toml"))
    episode = record_episode(config)
    trace = episode.trace
    states = contact_states(trace)
    onset = episode.onset_s(SlipState.PARTIAL) or 0.0
    gross = episode.onset_s(SlipState.GROSS) or 0.0
    held = 1.35
    times = (onset, held, 0.35 * held + 0.65 * gross, gross - 0.03, gross + 0.01)
    figure, grid = plt.subplots(2, len(times), figsize=(11, 4.9))
    n, half = 8, 10.0
    axis = (np.arange(n) - (n - 1) / 2) * 2 * half / n
    y, z = np.meshgrid(axis, axis, indexing="ij")
    area = (2 * half * 1e-3 / n) ** 2
    normal, shear = trace["obs/tactile_normal_n"][:, 0], trace["obs/tactile_shear_n"][:, 0]
    top = float(normal.max()) / area * 1e-3
    extent = (-half, half, -half, half)
    limit = config.object.friction * normal.sum(axis=1)
    for column, time in enumerate(times):
        row = int(np.searchsorted(trace["time_s"], time))
        above, below = grid[0, column], grid[1, column]
        pressure = normal[row].reshape(n, n).T / area * 1e-3
        above.imshow(pressure, origin="lower", extent=extent, cmap="Blues", vmin=0, vmax=top)
        arrows = shear[row].reshape(n, n, 2)
        above.quiver(
            y, z, arrows[..., 0], arrows[..., 1], color=INK, scale=0.12, scale_units="xy",
            angles="xy", width=0.007,
        )  # fmt: skip
        below.imshow(
            states[row].reshape(n, n).T, origin="lower", extent=extent, vmin=0, vmax=3,
            cmap=ListedColormap(STATE_COLOURS),
        )  # fmt: skip
        used = np.linalg.norm(shear[row].sum(axis=0)) / limit[row]
        style(above, f"t = {time:.2f} s, load {used:.2f}", "", "")
        name = ("no contact", "stick", "partial slip", "gross slip")[
            int(trace["label/object_state"][row])
        ]
        style(below, f"label: {name}", "", "")
        for axes in (above, below):
            axes.grid(visible=False)
            axes.set_xticks([])
            axes.set_yticks([])
    grid[0, 0].set_ylabel("OBSERVATION\npressure and shear", fontsize=9, color=INK)
    grid[1, 0].set_ylabel("SIMULATION TRUTH\ncontact states", fontsize=9, color=INK)
    figure.legend(
        handles=[
            Patch(facecolor=c, edgecolor=MUTED, linewidth=0.5, label=s)
            for c, s in zip(STATE_COLOURS, STATES, strict=True)
        ],
        loc="lower center", ncols=4, frameon=False, fontsize=8,
    )  # fmt: skip
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(figure)


def calibration(points: Rows, centres: Rows, output: Path) -> None:
    figure, (normal, shear, centre) = plt.subplots(1, 3, figsize=(11, 3.5))
    for sensor, colour, marker in (("ideal", BLUE, "o"), ("assumed errors", ORANGE, "s")):
        chosen = [r for r in points if r["sensor"] == sensor]
        for axes, name in ((normal, "normal"), (shear, "shear")):
            applied = np.array([float(r[f"applied_{name}_n"]) for r in chosen])
            found = np.array([float(r[f"read_{name}_n"]) for r in chosen])
            axes.scatter(
                applied, found - applied, s=26, color=colour, marker=marker, edgecolors="white",
                linewidths=0.6, label=sensor,
            )  # fmt: skip
        spots = [r for r in centres if r["sensor"] == sensor]
        centre.scatter(
            [float(r["expected_y_mm"]) for r in spots],
            [float(r["read_y_mm"]) - float(r["expected_y_mm"]) for r in spots],
            s=26, color=colour, marker=marker, edgecolors="white", linewidths=0.6,
        )  # fmt: skip
    for axes in (normal, shear, centre):
        axes.axhline(0, color=MUTED, linewidth=1, zorder=0)
    style(normal, "Total normal force: read - applied (N)", "applied normal force (N)", "")
    style(shear, "Total shear force: read - applied (N)", "applied shear force (N)", "")
    style(centre, "Centre of pressure of a ball: error (mm)", "expected position (mm)", "")
    legend(normal, loc="lower left")
    save(figure, output)


def sensitivity(rows: Rows, output: Path) -> None:
    figure, (stiffness, load, share) = plt.subplots(1, 3, figsize=(11, 3.5))
    default = next(r for r in rows if r["factor"] == "default")
    column, theory = "shift_at_0.8_mm", "theory_shift_at_0.8_mm"
    for axes, factor, level, title, label in (
        (
            stiffness, "skin stiffness, inertia matched (x)", 1.0,
            "Shift at 80 % load (mm)", "skin stiffness / default",
        ),
        (load, "normal force (N)", 10.0, "Shift at 80 % load (mm)", "normal force (N)"),
    ):  # fmt: skip
        chosen = [r for r in rows if r["factor"] == factor] + [{**default, "level": str(level)}]
        chosen.sort(key=lambda r: float(r["level"]))
        axes.plot(
            [float(r["level"]) for r in chosen], [float(r[column]) for r in chosen], "o-",
            color=BLUE, linewidth=1.6, label="taxels",
        )  # fmt: skip
        known = [r for r in chosen if r[theory]]
        axes.plot(
            [float(r["level"]) for r in known], [float(r[theory]) for r in known], color=INK,
            linewidth=1.2, linestyle=DASHED, label="closed form",
        )  # fmt: skip
        axes.set_xscale("log")
        axes.set_xticks(
            [float(r["level"]) for r in chosen], labels=[f"{float(r['level']):g}" for r in chosen]
        )
        axes.minorticks_off()
        axes.set_ylim(0, None)
        style(axes, title, label, "")
    legend(stiffness, loc="upper right")
    kept = [r for r in rows if r["share_error_brush"]]
    names = list(dict.fromkeys(r["factor"] for r in kept))[::-1]
    for height, name in enumerate(names):
        chosen = [r for r in kept if r["factor"] == name]
        share.scatter(
            [float(r["share_error_brush"]) for r in chosen], [height] * len(chosen), s=28,
            color=BLUE, edgecolors="white", linewidths=0.6,
        )  # fmt: skip
    share.set_yticks(range(len(names)), labels=names, fontsize=7)
    share.axvline(0.05, color=MUTED, linewidth=1, linestyle=DASHED)
    style(share, "Error of the sliding share", "mean difference to the brush model", "")
    save(figure, output)


def resolution(rows: Rows, output: Path) -> None:
    figure, panels = plt.subplots(1, 4, figsize=(11, 3.0))
    for axes, column, title in zip(
        panels,
        ("share_error_theory", "centre_error_mm", "loaded_taxels", "rig_step_us"),
        (
            "Sliding share: error to theory",
            "Centre of pressure: error (mm)",
            "Taxels in contact at 10 N",
            "Time per physics step (µs)",
        ),
        strict=True,
    ):
        values = [float(r[column]) for r in rows]
        bars = axes.bar([f"{r['taxels']} x {r['taxels']}" for r in rows], values, 0.55, color=BLUE)
        axes.bar_label(
            bars,
            [f"{v:.0f}" if v > 100 else f"{v:.2g}" for v in values],
            fontsize=8,
            color=INK,
            padding=2,
        )
        axes.set_ylim(0, 1.18 * max(values))
        style(axes, title, "", "")
    save(figure, output)


def observability(rows: Rows, output: Path) -> None:
    """How well each measure separates partial from gross slip, loads above 80 %."""
    figure, panels = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
    measures = {
        "evenness_ideal": "evenness of taxel shear, ideal",
        "evenness_assumed_errors": "the same, assumed sensor errors",
        "evenness_brush": "the same, brush model",
        "ratio_ideal": "total shear / normal, ideal",
    }
    for axes, probe, title in zip(
        panels, ("flat", "sphere"), ("Flat object", "25 mm ball"), strict=True
    ):
        for low, colour, marker, label in (
            ("0.0", AQUA, MARKERS[2], "all partial slip"),
            ("0.8", BLUE, MARKERS[0], "partial slip above 80 % load"),
        ):
            found = {
                r["measure"]: float(r["separation"])
                for r in rows
                if r["object"] == probe and r["partial_slip_above_load"] == low
            }
            axes.scatter(
                [found[m] for m in measures], range(len(measures))[::-1], s=42, color=colour,
                marker=marker, edgecolors="white", linewidths=0.8, label=label, zorder=3,
            )  # fmt: skip
        axes.axvline(0.5, color=MUTED, linewidth=1, linestyle=DASHED)
        axes.set_xlim(0.45, 1.02)
        style(axes, title, "separation (0.5 = none, 1 = complete)", "")
    panels[0].set_yticks(range(len(measures))[::-1], labels=list(measures.values()))
    figure.legend(
        *panels[0].get_legend_handles_labels(), loc="outside lower center", ncols=2,
        frameon=False, fontsize=8,
    )  # fmt: skip
    figure.subplots_adjust(bottom=0.27, left=0.24, right=0.98)
    figure.savefig(output, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(figure)


def run(results: Path, output: Path) -> None:
    brush(read(results / "brush_curves.csv"), output / "brush_validation.png")
    taxels(read(results / "gate_sliding.csv"), output / "taxel_validation.png")
    patches(output / "slip_progression.png")
    calibration(
        read(results / "calibration_points.csv"),
        read(results / "calibration_centre.csv"),
        output / "calibration.png",
    )
    sensitivity(read(results / "tactile_sweep.csv"), output / "tactile_sensitivity.png")
    resolution(read(results / "resolution.csv"), output / "taxel_resolution.png")
    observability(read(results / "slip_observability.csv"), output / "slip_observability.png")
