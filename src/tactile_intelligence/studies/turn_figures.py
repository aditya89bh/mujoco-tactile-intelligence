"""Phase 04B report figures, drawn from the results alone."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from tactile_intelligence.studies.figures import (
    AQUA,
    BLUE,
    GRID,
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
from tactile_intelligence.studies.slip_figures import DASHED, _numbers, _pick

LIMIT_MRAD = 50.0
SHOWN = (
    ("04A D5 all", "04A D5, unchanged"),
    ("04A D3 distribution", "04A D3, unchanged"),
    ("D5 redesigned", "D5, trained with turning"),
    ("R1 mobilised friction", "R1 mobilised friction"),
    ("R2 rotational", "R2 all rotational features"),
    ("forces only", "control: forces only"),
    ("forces and moment", "control: forces and moment"),
    ("control: normal force", "control: normal force"),
)


def causes(split: Rows, factors: Rows, output: Path) -> None:
    """What the old prediction left out, and how fast more grip helps."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.4, 3.9))
    levers = [r for r in split if r["mass_kg"] == "0.3" and r["friction"] == "0.5"]
    levers = [r for r in levers if r["lift_s"] == "0.6"]
    x = _numbers(levers, "lever_mm")
    for name, colour, marker, text in (
        ("static_n", MUTED, "s", "old prediction: patch gives way"),
        ("slow_n", AQUA, MARKERS[2], "+ elastic turning, slow load"),
        ("reference_n", BLUE, MARKERS[0], "+ dynamics of lift-off"),
        ("bench_n", ORANGE, MARKERS[1], "simulated (MuJoCo)"),
    ):
        hollow = name == "bench_n"
        left.plot(
            x, _numbers(levers, name), color=colour, marker=marker, markersize=9 if hollow else 6,
            linewidth=0 if hollow else 2, label=text, markerfacecolor="none" if hollow else colour,
            markeredgewidth=1.8 if hollow else 0.5,
        )  # fmt: skip
    style(
        left,
        "Grip force that keeps the object in place (N)",
        "centre of mass beside the pads (mm)",
        "",
    )
    left.set_ylim(0)
    legend(left, loc="upper left")
    ratio = [r for r in factors if r["factor"] in ("nominal", "grip over static prediction")]
    ratio.sort(key=lambda r: float(r["grip_over_static"]))
    x = _numbers(ratio, "grip_over_static")
    for name, colour, marker, text in (
        ("slow_turn_mrad", AQUA, MARKERS[2], "slow load"),
        ("reference_turn_mrad", BLUE, MARKERS[0], "with dynamics"),
        ("largest_turn_mrad", ORANGE, MARKERS[1], "simulated"),
    ):
        hollow = name == "largest_turn_mrad"
        right.plot(
            x, _numbers(ratio, name), color=colour, marker=marker, markersize=9 if hollow else 6,
            linewidth=0 if hollow else 2, label=text, markerfacecolor="none" if hollow else colour,
            markeredgewidth=1.8 if hollow else 0.5,
        )  # fmt: skip
    right.axhline(LIMIT_MRAD, color=MUTED, linewidth=1, linestyle=DASHED)
    right.text(2.0, LIMIT_MRAD * 1.08, "allowed: 0.05 rad", fontsize=8, color=INK, ha="right")
    right.set_yscale("log")
    right.set_yticks([10, 20, 50, 100, 300], labels=["10", "20", "50", "100", "300"])
    right.minorticks_off()
    style(right, "Largest turn, 6 mm beside (mrad)", "grip force over old prediction", "")
    legend(right, loc="upper right")
    save(figure, output)


def factor_chart(rows: Rows, output: Path) -> None:
    """One factor at a time at the same grip: simulated beside the independent reference."""
    skipped = ("nominal", "grip over static prediction", "mass and friction, same grip ratio")
    chosen = [r for r in rows if r["factor"] not in skipped]
    chosen = [r for r in chosen if r["outcome"] in ("held", "slipped")]
    chosen = [r for r in chosen if float(r["largest_turn_mrad"]) > 1]
    [nominal] = _pick(rows, factor="nominal")
    figure, axes = plt.subplots(figsize=(8.6, 0.235 * len(chosen) + 1.0))
    places = np.arange(len(chosen))[::-1]
    modelled = [
        float(r["reference_turn_mrad"]) if r["simulated_over_reference"] else np.nan
        for r in chosen
    ]
    axes.scatter(
        modelled, places, s=34, color=BLUE, marker=MARKERS[0], label="reference", zorder=3
    )
    axes.scatter(
        _numbers(chosen, "largest_turn_mrad"), places, s=60, facecolors="none", linewidths=1.6,
        edgecolors=ORANGE, marker=MARKERS[1], label="simulated", zorder=4,
    )  # fmt: skip
    axes.axvline(float(nominal["largest_turn_mrad"]), color=GRID, linewidth=2, zorder=1)
    axes.axvline(LIMIT_MRAD, color=MUTED, linewidth=1, linestyle=DASHED)
    axes.set_xscale("log")
    axes.set_xticks([10, 50, 100, 500, 1000], labels=["10", "50", "100", "500", "1000"])
    axes.minorticks_off()
    axes.set_yticks(places, labels=[f"{r['factor']}: {r['level']}" for r in chosen], fontsize=8)
    style(axes, "Largest turn (mrad). Grey: nominal case. Dashed: allowed", "", "")
    legend(axes, loc="upper right")
    save(figure, output)


def over_time(rows: Rows, output: Path) -> None:
    levels = list(dict.fromkeys(r["level"] for r in rows))
    figure, panels = plt.subplots(1, len(levels), figsize=(12, 3.2), sharey=True)
    for axes, level in zip(panels, levels, strict=True):
        chosen = _pick(rows, level=level)
        time = _numbers(chosen, "time_s")
        for name, colour, text, line, width in (
            ("turn_mrad", ORANGE, "compliant fingertip", "-", 2.4),
            ("reference_mrad", BLUE, "reference model", DASHED, 1.6),
            ("rigid_pads_mrad", INK, "rigid pads", "-", 1.2),
        ):
            values = -np.array(_numbers(chosen, name))
            axes.plot(time, values, color=colour, linewidth=width, linestyle=line, label=text)
        axes.axhline(LIMIT_MRAD, color=MUTED, linewidth=1, linestyle=(0, (1, 2)))
        axes.set_yscale("symlog", linthresh=20)
        axes.set_yticks([0, 10, 20, 50, 100, 300], labels=["0", "10", "20", "50", "100", "300"])
        style(axes, level, "time since the lift began (s)", "")
    panels[0].set_ylabel("turn (mrad)", fontsize=9, color=INK)
    legend(panels[0], loc="upper left")
    save(figure, output)


def curves(rows: Rows, output: Path) -> None:
    """Moment against angle: closed form, brush model, simulation."""
    names = list(dict.fromkeys(r["fingertip"] for r in rows))
    figure, axes = plt.subplots(figsize=(6.4, 4.0))
    for name, colour in zip(names, (ORANGE, BLUE, AQUA), strict=True):
        chosen = _pick(rows, fingertip=name)
        moment = np.array(_numbers(chosen, "moment_mnm"))
        shown = np.array(_numbers(chosen, "rig_mrad")) < 120
        axes.plot(np.array(_numbers(chosen, "rig_mrad"))[shown], moment[shown], color=colour,
                  linewidth=3, alpha=0.45, label=name)  # fmt: skip
        closed = np.array(_numbers(chosen, "closed_form_mrad"))
        fits = closed < 120
        axes.plot(closed[fits], moment[fits], color=INK, linewidth=1, linestyle=DASHED)
        brush = np.array(_numbers(chosen, "brush_mrad"))
        keep = np.flatnonzero(brush < 120)[::6]
        axes.plot(brush[keep], moment[keep], color=colour, marker="o", markersize=4, linewidth=0)
    axes.plot([], [], color=INK, linewidth=1, linestyle=DASHED, label="closed form")
    axes.plot([], [], color=MUTED, marker="o", markersize=4, linewidth=0, label="brush model")
    axes.axvline(LIMIT_MRAD, color=MUTED, linewidth=1, linestyle=(0, (1, 2)))
    axes.set_xlim(0, 120)
    axes.set_ylim(0)
    style(axes, "Moment on one fingertip at 10 N (mN m). Lines: simulated", "turn (mrad)", "")
    legend(axes, loc="lower right")
    save(figure, output)


def progression(rows: Rows, output: Path) -> None:
    """The same slow ramp as a force, a moment and both: truth above, observation below."""
    figure, grid = plt.subplots(2, 3, figsize=(11.6, 6.4), sharex=True)
    flat = _pick(rows, shape="cuboid")
    panels = (
        (grid[0, 0], "turn_mrad", "TRUTH  turn (mrad)", 200),
        (grid[0, 1], "shift_um", "TRUTH  displacement (um)", 1000),
        (grid[0, 2], "sliding_fraction", "TRUTH  share of taxels sliding", 1.05),
        (grid[1, 0], "obs_moment_mnm", "OBSERVED  moment, one fingertip (mN m)", 22),
        (grid[1, 1], "obs_uniformity", "OBSERVED  04A uniformity", 1.05),
        (grid[1, 2], "obs_mobilised", "OBSERVED  estimated mobilised friction", 1.2),
    )
    for axes, name, title, top in panels:
        for load, colour in (("force", BLUE), ("force and moment", AQUA), ("moment", ORANGE)):
            chosen = [r for r in _pick(flat, load=load) if float(r["time_s"]) > 1.45]
            axes.plot(
                _numbers(chosen, "mobilised"), np.abs(_numbers(chosen, name)), color=colour,
                linewidth=2, label=load,
            )  # fmt: skip
        axes.set_xlim(0.1, 1.0)
        axes.set_ylim(0, top)
        style(axes, title, "true mobilised friction" if axes in grid[1] else "", "")
    grid[0, 0].axhline(LIMIT_MRAD, color=MUTED, linewidth=1, linestyle=DASHED)
    grid[0, 0].text(0.12, LIMIT_MRAD * 1.08, "allowed: 0.05 rad", fontsize=8, color=INK)
    legend(grid[0, 0], loc="upper left")
    save(figure, output)


def patches(rows: Rows, output: Path) -> None:
    """Pressure and shear as observed; sliding taxels as the simulator knows them."""
    loads = ("force", "force and moment", "moment")
    levels = list(dict.fromkeys(r["mobilised"] for r in rows))
    figure, grid = plt.subplots(3, 2 * len(levels), figsize=(12.6, 6.6))
    top = max(_numbers(rows, "obs_normal_n"))
    pull = max(np.hypot(_numbers(rows, "obs_shear_y_n"), _numbers(rows, "obs_shear_z_n")))
    for line, load in enumerate(loads):
        for column, level in enumerate(levels):
            chosen = _pick(rows, load=load, mobilised=level)
            observed, truth = grid[line, column], grid[line, len(levels) + column]
            n = round(len(chosen) ** 0.5)
            pressure = np.array(_numbers(chosen, "obs_normal_n")).reshape(n, n).T
            box = (-10.0, 10.0, -10.0, 10.0)
            observed.imshow(pressure, origin="lower", extent=box, cmap="Blues", vmin=0, vmax=top)
            observed.quiver(
                _numbers(chosen, "y_mm"), _numbers(chosen, "z_mm"),
                _numbers(chosen, "obs_shear_y_n"), _numbers(chosen, "obs_shear_z_n"),
                scale=pull / 4.5, scale_units="xy", angles="xy", width=0.009, color=INK,
            )  # fmt: skip
            state = np.where(pressure > 1e-3, 1.0, 0.0)
            sliding = np.array(_numbers(chosen, "sliding")).reshape(n, n).T > 0
            colours = np.array([[0.945] * 3, [0.145, 0.49, 0.878], [0.957, 0.447, 0.188]])
            truth.imshow(
                colours[(state + (sliding & (state > 0))).astype(int)], origin="lower", extent=box
            )
            for axes in (observed, truth):
                axes.set_xticks([])
                axes.set_yticks([])
                for spine in axes.spines.values():
                    spine.set_visible(False)
            if line == 0:
                share = f"{100 * float(level):.0f} % of friction used"
                observed.set_title(f"OBSERVED\n{share}", fontsize=8.5, color=INK, loc="left")
                truth.set_title(f"TRUTH\n{share}", fontsize=8.5, color=INK, loc="left")
        grid[line, 0].set_ylabel(load, fontsize=10, color=INK)
    figure.legend(
        handles=[Patch(color=BLUE, label="sticks"), Patch(color=ORANGE, label="slides now")],
        loc="upper right", ncols=2, frameon=False, fontsize=9, bbox_to_anchor=(1.0, 1.045),
    )  # fmt: skip
    figure.tight_layout()
    figure.savefig(
        output, dpi=150, facecolor="white", metadata={"Software": None}, bbox_inches="tight"
    )
    plt.close(figure)


def designs(limits: Rows, dynamic: Rows, output: Path) -> None:
    """Check A2 as written, and the second check against the dynamic reference."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.0), sharey=False)
    cases = (
        ("pads 6 mm beside the centre", BLUE, MARKERS[0]),
        ("pads 14 mm beside the centre", ORANGE, MARKERS[1]),
        ("centre of mass 6 mm off", AQUA, MARKERS[2]),
        ("bar, pitch 45 deg in 0.8 s", INK, "D"),
    )
    names = list(dict.fromkeys(r["design"] for r in limits))
    places = np.arange(len(names))[::-1]
    left.axvspan(0.9, 1.1, color=GRID, alpha=0.6, linewidth=0)
    for index, (case, colour, marker) in enumerate(cases):
        rows = [_pick(limits, design=n, label=case)[0] for n in names]
        found = np.array(_numbers(rows, "measured_over_predicted"))
        at = places + 0.24 - 0.16 * index
        inside = np.isfinite(found)
        left.scatter(found[inside], at[inside], color=colour, marker=marker, s=38, label=case,
                     zorder=3)  # fmt: skip
        left.scatter(np.full((~inside).sum(), 1.262), at[~inside], color=colour, marker=">", s=38,
                     zorder=3)  # fmt: skip
    left.set_xlim(0.85, 1.28)
    left.set_yticks(places, labels=names)
    style(left, "A2: limit over old prediction. Arrow: above 1.25", "", "")
    legend(left, loc="lower left")
    right.axvspan(0.9, 1.1, color=GRID, alpha=0.6, linewidth=0)
    order = list(dict.fromkeys(r["case"] for r in dynamic))
    places = np.arange(len(order))[::-1]
    for name, colour, marker, offset in zip(
        dict.fromkeys(r["design"] for r in dynamic), (BLUE, ORANGE, AQUA, INK), (*MARKERS, "D"),
        (0.2, 0.0, -0.2, -0.3), strict=False,
    ):  # fmt: skip
        rows = [_pick(dynamic, design=name, case=c)[0] for c in order]
        right.scatter(_numbers(rows, "measured_over_reference"), places + offset, color=colour,
                      marker=marker, s=38, label=name, zorder=3)  # fmt: skip
    right.set_xlim(0.8, 1.25)
    right.set_yticks(places, labels=order, fontsize=8)
    style(right, "A2d: limit over dynamic reference", "", "")
    legend(right, loc="lower right")
    save(figure, output)


def detection(rows: Rows, output: Path) -> None:
    """The criterion on the new validation set, for both ends of a grasp."""
    figure, panels = plt.subplots(1, 3, figsize=(12.4, 4.0), sharey=True)
    chosen = [
        r for r in rows
        if r["set"] == "turn-validate" and r["condition"] == "moderate" and r["point"] == "strict"
    ]  # fmt: skip
    places = np.arange(len(SHOWN))[::-1]
    for target, colour, marker, offset, text in (
        ("gross slip", BLUE, MARKERS[0], 0.13, "before gross slip"),
        ("loss of hold", ORANGE, MARKERS[1], -0.13, "before 0.05 rad, 1 mm or gross slip"),
    ):
        part = [_pick(chosen, detector=n, target=target)[0] for n, _ in SHOWN]
        for axes, value in ((panels[0], "in_time_warnable"), (panels[1], "in_time")):
            middle = np.array(_numbers(part, value))
            low, high = (np.array(_numbers(part, f"{value}_{e}")) for e in ("low", "high"))
            axes.errorbar(
                middle, places + offset, xerr=np.abs(np.array([low, high]) - middle), fmt=marker,
                color=colour, markersize=6, elinewidth=1.2, label=text,
            )  # fmt: skip
        if target == "gross slip":
            middle = np.array(_numbers(part, "false_per_min"))
            low, high = (np.array(_numbers(part, f"false_per_min_{e}")) for e in ("low", "high"))
            panels[2].errorbar(
                middle, places, xerr=np.abs(np.array([low, high]) - middle), fmt=marker,
                color=colour, markersize=6, elinewidth=1.2,
            )  # fmt: skip
    panels[0].axvline(0.8, color=MUTED, linewidth=1, linestyle=DASHED)
    panels[2].axvline(2.0, color=MUTED, linewidth=1, linestyle=DASHED)
    for axes in panels[:2]:
        axes.set_xlim(0, 1)
    panels[2].set_xlim(0)
    panels[0].set_yticks(places, labels=[text for _, text in SHOWN])
    style(panels[0], "Warned in time, warnable events", "", "")
    style(panels[1], "Warned in time, all events", "", "")
    style(panels[2], "False alarms per minute", "", "")
    legend(panels[1], loc="lower right")
    save(figure, output)


def run(results: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    causes(
        read(results / "offcentre_split.csv"),
        read(results / "offcentre_factors.csv"),
        output / "offcentre_causes.png",
    )
    factor_chart(read(results / "offcentre_factors.csv"), output / "offcentre_factors.png")
    over_time(read(results / "offcentre_timelines.csv"), output / "offcentre_timelines.png")
    curves(read(results / "twist_curves.csv"), output / "twist_curves.png")
    progression(read(results / "turn_series.csv"), output / "turn_progression.png")
    patches(read(results / "turn_snapshots.csv"), output / "turn_patches.png")
    designs(
        read(results / "design_arm_limits.csv"),
        read(results / "design_arm_dynamic.csv"),
        output / "fingertip_designs.png",
    )
    detection(read(results / "turn_detection.csv"), output / "turn_detection.png")
