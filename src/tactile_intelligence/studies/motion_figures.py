"""Phase 05B report figures, drawn from the results alone."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from tactile_intelligence.experiments.adaptive_batch import C1, C3_AGG, ORACLE
from tactile_intelligence.experiments.motion_episodes import C4, C5, C6, CONTROLLERS
from tactile_intelligence.studies.adaptive_figures import EXPOSURE
from tactile_intelligence.studies.figures import (
    AQUA,
    BLUE,
    GRID,
    INK,
    MUTED,
    ORANGE,
    Rows,
    legend,
    read,
    save,
    style,
)
from tactile_intelligence.studies.motion_examples import TIMELINE
from tactile_intelligence.studies.slip_figures import DASHED

LOOKS = {
    C1: (INK, "s", "-"),
    C3_AGG: (BLUE, "o", "-"),
    C4: (ORANGE, "D", "-"),
    C5: (AQUA, "^", "-"),
    C6: (AQUA, "v", DASHED),
    ORACLE: (MUTED, "x", DASHED),
}
KEPT = "objects kept in place (%)"


def _below(axes: Axes, y: float = -0.17, columns: int = 6) -> None:
    axes.legend(
        frameon=False, fontsize=8, labelcolor=INK, loc="upper center",
        bbox_to_anchor=(0.5, y), ncols=columns,
    )  # fmt: skip


def _under(figure: Figure, axes: Axes) -> None:
    """One legend for several panels, which must not push them apart."""
    handles, labels = axes.get_legend_handles_labels()
    figure.legend(
        handles, labels, frameon=False, fontsize=8, labelcolor=INK,
        loc="outside lower center", ncols=len(labels),
    )  # fmt: skip


def curves(rows: Rows, exposure: float, output: Path) -> None:
    """Over all scenarios, and apart for what the robot can and cannot foresee."""
    figure, panels = plt.subplots(1, 3, figsize=(13.2, 4.5), sharey=True, layout="constrained")
    for axes, (title, family) in zip(
        panels,
        (
            ("All scenarios", ""),
            ("Predictable: the robot's own motion", "predictable"),
            ("Unpredictable: loads from outside", "unpredictable"),
        ),
        strict=True,
    ):
        axes.axvline(exposure, color=GRID, linewidth=6, zorder=0)
        for name in CONTROLLERS:
            colour, marker, line = LOOKS[name]
            chosen = [r for r in rows if r["controller"] == name]
            x_key = f"exposure {family}" if family else "exposure_n"
            chosen.sort(key=lambda r, k=x_key: float(r[k]))  # type: ignore[misc]
            x = [float(r[x_key]) for r in chosen]
            y = [100 * float(r[f"success {family}" if family else "success"]) for r in chosen]
            if not family and name in (C1, C5):
                low, high = (
                    [100 * float(r[k]) for r in chosen] for k in ("success_low", "success_high")
                )
                axes.fill_between(x, low, high, color=colour, alpha=0.12, linewidth=0)
            axes.plot(
                x, y, color=colour, marker=marker, linestyle=line, linewidth=2, markersize=6,
                label=name,
            )  # fmt: skip
        style(axes, title, EXPOSURE, KEPT if axes is panels[0] else "")
        axes.set_xlim(0, 32)
        axes.set_ylim(0, 102)
    _under(figure, panels[0])
    save(figure, output)


def effects(primary: Rows, parts: Rows, recovery: Rows, output: Path) -> None:
    """Primary comparisons, the same by family, and the share of the oracle's advantage."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.6, 4.3), width_ratios=(1.25, 1))
    left.axvspan(-10, 10, color=GRID, alpha=0.6, linewidth=0)
    left.axvline(0, color=MUTED, linewidth=1)
    looks = (
        ("all scenarios", INK, "s"),
        ("predictable", BLUE, "o"),
        ("unpredictable", ORANGE, "D"),
        ("mixed", AQUA, "^"),
    )
    for k, row in enumerate(primary):
        pair = {
            r["part"]: r
            for r in parts
            if r["by"] == "family" and (r["first"], r["second"]) == (row["first"], row["second"])
        }
        for step, (part, colour, marker) in enumerate(looks):
            found = row if step == 0 else pair[part]
            y = k + 0.18 * (step - 1.5)
            if found["low"] in ("", "nan"):
                left.text(0, y, f" {part}: not measured here", fontsize=7, va="center")
                continue
            value, low, high = (100 * float(found[v]) for v in ("difference", "low", "high"))
            left.plot([low, high], [y, y], color=colour, linewidth=2)
            left.plot(value, y, marker, color=colour, markersize=8, mec="white",
                      label=part if k == 0 else "")  # fmt: skip
    left.set_yticks(
        range(len(primary)),
        [f"{r['comparison']}: {r['first']}\n- {r['second']}" for r in primary],
    )
    left.invert_yaxis()
    style(
        left,
        "Same grip force: who keeps more? (grey: below what matters)",
        "difference in objects kept (points)",
        "",
    )
    _below(left, columns=4)
    chosen = [r for r in recovery if r["reference"] == C1]
    names = (C3_AGG, C4, C5, C6)
    for step, (family, colour, marker) in enumerate((("all", INK, "s"), *looks[1:])):
        for k, name in enumerate(names):
            row = next(r for r in chosen if (r["family"], r["controller"]) == (family, name))
            if row["low"] in ("", "nan"):
                continue
            value, low, high = (100 * float(row[v]) for v in ("recovered", "low", "high"))
            y = k + 0.18 * (step - 1.5)
            right.plot([low, high], [y, y], color=colour, linewidth=2)
            right.plot(value, y, marker, color=colour, markersize=8, mec="white",
                       label=family if k == 0 else "")  # fmt: skip
    right.axvline(0, color=MUTED, linewidth=1)
    right.axvline(100, color=MUTED, linewidth=1, linestyle=DASHED)
    right.set_yticks(range(len(names)), names)
    right.invert_yaxis()
    style(
        right,
        "How much of the oracle's advantage is recovered?",
        "% of the way from fixed force (0) to oracle (100)",
        "",
    )
    _below(right, columns=4)
    save(figure, output)


def kinds(rows: Rows, output: Path) -> None:
    """Differences to the fixed force for every kind of load."""
    figure, axes = plt.subplots(figsize=(11.5, 4.6))
    chosen = [r for r in rows if r["by"] == "load" and r["second"] == C1]
    values = sorted({r["part"] for r in chosen})
    axes.axhline(0, color=MUTED, linewidth=1)
    names = (C3_AGG, C4, C5, ORACLE)
    for name in names:
        colour, marker, _ = LOOKS[name]
        found = {r["part"]: r["difference"] for r in chosen if r["first"] == name}
        x = [k for k, v in enumerate(values) if found[v] not in ("", "nan")]
        axes.plot(
            [k + 0.14 * (names.index(name) - 1.5) for k in x],
            [100 * float(found[values[k]]) for k in x],
            marker, color=colour, markersize=8, label=name,
        )  # fmt: skip
    count = {r["part"]: r["scenarios"] for r in chosen}
    axes.set_xticks(
        range(len(values)), [f"{v.replace(' ', chr(10))}\nn={count[v]}" for v in values]
    )
    style(axes, "Success minus that of the fixed force, same mean force", "", "points")
    _below(axes, -0.26)
    save(figure, output)


def timelines(rows: Rows, output: Path) -> None:
    """Planned acceleration, grip force and motion in the hand, in single scenarios."""
    scenario = {r["case"]: r["scenario"] for r in rows}
    cases = [c for c in scenario if c != TIMELINE]
    if scenario[TIMELINE] not in {scenario[c] for c in cases}:
        cases.insert(0, TIMELINE)
    figure, panels = plt.subplots(
        3, len(cases), figsize=(4.4 * len(cases), 7.0), sharex=True, squeeze=False,
        height_ratios=(0.7, 1, 0.8), layout="constrained",
    )  # fmt: skip
    for column, case in enumerate(cases):
        motion, force, moved = panels[:, column]
        chosen = [r for r in rows if r["case"] == case]
        longest = max(
            (C1, C3_AGG, C4, C5), key=lambda n: sum(r["controller"] == n for r in chosen)
        )
        first = [r for r in chosen if r["controller"] == longest]
        time = [float(r["time_s"]) for r in first]
        motion.plot(time, [float(r["side_m_s2"]) for r in first], color=INK, label="sideways")
        motion.plot(
            time, [float(r["up_m_s2"]) for r in first], color=MUTED, linestyle=DASHED, label="up"
        )
        force.fill_between(
            time, [float(r["need_n"]) for r in first], color=GRID, linewidth=0, label="true need"
        )
        moved.fill_between([], [], color=GRID, linewidth=0, label="true need")
        for name in (C1, C3_AGG, C4, C5):
            part = [r for r in chosen if r["controller"] == name]
            x = [float(r["time_s"]) for r in part]
            colour, _, _ = LOOKS[name]
            force.plot(x, [float(r["force_n"]) for r in part], color=colour, linewidth=2)
            used = [max(float(r["shift_mm"]), float(r["turn_rad"]) / 0.05) for r in part]
            moved.plot(x, used, color=colour, linewidth=2, label=name)
        moved.axhline(1, color=MUTED, linewidth=1, linestyle=DASHED)
        moved.set_ylim(0, 2)
        title = case.replace(": ", "\n") if ": " in case else f"{case}\n"
        style(motion, title, "", "planned acceleration\n(m/s²)" if column == 0 else "")
        style(force, "", "", "grip force (N per finger)" if column == 0 else "")
        style(moved, "", "time since the lift (s)", "motion / limit" if column == 0 else "")
    legend(panels[0, 0], loc="lower left")
    _under(figure, panels[2, 0])
    for line in panels[:2]:
        low = min(axes.get_ylim()[0] for axes in line)
        high = max(axes.get_ylim()[1] for axes in line)
        for axes in line:
            axes.set_ylim(low, high)
    save(figure, output)


def latency(chain: Rows, variants: Rows, output: Path) -> None:
    """Where the time goes, and what shortening each part is worth."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(13.0, 4.8), width_ratios=(1, 1.25))
    stages = [k for k in chain[0] if k not in ("load", "target")]
    for (load, colour, marker), shift in zip(
        (("step of shear", BLUE, "o"), ("step of moment", ORANGE, "D")), (-0.1, 0.1), strict=True
    ):
        rows = [r for r in chain if r["load"] == load]
        values = [float(np.mean([float(r[s]) for r in rows])) for s in stages]
        left.plot(
            values, [k + shift for k in range(len(stages))], marker=marker, color=colour,
            linewidth=1, markersize=8, label=load,
        )  # fmt: skip
    left.set_yticks(range(len(stages)), stages)
    left.invert_yaxis()
    left.set_xlim(0)
    style(left, "When each stage has made half of its change", "ms after a sudden load", "")
    _below(left, columns=2)
    names = [v for v in dict.fromkeys(r["variant"] for r in variants) if v != "as it is"]
    right.axvline(0, color=MUTED, linewidth=1)
    for name, shift in ((C3_AGG, -0.13), (C5, 0.13)):
        colour, marker, _ = LOOKS[name]
        for k, variant in enumerate(names):
            row = next(r for r in variants if (r["variant"], r["controller"]) == (variant, name))
            value, low, high = (100 * float(row[v]) for v in ("change", "low", "high"))
            right.plot([low, high], [k + shift] * 2, color=colour, linewidth=2)
            right.plot(value, k + shift, marker, color=colour, markersize=8, mec="white",
                       label=name if k == 0 else "")  # fmt: skip
    right.set_yticks(range(len(names)), names)
    right.invert_yaxis()
    style(right, "One part changed at a time", "change in objects kept (points)", "")
    _below(right, columns=2)
    save(figure, output)


def sensitivity(rows: Rows, output: Path) -> None:
    """Success when one thing is wrong, relative to the same controller without it."""
    figure, axes = plt.subplots(figsize=(10.6, 7.6))
    cases = [c for c in dict.fromkeys(r["case"] for r in rows) if c != "as it is"]
    axes.axvline(0, color=MUTED, linewidth=1)
    names = (C1, C3_AGG, C4, C5, C6)
    for name in names:
        colour, marker, _ = LOOKS[name]
        labelled = False
        for k, case in enumerate(cases):
            found = [r for r in rows if (r["case"], r["controller"]) == (case, name)]
            if not found:
                continue
            value, low, high = (100 * float(found[0][v]) for v in ("change", "low", "high"))
            y = k + 0.16 * (names.index(name) - 2)
            axes.plot([low, high], [y, y], color=colour, linewidth=2)
            axes.plot(value, y, marker, color=colour, markersize=7,
                      mec=colour if name == C6 else "white", mfc="white" if name == C6 else colour,
                      label="" if labelled else name)  # fmt: skip
            labelled = True
    axes.set_yticks(range(len(cases)), cases)
    axes.invert_yaxis()
    style(
        axes, "Wrong knowledge and harder conditions, one at a time",
        "change in objects kept (points)", "",
    )  # fmt: skip
    _below(axes, -0.1)
    save(figure, output)


def run(results: Path, output: Path) -> None:
    exposure = json.loads((results / "frozen.json").read_text())["exposure_n"]
    parts = read(results / "parts.csv")
    curves(read(results / "curves.csv"), exposure, output / "motion_curves.png")
    effects(
        read(results / "primary.csv"),
        parts,
        read(results / "oracle_recovery.csv"),
        output / "motion_effects.png",
    )
    kinds(parts, output / "motion_kinds.png")
    timelines(read(results / "examples.csv"), output / "motion_timelines.png")
    latency(
        read(results / "latency_chain.csv"),
        read(results / "latency_variants.csv"),
        output / "motion_latency.png",
    )
    sensitivity(read(results / "sensitivity.csv"), output / "motion_sensitivity.png")
