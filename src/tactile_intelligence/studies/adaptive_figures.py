"""Phase 05 report figures, drawn from the results alone."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from tactile_intelligence.experiments.adaptive_batch import (
    C0,
    C1,
    C2_AGG,
    C2_DIST,
    C3_AGG,
    C3_DIST,
    ONLY_DEMAND,
    ONLY_FRICTION,
    ORACLE,
    YOKED_AGG,
    YOKED_DIST,
)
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
from tactile_intelligence.studies.slip_figures import DASHED

EXPOSURE = "mean grip force over the task (N per finger)"
# One look for each controller in every figure.
LOOKS = {
    C0: (MUTED, "s", DASHED),
    C1: (INK, "s", "-"),
    C2_DIST: (ORANGE, MARKERS[1], "-"),
    YOKED_DIST: (ORANGE, "x", DASHED),
    C2_AGG: (BLUE, MARKERS[0], "-"),
    YOKED_AGG: (BLUE, "x", DASHED),
    C3_AGG: (BLUE, MARKERS[0], "-"),
    C3_DIST: (ORANGE, MARKERS[1], "-"),
    ONLY_DEMAND: (AQUA, MARKERS[2], "-"),
    ONLY_FRICTION: (AQUA, "v", DASHED),
    ORACLE: (AQUA, MARKERS[2], "-"),
}


def _below(axes: Axes, y: float = -0.17, columns: int = 5) -> None:
    """A legend under the panel, where it can hide no data."""
    axes.legend(
        frameon=False, fontsize=8, labelcolor=INK, loc="upper center",
        bbox_to_anchor=(0.5, y), ncols=columns,
    )  # fmt: skip


def _curve(axes: Axes, rows: Rows, name: str, band: bool = True) -> None:
    chosen = sorted(
        (r for r in rows if r["controller"] == name), key=lambda r: float(r["exposure_n"])
    )
    x = [float(r["exposure_n"]) for r in chosen]
    y, low, high = (
        [100 * float(r[k]) for r in chosen] for k in ("success", "success_low", "success_high")
    )
    colour, marker, line = LOOKS[name]
    if band:
        axes.fill_between(x, low, high, color=colour, alpha=0.12, linewidth=0)
    axes.plot(
        x, y, color=colour, marker=marker, linestyle=line, linewidth=2, markersize=6, label=name
    )


def curves(rows: Rows, levels: dict[str, float], output: Path) -> None:
    groups = (
        ("Continuous control", (C0, C1, C3_AGG, C3_DIST, ORACLE)),
        ("Event-triggered control", (C1, C2_DIST, YOKED_DIST, C2_AGG, YOKED_AGG)),
        ("What the pattern adds", (C3_AGG, C3_DIST, ONLY_DEMAND, ONLY_FRICTION)),
    )
    figure, panels = plt.subplots(1, 3, figsize=(13.2, 4.3), sharey=True)
    for axes, (title, names) in zip(panels, groups, strict=True):
        axes.axvline(levels["0.7"], color=GRID, linewidth=6, zorder=0)
        for name in names:
            _curve(axes, rows, name, band=not name.startswith("Yoked") and name != C0)
        style(axes, title, EXPOSURE, "objects kept in place (%)" if axes is panels[0] else "")
        axes.set_xlim(0, 41)
        axes.set_ylim(0, 100)
        legend(axes, loc="lower right")
    save(figure, output)


SHORT = {
    "P1": "P1: C3 aggregate\n- C1 fixed force",
    "P2": "P2: C3 distributed\n- C3 aggregate",
    "P3": "P3: C2 distributed\n- its yoked control",
}


def differences(primary: Rows, secondary: Rows, margin: float, output: Path) -> None:
    """The three primary comparisons at the three exposures, and by angular limit."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.6, 3.9), sharey=True)
    names = [r["comparison"] for r in primary]
    for axes in (left, right):
        axes.axvspan(-100 * margin, 100 * margin, color=GRID, alpha=0.6, linewidth=0)
        axes.axvline(0, color=MUTED, linewidth=1)
        axes.set_yticks(range(3), [SHORT[n] for n in names])
    left.invert_yaxis()  # shared by both panels

    def draw(
        axes: Axes, row: dict[str, str], y: float, colour: str, marker: str, label: str
    ) -> None:
        if label:  # also where the first comparison has no value
            axes.plot([], [], marker, color=colour, markersize=8, mec="white", label=label)
        if row["low"] in ("", "nan"):
            return
        value, low, high = (100 * float(row[k]) for k in ("difference", "low", "high"))
        axes.plot([low, high], [y, y], color=colour, linewidth=2)
        axes.plot(value, y, marker, color=colour, markersize=8, mec="white")

    looks = ((AQUA, "^"), (BLUE, "o"), (ORANGE, "s"))
    for k, row in enumerate(primary):
        pair = [r for r in secondary if (r["first"], r["second"]) == (row["first"], row["second"])]
        at = [r for r in pair if r["at"].startswith("exposure")]
        for step, (found, (colour, marker), text) in enumerate(
            zip(at, looks, ("50 %", "70 % (primary)", "90 %"), strict=True)
        ):
            label = f"where C1 keeps {text}" if k == 0 else ""
            draw(left, found, k + 0.22 * (step - 1), colour, marker, label)
        wide = [row, *(r for r in pair if "rad allowed" in r["at"])]
        for step, (found, (colour, marker), limit) in enumerate(
            zip(wide, (looks[1], looks[0], looks[2]), ("0.05", "0.1", "0.2"), strict=True)
        ):
            label = f"{limit} rad{' (primary)' if step == 0 else ''}" if k == 0 else ""
            draw(right, found, k + 0.22 * (step - 1), colour, marker, label)
    x = "difference in objects kept (points)"
    style(left, "At three grip forces", x, "")
    style(right, "At the middle force, for three angular limits", x, "")
    for axes in (left, right):
        _below(axes, columns=3)
    save(figure, output)


def parts(rows: Rows, output: Path) -> None:
    """Success at the middle exposure by loading and by shape."""
    figure, panels = plt.subplots(1, 2, figsize=(12.4, 4.4), width_ratios=(1.9, 1))
    names = (C1, C2_DIST, C3_AGG, C3_DIST, ORACLE)
    looks = {**LOOKS, C2_DIST: (MUTED, "D", "-")}
    for axes, key in zip(panels, ("load", "shape"), strict=True):
        chosen = [r for r in rows if r["by"] == key and r["level"] == "0.7" and not r["second"]]
        values = list(dict.fromkeys(r["part"] for r in chosen))
        for name in names:
            found = {r["part"]: r["success"] for r in chosen if r["first"] == name}
            x = [k for k, v in enumerate(values) if found[v]]
            y = [100 * float(found[values[k]]) for k in x]
            colour, marker, _ = looks[name]
            shift = 0.13 * (names.index(name) - 2)
            axes.plot(
                [k + shift for k in x], y, marker, color=colour, markersize=8, mec="white",
                label=name,
            )  # fmt: skip
        count = {r["part"]: r["scenarios"] for r in chosen}
        axes.set_xticks(
            range(len(values)),
            [f"{v.replace(' ', chr(10), 1)}\n(n={count[v]})" for v in values],
        )
        style(axes, f"By {'loading' if key == 'load' else key}", "", "objects kept in place (%)")
        axes.set_ylim(0, 103)
    _below(panels[0], -0.2)
    save(figure, output)


def forces(settings: Rows, summary: dict[str, dict[str, float | None]], output: Path) -> None:
    """Force for the same reliability, and what that force consists of."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.0, 4.0))
    names = [C1, C2_DIST, C2_AGG, C3_AGG, C3_DIST, ONLY_FRICTION, ORACLE]
    for k, name in enumerate(names):
        for key, colour, marker, text in (
            ("exposure_for_70_percent", BLUE, "o", "70 % kept"),
            ("exposure_for_80_percent", ORANGE, "s", "80 % kept"),
        ):
            value = summary[key].get(name)
            if value is None:
                left.text(
                    1,
                    k + (0.18 if marker == "s" else -0.18),
                    f"{text}: not measured",
                    fontsize=7,
                    color=MUTED,
                    va="center",
                )
            else:
                left.plot(
                    value,
                    k,
                    marker,
                    color=colour,
                    markersize=9,
                    mec="white",
                    label=text if k == 0 else "",
                )
    left.set_yticks(range(len(names)), names)
    left.invert_yaxis()
    left.set_xlim(0)
    style(left, "Grip force for the same reliability", EXPOSURE, "")
    _below(left)
    for name in (C1, C2_DIST, C3_AGG, C3_DIST, ORACLE):
        chosen = [r for r in settings if r["controller"] == name]
        colour, marker, line = {**LOOKS, C2_DIST: (MUTED, "D", "-")}[name]
        right.plot(
            [100 * float(r["success"]) for r in chosen], [float(r["excess_n"]) for r in chosen],
            color=colour, marker=marker, linestyle=line, linewidth=2, label=name,
        )  # fmt: skip
    style(
        right,
        "Force beyond the true need",
        "objects kept in place (%)",
        "mean excess (N per finger)",
    )
    right.set_ylim(0)
    _below(right, columns=3)
    save(figure, output)


def stability(responses: Rows, grips: Rows, output: Path) -> None:
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(13.2, 3.9))
    for name in (C3_AGG, C3_DIST):
        colour, marker, _ = LOOKS[name]
        chosen = [r for r in responses if r["controller"] == name and float(r["lead_s"]) == 0]
        delays = sorted({float(r["delay_ms"]) for r in chosen})
        for axes, key, load in ((left, "ripple", "none"), (middle, "overshoot", "step")):
            y = [
                100
                * max(
                    float(r[key])
                    for r in chosen
                    if float(r["delay_ms"]) == d and r["load"].startswith(load)
                )
                for d in delays
            ]
            axes.plot(delays, y, color=colour, marker=marker, linewidth=2, label=name)
        found = [r for r in grips if r["signal"] == name and r["slid"] == "False"]
        right.plot(
            [float(r["mobilised_before"]) for r in found],
            [float(r["use_after"]) / float(r["use_before"]) for r in found],
            marker, color=colour, markersize=7, mec="white", label=name,
        )  # fmt: skip
    for axes, limit in ((left, 2.0), (middle, 25.0)):
        axes.axhline(limit, color=MUTED, linewidth=1, linestyle=DASHED)
        axes.text(0, limit, " limit", fontsize=8, color=MUTED, va="bottom")
        axes.set_ylim(0, 1.2 * limit)
    right.axhline(1, color=MUTED, linewidth=1, linestyle=DASHED)
    right.set_ylim(0, 1.1)
    style(left, "Largest ripple while holding (%)", "sensor delay (ms)", "")
    style(middle, "Largest overshoot after a sudden load (%)", "sensor delay (ms)", "")
    style(
        right,
        "50 % more grip: estimated use, after / before",
        "true mobilised friction before",
        "",
    )
    legend(left, loc="center right")
    save(figure, output)


def examples(rows: Rows, output: Path) -> None:
    """Grip force and turn over time in single scenarios of the pilot set."""
    cases = list(dict.fromkeys(r["case"] for r in rows))
    figure, panels = plt.subplots(2, len(cases), figsize=(13.2, 5.6), sharex=True, squeeze=False)
    names = (C1, C3_AGG, C3_DIST)
    for column, case in enumerate(cases):
        force, motion = panels[:, column]
        chosen = [r for r in rows if r["case"] == case]
        first = [r for r in chosen if r["controller"] == names[0]]
        time = [float(r["time_s"]) for r in first]
        force.fill_between(
            time, [float(r["need_n"]) for r in first], color=GRID, linewidth=0, label="true need"
        )
        for name in names:
            part = [r for r in chosen if r["controller"] == name]
            x = [float(r["time_s"]) for r in part]
            colour, _, _ = LOOKS[name]
            force.plot(
                x, [float(r["force_n"]) for r in part], color=colour, linewidth=2, label=name
            )
            used = [max(float(r["shift_mm"]), float(r["turn_rad"]) / 0.05) for r in part]
            motion.plot(x, used, color=colour, linewidth=2, label=name)
        motion.axhline(1, color=MUTED, linewidth=1, linestyle=DASHED)
        motion.fill_between([], [], color=GRID, linewidth=0, label="true need")
        motion.set_ylim(0, 2)
        style(force, case, "", "grip force (N per finger)" if column == 0 else "")
        style(motion, "", "time since the lift (s)", "motion / limit" if column == 0 else "")
    _below(panels[1, len(cases) // 2], -0.25)
    top = max(axes.get_ylim()[1] for axes in panels[0])
    for axes in panels[0]:
        axes.set_ylim(0, top)
    save(figure, output)


def limits(rows: Rows, frozen_level: float, output: Path) -> None:
    """What the oracle knows, taken away or given one part at a time. Exploratory."""
    # In the order of what each case knows; the fixed force is the reference in both panels.
    groups = (
        (
            "True load, friction and lever, but later",
            (
                ("need 0.2 s ahead", AQUA, MARKERS[2], "-"),
                ("need now", BLUE, MARKERS[0], "-"),
                ("need 50 ms late", ORANGE, MARKERS[1], "-"),
            ),
        ),
        (
            "Tactile control that is told the friction",
            (
                ("C3 aggregate, friction known", BLUE, MARKERS[0], "-"),
                ("C3 aggregate, friction known, floor 3 N", ORANGE, MARKERS[1], "-"),
            ),
        ),
    )
    figure, panels = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    for axes, (title, cases) in zip(panels, groups, strict=True):
        axes.axvline(frozen_level, color=GRID, linewidth=6, zorder=0)
        for name, colour, marker, line in ((C1, *LOOKS[C1]), *cases):
            chosen = sorted(
                (r for r in rows if r["controller"] == name),
                key=lambda r: float(r["exposure_n"]),
            )
            axes.plot(
                [float(r["exposure_n"]) for r in chosen],
                [100 * float(r["success"]) for r in chosen],
                color=colour, marker=marker, linestyle=line, linewidth=2, markersize=6, label=name,
            )  # fmt: skip
        style(axes, title, EXPOSURE, "objects kept in place (%)" if axes is panels[0] else "")
        axes.set_xlim(0, 41)
        axes.set_ylim(0, 100)
        _below(axes, columns=2)
    save(figure, output)


def run(results: Path, output: Path) -> None:
    summary = json.loads((results / "comparison_summary.json").read_text())
    frozen = json.loads((results / "frozen.json").read_text())
    levels = frozen["exposure_levels_n"]
    settings, secondary = read(results / "curves.csv"), read(results / "secondary.csv")
    curves(settings, levels, output / "adaptive_curves.png")
    differences(
        read(results / "primary.csv"), secondary, frozen["margin"], output / "adaptive_primary.png"
    )
    parts(read(results / "parts.csv"), output / "adaptive_parts.png")
    forces(settings, summary, output / "adaptive_force.png")
    stability(
        read(results / "stability_responses.csv"),
        read(results / "stability_more_grip.csv"),
        output / "adaptive_stability.png",
    )
    examples(read(results / "examples.csv"), output / "adaptive_examples.png")
    limits(read(results / "limits.csv"), levels["0.7"], output / "adaptive_limits.png")
