"""Phase 04A report figures. One replays a recorded episode; the rest read the results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes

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

DASHED = (0, (4, 3))
MOST_ALARMS = 30.0  # per minute; more is written, not drawn
SHAPES = ("cuboid", "cylinder", "sphere")
# One colour and marker per detector, in every figure.
SHOWN = (
    ("D1 force ratio", ORANGE, MARKERS[1]),
    ("D3 distribution", AQUA, MARKERS[2]),
    ("D5 all", BLUE, MARKERS[0]),
)
Style = tuple[str, str, str]


def _pick(rows: Rows, **wanted: str) -> Rows:
    return [r for r in rows if all(r[k] == v for k, v in wanted.items())]


def _numbers(rows: Rows, name: str) -> list[float]:
    return [float(r[name]) if r[name] else float("nan") for r in rows]


def diagnosis(contact: Rows, output: Path) -> None:
    """The Phase 03 feature and its repairs, on the same ramps."""
    figure, panels = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    features = (
        ("evenness, true contact axes", "local ratios, true contact axes (privileged)"),
        ("uniformity", "tilt removed: uniformity"),
        ("progress", "tilt removed: progress"),
        ("evenness", "Phase 03: evenness"),
        ("total ratio", "total shear / normal"),
    )
    base = _pick(contact, factor="as in Phase 03")
    for axes, sensor, title in zip(
        panels, ("ideal", "moderate"), ("Ideal taxels", "Moderate sensor errors"), strict=True
    ):
        for shape, name, colour, marker, offset in zip(
            ("flat", "cylinder", "sphere"),
            SHAPES,
            (BLUE, ORANGE, AQUA),
            MARKERS,
            (0.2, 0.0, -0.2),
            strict=True,
        ):
            [row] = _pick(base, object=shape)
            shown = [f for f in features if sensor == "ideal" or f[0] != features[0][0]]
            places = [len(features) - 1 - features.index(f) + offset for f in shown]
            axes.scatter(
                [float(row[f"{f} | {sensor}"]) for f, _ in shown], places, s=42, color=colour,
                marker=marker, edgecolors="white", linewidths=0.8, label=name, zorder=3,
            )  # fmt: skip
        axes.axvline(0.5, color=MUTED, linewidth=1, linestyle=DASHED)
        axes.set_xlim(0.45, 1.02)
        style(axes, title, "separation of partial and gross slip (0.5 = none)", "")
    panels[0].set_yticks(range(len(features))[::-1], labels=[text for _, text in features])
    legend(panels[1], loc="lower right")
    save(figure, output)


def filters(rows: Rows, example: Rows, output: Path) -> None:
    """Raw against filtered, then noise, delay and detection for every filter."""
    figure = plt.figure(figsize=(12, 3.9))
    signal = figure.add_axes((0.04, 0.14, 0.25, 0.76))
    noise = figure.add_axes((0.45, 0.14, 0.15, 0.76))
    lag = figure.add_axes((0.62, 0.14, 0.15, 0.76), sharey=noise)
    effect = figure.add_axes((0.79, 0.14, 0.2, 0.76), sharey=noise)
    time = _numbers(example, "time_s")
    signal.plot(time, _numbers(example, "raw"), color=GRID, linewidth=0.8, label="reported")
    for name, colour in (("Savitzky-Golay 60 ms", AQUA), ("moving average 30 ms", ORANGE)):
        signal.plot(time, _numbers(example, name), color=colour, linewidth=1.3, label=name)
    signal.plot(
        time, _numbers(example, "ideal"), color=INK, linewidth=1, linestyle=DASHED, label="true"
    )
    style(signal, "Shear on one taxel (N)", "time (s)", "")
    legend(signal, loc="lower center")

    order = sorted(rows, key=lambda r: float(r["limit_use_ap"]))
    places = np.arange(len(order))
    for axes, name, title in (
        (noise, "noise_left", "White noise left"),
        (lag, "ramp_lag_ms", "Lag behind a ramp (ms)"),
    ):
        axes.scatter(
            _numbers(order, name), places, s=36, color=BLUE, edgecolors="white", linewidths=0.8,
            zorder=3,
        )  # fmt: skip
        style(axes, title, "", "")
        axes.set_xlim(left=-0.04 * axes.get_xlim()[1])
    for name, colour, marker, text in (
        ("limit_use_ap", AQUA, MARKERS[2], "D3 distribution"),
        ("ratio_ap", ORANGE, MARKERS[1], "D1 force ratio"),
    ):
        effect.scatter(
            _numbers(order, name), places, s=36, color=colour, marker=marker, edgecolors="white",
            linewidths=0.8, label=text, zorder=3,
        )  # fmt: skip
    style(effect, "Precision-recall AUC, tuning set", "", "")
    effect.set_xlim(0, 0.75)
    legend(effect, loc="center right")
    noise.set_yticks(places, labels=[r["filter"] for r in order])
    for axes in (lag, effect):
        axes.tick_params(axis="y", labelleft=False)
    figure.savefig(output, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(figure)


def curves(points: Rows, results: Rows, output: Path) -> None:
    figure, grid = plt.subplots(2, 2, figsize=(8.6, 7.2))
    for column, condition in enumerate(("ideal", "moderate")):
        above, below = grid[0, column], grid[1, column]
        for name, colour, _ in SHOWN:
            chosen = _pick(points, condition=condition, detector=name)
            above.plot(
                _numbers(chosen, "false_positive_rate"), _numbers(chosen, "recall"), color=colour,
                linewidth=2, label=name,
            )  # fmt: skip
            below.plot(
                _numbers(chosen, "recall"), _numbers(chosen, "precision"), color=colour,
                linewidth=2, label=name,
            )  # fmt: skip
        [any_row] = _pick(results, condition=condition, detector="D5 all", point="strict")
        positive = float(any_row["tp"]) + float(any_row["fn"])
        base = positive / (positive + float(any_row["fp"]) + float(any_row["tn"]))
        above.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=DASHED, label="chance")
        below.axhline(base, color=MUTED, linewidth=1, linestyle=DASHED, label="chance")
        sensor = "ideal taxels" if condition == "ideal" else "moderate errors"
        style(above, f"ROC, {sensor}", "false-positive rate", "recall")
        style(below, f"Precision and recall, {sensor}", "recall", "precision")
        for axes in (above, below):
            axes.set_xlim(0, 1)
            axes.set_ylim(0, 1.02)
    legend(grid[0, 0], loc="lower right")
    legend(grid[1, 0], loc="upper right")
    save(figure, output)


def _dots(
    axes: Axes, rows: Rows, styles: tuple[Style, ...], key: str, order: list[str], value: str
) -> None:
    """Estimates with intervals, one line per entry of ``order``."""
    for index, (name, colour, marker) in enumerate(styles):
        offset = 0.22 * (1 - index)
        chosen = [_pick(rows, detector=name, **{key: k})[0] for k in order]
        middle = np.array(_numbers(chosen, value))
        spread = np.abs(
            np.array([_numbers(chosen, f"{value}_low"), _numbers(chosen, f"{value}_high")])
            - middle
        )
        axes.errorbar(
            middle, np.arange(len(order))[::-1] + offset, xerr=spread, fmt=marker, color=colour,
            markersize=6, markeredgecolor="white", markeredgewidth=0.7, elinewidth=1.2, label=name,
        )  # fmt: skip
    axes.set_yticks(range(len(order))[::-1], labels=order)


def performance(rows: Rows, by_shape: Rows, output: Path) -> None:
    """What the protocol decides on: warnings and false alarms, all shapes and each."""
    figure, grid = plt.subplots(2, 2, figsize=(9.6, 6.2), sharey="row")
    order = [
        "D1 force ratio", "D2 ratio rate", "D3 distribution", "D4 distribution and rate",
        "D5 aggregate", "D5 all", "control: normal force",
    ]  # fmt: skip
    present = {r["detector"] for r in rows}
    order = [n for n in order if n in present]
    points = (("strict", BLUE, MARKERS[0]), ("risk", ORANGE, MARKERS[1]))
    for axes, value, limit, title in (
        (grid[0, 0], "in_time_warnable", 0.8, "Warned in time, warnable events"),
        (grid[0, 1], "false_per_min", 2.0, "False alarms per minute"),
    ):
        for index, (point, colour, marker) in enumerate(points):
            chosen = [_pick(rows, condition="moderate", detector=n, point=point)[0] for n in order]
            middle = np.array(_numbers(chosen, value))
            spread = np.abs(
                np.array([_numbers(chosen, f"{value}_low"), _numbers(chosen, f"{value}_high")])
                - middle
            )
            axes.errorbar(
                middle, np.arange(len(order))[::-1] + 0.14 - 0.28 * index, xerr=spread, fmt=marker,
                color=colour, markersize=6, markeredgecolor="white", elinewidth=1.2,
                label=f"{point} threshold",
            )  # fmt: skip
        axes.axvline(limit, color=MUTED, linewidth=1, linestyle=DASHED)
        style(axes, title, "dashed: limit set in advance", "")
        axes.set_yticks(range(len(order))[::-1], labels=order)
    limit_by_panel: float | None
    strict = _pick(by_shape, condition="moderate", point="strict")
    for axes, value, title, limit_by_panel in (
        (grid[1, 0], "in_time_warnable", "Warned in time by shape, strict", 0.6),
        (grid[1, 1], "pr_auc", "Precision-recall AUC by shape", None),
    ):
        if value == "pr_auc":
            for index, (name, colour, marker) in enumerate(SHOWN):
                axes.scatter(
                    _numbers(
                        [_pick(strict, detector=name, shape=s)[0] for s in SHAPES], "pr_auc"
                    ),
                    np.arange(3)[::-1] + 0.22 * (1 - index), s=42, color=colour, marker=marker,
                    edgecolors="white", linewidths=0.8, label=name, zorder=3,
                )  # fmt: skip
            axes.set_xlim(0, 1)
        else:
            _dots(axes, strict, SHOWN, "shape", list(SHAPES), value)
        if limit_by_panel is not None:
            axes.axvline(limit_by_panel, color=MUTED, linewidth=1, linestyle=DASHED)
        style(axes, title, "", "")
    grid[0, 1].set_xlim(-0.5, 21)
    legend(grid[0, 1], loc="center right")
    legend(grid[1, 1], loc="center right")
    save(figure, output)


def confusion(rows: Rows, output: Path) -> None:
    """Share of each true class, so that the rare class is visible."""
    figure, panels = plt.subplots(1, 3, figsize=(8.8, 3.1))
    for axes, (name, _, _) in zip(panels, SHOWN, strict=True):
        [row] = _pick(rows, condition="moderate", detector=name, point="strict")
        counts = np.array(
            [[float(row["tn"]), float(row["fp"])], [float(row["fn"]), float(row["tp"])]]
        )
        share = counts / counts.sum(axis=1, keepdims=True)
        axes.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(2, 2):
            axes.text(
                j, i, f"{100 * share[i, j]:.1f} %\n{counts[i, j]:.0f}", ha="center", va="center",
                fontsize=9, color="white" if share[i, j] > 0.6 else INK,
            )  # fmt: skip
        style(axes, name, "", "")
        axes.grid(visible=False)
        axes.set_xticks([0, 1], labels=["silent", "alarm"])
        axes.set_yticks([0, 1], labels=["no slip\nwithin 100 ms", "slip now or\nwithin 100 ms"])
    save(figure, output)


def margins(leads: Rows, shares: Rows, output: Path) -> None:
    """When the first warning came, and how many events leave a given time."""
    figure, (when, enough) = plt.subplots(1, 2, figsize=(9.6, 3.7))
    for name, colour, _ in SHOWN:
        chosen = _pick(leads, condition="moderate", detector=name, point="risk")
        lead = np.array(_numbers(chosen, "lead_ms"))
        # A missed event never warns: the curve then ends below 1.
        found = np.sort(lead[np.isfinite(lead)])[::-1]
        when.step(
            np.r_[500, found, found[-1] if found.size else 0],
            np.r_[0, np.arange(1, found.size + 1), found.size] / len(lead), where="post",
            color=colour, linewidth=2, label=name,
        )  # fmt: skip
        part = _pick(shares, condition="moderate", detector=name, point="risk")
        x = np.array(_numbers(part, "required_ms"))
        enough.plot(x, _numbers(part, "warnable_events"), color=colour, linewidth=2, label=name)
        enough.plot(x, _numbers(part, "all_events"), color=colour, linewidth=1, linestyle=DASHED)
    when.axvline(0, color=MUTED, linewidth=1)
    when.set_xlim(300, -60)
    when.set_ylim(0, 1)
    style(when, "Events with a warning by then", "time before gross slip (ms)", "")
    enough.set_ylim(0, 1)
    style(enough, "Events that leave at least this time", "time needed to react (ms)", "")
    enough.plot([], [], color=MUTED, linewidth=1, linestyle=DASHED, label="all events")
    enough.plot([], [], color=MUTED, linewidth=2, label="warnable events")
    legend(when, loc="upper left")
    legend(enough, loc="upper right")
    save(figure, output)


def sensors(rows: Rows, output: Path) -> None:
    """Detectors designed for moderate errors, unchanged, on other sensors."""
    figure, panels = plt.subplots(1, 3, figsize=(12, 5.4), sharey=True)
    order = list(dict.fromkeys(r["condition"] for r in rows))
    strict = _pick(rows, point="strict")
    for axes, value, title in (
        (panels[0], "pr_auc", "Precision-recall AUC"),
        (panels[1], "in_time_warnable", "Warned in time, warnable events"),
        (panels[2], "false_per_min", "False alarms per minute"),
    ):
        for index, (name, colour, marker) in enumerate(SHOWN):
            chosen = [_pick(strict, detector=name, condition=c)[0] for c in order]
            found = np.array(_numbers(chosen, value))
            for row in np.flatnonzero(found > MOST_ALARMS):
                axes.text(
                    0.93 * MOST_ALARMS, len(order) - 1 - row + 0.22 * (1 - index),
                    f"{name}: {found[row]:.0f}, off the scale", ha="right", va="center",
                    fontsize=7, color=INK,
                )  # fmt: skip
            places = np.arange(len(order))[::-1] + 0.22 * (1 - index)
            axes.scatter(
                np.minimum(found, MOST_ALARMS), places, s=30, color=colour, marker=marker,
                edgecolors="white", linewidths=0.6, label=name,
                zorder=3,
            )  # fmt: skip
        style(axes, title, "", "")
    panels[2].axvline(2, color=MUTED, linewidth=1, linestyle=DASHED)
    panels[0].set_yticks(range(len(order))[::-1], labels=order)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.legend(
        *panels[0].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False,
        fontsize=8,
    )  # fmt: skip
    figure.savefig(output, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(figure)


def shifts(rows: Rows, output: Path) -> None:
    figure, panels = plt.subplots(1, 2, figsize=(9.6, 4.6), sharey=True)
    strict = _pick(rows, condition="moderate", point="strict")
    order = list(dict.fromkeys(r["set"] for r in strict))
    for axes, value, title in (
        (panels[0], "in_time", "Warned in time, all events"),
        (panels[1], "false_per_min", "False alarms per minute"),
    ):
        _dots(axes, strict, SHOWN, "set", order, value)
        style(axes, title, "", "")
    panels[1].axvline(2, color=MUTED, linewidth=1, linestyle=DASHED)
    panels[1].set_xlim(-1, 58)
    legend(panels[1], loc="lower right")
    save(figure, output)


def ablation(rows: Rows, output: Path) -> None:
    figure, panels = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    names = [n for n in dict.fromkeys(r["detector"] for r in rows) if n[:2] == "D5"]
    names += ["control: normal force"]
    for axes, condition in zip(panels, ("ideal", "moderate"), strict=True):
        chosen = [_pick(rows, condition=condition, detector=n, point="strict")[0] for n in names]
        middle = np.array(_numbers(chosen, "pr_auc"))
        spread = np.abs(
            np.array([_numbers(chosen, "pr_auc_low"), _numbers(chosen, "pr_auc_high")]) - middle
        )
        axes.errorbar(
            middle, range(len(names))[::-1], xerr=spread, fmt="o", color=BLUE, markersize=7,
            markeredgecolor="white", elinewidth=1.4,
        )  # fmt: skip
        axes.set_xlim(0, 1)
        style(axes, f"{condition.capitalize()} sensor", "precision-recall AUC, 95 % interval", "")
    panels[0].set_yticks(range(len(names))[::-1], labels=names)
    save(figure, output)


def timelines(rows: Rows, output: Path) -> None:
    """Detector scores over truth, one panel per example episode."""
    names = list(dict.fromkeys(r["episode"] for r in rows))
    figure, panels = plt.subplots(len(names), 1, figsize=(9.2, 2.1 * len(names)), sharex=True)
    for axes, episode in zip(panels, names, strict=True):
        chosen = _pick(rows, episode=episode)
        for name, colour, _ in SHOWN:
            part = _pick(chosen, detector=name)
            axes.plot(
                _numbers(part, "time_s"), _numbers(part, "score_over_threshold"), color=colour,
                linewidth=1.3, label=name,
            )  # fmt: skip
        part = _pick(chosen, detector=SHOWN[0][0])
        time = np.array(_numbers(part, "time_s"))
        near = np.array([r["near_limit"] == "True" for r in part])
        axes.fill_between(
            time, 0, 1.6, where=near.tolist(), color=GRID, linewidth=0,
            label="truth: over 80 % of the limit",
        )  # fmt: skip
        gross = float(part[0]["gross_s"])
        if np.isfinite(gross):
            axes.axvline(gross, color=INK, linewidth=1.4, label="truth: gross slip")
        axes.axhline(1, color=MUTED, linewidth=1, linestyle=DASHED)
        axes.set_ylim(0, 1.6)
        style(axes, f"{part[0]['loading']}, {part[0]['shape']} ({episode})", "", "")
    panels[0].set_xlim(0.65, None)
    panels[-1].set_xlabel("time (s)", color=MUTED, fontsize=9)
    handles: dict[str, Artist] = {}
    for axes in panels:
        for handle, label in zip(*axes.get_legend_handles_labels(), strict=True):
            handles.setdefault(label, handle)
    figure.supylabel("score / strict threshold", fontsize=9, color=MUTED)
    figure.legend(
        list(handles.values()),
        list(handles),
        loc="lower center",
        ncols=5,
        frameon=False,
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(output, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(figure)


def events(rows: Rows, output: Path) -> None:
    """How long before gross slip its precursors appear, from privileged truth."""
    figure, axes = plt.subplots(figsize=(7.4, 3.6))
    slips = [r for r in rows if r["gross"] == "True"]
    for name, colour, text in (
        ("partial_to_gross_ms", BLUE, "first taxel has slipped"),
        ("advanced_to_gross_ms", AQUA, "half of the taxels have slipped"),
        ("near_limit_to_gross_ms", ORANGE, "80 % of the friction limit used"),
    ):
        time = np.sort([max(1.0, v) for v in _numbers(slips, name) if np.isfinite(v)])[::-1]
        axes.step(
            time, np.arange(1, time.size + 1) / len(slips), where="post", color=colour,
            linewidth=2, label=text,
        )  # fmt: skip
    axes.axvline(50, color=MUTED, linewidth=1, linestyle=DASHED)
    axes.set_xscale("log")
    axes.set_xticks([1, 10, 50, 100, 1000], labels=["1", "10", "50", "100", "1000"])
    axes.minorticks_off()
    axes.invert_xaxis()
    axes.set_ylim(0, 1)
    style(axes, "Share of gross slips announced by then", "time before gross slip (ms)", "")
    legend(axes, loc="lower right")
    save(figure, output)


def run(results: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    validation = read(results / "detector_validation.csv")
    diagnosis(read(results / "diagnosis_contact.csv"), output / "slip_diagnosis.png")
    filters(
        read(results / "filters.csv"),
        read(results / "filter_example.csv"),
        output / "signal_filters.png",
    )
    events(read(results / "label_checks.csv"), output / "slip_precursors.png")
    curves(read(results / "detector_curves.csv"), validation, output / "detector_curves.png")
    performance(
        validation, read(results / "detector_by_shape.csv"), output / "detector_performance.png"
    )
    confusion(validation, output / "detector_confusion.png")
    margins(
        read(results / "detector_leads.csv"),
        read(results / "detector_margins.csv"),
        output / "warning_times.png",
    )
    sensors(read(results / "detector_conditions.csv"), output / "detector_sensors.png")
    shifts(read(results / "detector_shifts.csv"), output / "detector_shifts.png")
    ablation(validation, output / "detector_ablation.png")
    timelines(read(results / "detector_timelines.csv"), output / "detector_timelines.png")
