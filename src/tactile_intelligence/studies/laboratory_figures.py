"""Phase 02 report figures, drawn from the committed study results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tactile_intelligence.analysis.partial_slip import winkler_slip_fraction
from tactile_intelligence.studies.figures import (
    AQUA,
    BLUE,
    INK,
    MUTED,
    ORANGE,
    Rows,
    legend,
    read,
    save,
    style,
)

FAMILY_LABELS = {
    "pooled": "pooled (primary)",
    "static": "static hold",
    "transport": "transport, smooth",
    "profile": "transport, abrupt",
    "orientation": "tilted",
    "off_centre": "off-centre grasp",
    "disturbance": "external pull",
    "combined": "combined",
}


def arm_limits(rows: Rows, path: Path) -> None:
    """Measured friction limit over prediction, one row per study."""
    figure, axes = plt.subplots(figsize=(6.8, 3.4))
    studies = list(dict.fromkeys(r["study"] for r in rows))[::-1]
    for height, study in enumerate(studies):
        chosen = [r for r in rows if r["study"] == study]
        spread = np.linspace(-0.22, 0.22, len(chosen)) if len(chosen) > 1 else [0.0]
        for row, shift in zip(chosen, spread, strict=True):
            measured = float(row["measured_over_predicted"])
            axes.scatter(
                measured, height + shift, s=34, color=BLUE, edgecolors="white", linewidths=0.8,
                zorder=3, label="measured" if height == 0 and shift == spread[0] else None,
            )  # fmt: skip
            if row["expected_ratio_for_1mm"]:
                axes.scatter(
                    float(row["expected_ratio_for_1mm"]), height + shift, s=26, marker="|",
                    color=INK, zorder=4,
                    label="rigid block slipping 1 mm" if row is rows[0] else None,
                )  # fmt: skip
    axes.axvline(1, color=MUTED, linewidth=1)
    axes.set_yticks(range(len(studies)), labels=studies)
    axes.set_xlim(0.8, 1.12)
    style(axes, "Friction limit on the arm against prediction", "measured / predicted force", "")
    legend(axes, loc="lower right")
    save(figure, path)


def benchmark(comparison: Rows, path: Path) -> None:
    """Objects kept by each controller, with 95 % Wilson intervals."""
    figure, axes = plt.subplots(figsize=(6.8, 4.0))
    for index, row in enumerate(comparison[::-1]):
        for name, colour, marker, shift in (("c0", ORANGE, "o", 0.14), ("c1", BLUE, "s", -0.14)):
            share = 100 * int(row[f"{name}_kept"]) / int(row["pairs"])
            low, high = (100 * float(row[f"{name}_{end}"]) for end in ("low", "high"))
            axes.plot([low, high], [index + shift] * 2, color=colour, linewidth=2)
            target = f"{name.upper()} at {float(row[f'{name}_target_n']):g} N"
            axes.scatter(
                share, index + shift, s=42, color=colour, marker=marker, edgecolors="white",
                linewidths=0.8, zorder=3, label=target if index == 0 else None,
            )  # fmt: skip
    labels = [f"{FAMILY_LABELS[r['scenarios']]}, n = {r['pairs']}" for r in comparison[::-1]]
    axes.set_yticks(range(len(labels)), labels=labels)
    axes.set_xlim(right=101)
    style(axes, "Objects kept in place (95 % intervals)", "scenarios (%)", "")
    legend(axes, loc="center left")
    save(figure, path)


def success_by_force(rows: Rows, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(6.4, 3.4))
    target = [float(r["c0_target_n"]) for r in rows]
    for name, colour, marker, shift in (("c0", ORANGE, "o", -0.25), ("c1", BLUE, "s", 0.25)):
        share = [100 * int(r[f"{name}_kept"]) / int(r["pairs"]) for r in rows]
        low = [100 * float(r[f"{name}_low"]) for r in rows]
        high = [100 * float(r[f"{name}_high"]) for r in rows]
        x = [t + shift for t in target]
        axes.vlines(x, low, high, color=colour, linewidth=1.5)
        axes.plot(
            x, share, color=colour, linewidth=2, marker=marker, markersize=7,
            markeredgecolor="white", label=name.upper(),
        )  # fmt: skip
    axes.set_ylim(0, 104)
    style(
        axes, "Combined scenarios kept in place, by grip target", "target (N per finger)",
        "scenarios (%)",
    )  # fmt: skip
    legend(axes, loc="lower right")
    save(figure, path)


def slip_models(rows: Rows, path: Path) -> None:
    """Share of sliding contacts, and motion, of three pads under a rising load."""
    figure, (share, motion) = plt.subplots(1, 2, figsize=(8.2, 3.4))
    load = np.linspace(0, 1, 200)
    theory = [winkler_slip_fraction(q) for q in load]
    share.plot(
        load, theory, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), label="theory (springs)"
    )
    for model, label, colour in (
        ("64 rigid elements, curved", "64 rigid elements", ORANGE),
        ("8x8 taxels", "8x8 taxels on springs", BLUE),
        ("flex slab, 1 MPa", "flex slab, 1 MPa", AQUA),
    ):
        chosen = [r for r in rows if r["model"] == model and float(r["load"]) <= 1.0]
        x = [float(r["load"]) for r in chosen]
        share.plot(x, [float(r["sliding"]) for r in chosen], color=colour, label=label)
        motion.plot(x, [float(r["shift_mm"]) for r in chosen], color=colour, label=label)
    axis = "tangential load / friction limit"
    style(share, "Share of contacts at their friction limit", axis, "")
    style(motion, "Object displacement (mm)", axis, "")
    legend(share, loc="upper left")
    save(figure, path)


def run(results: Path, output: Path) -> None:
    arm_limits(read(results / "arm_friction_limit.csv"), output / "arm_friction_limit.png")
    benchmark(read(results / "arm_benchmark_comparison.csv"), output / "arm_benchmark.png")
    success_by_force(read(results / "arm_success_by_force.csv"), output / "arm_success.png")
    slip_models(read(results / "incipient_slip_curves.csv"), output / "incipient_slip.png")
