"""The brush contact patch against closed-form results for independent springs."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from tactile_intelligence.analysis.partial_slip import (
    BrushPatch,
    winkler_contact,
    winkler_shift,
    winkler_slip_fraction,
)
from tactile_intelligence.studies.output import Row, write_csv, write_summary

WIDTH_M, CURVATURE_M, FRICTION, NORMAL_N = 0.02, 0.04, 0.5, 10.0
KN, KS = 1.6e8, 1.6e8
GRIDS = (4, 8, 16, 40, 80)
UNLOAD_FROM = 0.8


def patch(elements: int, friction: float = FRICTION) -> BrushPatch:
    cell = (WIDTH_M / elements) ** 2
    return BrushPatch(elements, WIDTH_M, CURVATURE_M, KN * cell, friction, KS * cell)


def compare(elements: int) -> tuple[Row, list[Row]]:
    radius, peak = winkler_contact(NORMAL_N, CURVATURE_M, KN)
    cell = (WIDTH_M / elements) ** 2
    limit = FRICTION * NORMAL_N
    full = winkler_shift(1.0, FRICTION, peak, KS)

    brush = patch(elements)
    loads = np.linspace(0.01, 0.99, 99)
    shares, shifts = [], []
    begin = time.perf_counter()
    for load in loads:
        brush.update(NORMAL_N, np.array([load * limit, 0.0]))
        shares.append(brush.slip_fraction)
        shifts.append(brush.shift[0])
    cost = (time.perf_counter() - begin) / loads.size
    theory = np.array([winkler_slip_fraction(q) for q in loads])
    expected = np.array([winkler_shift(q, FRICTION, peak, KS) for q in loads])
    pressure = brush.normal_n.max() / cell
    curve: list[Row] = [
        {
            "elements": elements,
            "load": float(q),
            "sliding_share": s,
            "theory_share": float(t),
            "shift_um": float(u) * 1e6,
            "theory_shift_um": float(e) * 1e6,
        }
        for q, s, t, u, e in zip(loads, shares, theory, shifts, expected, strict=True)
    ]

    left = full * (winkler_slip_fraction(UNLOAD_FROM) - 2 * winkler_slip_fraction(UNLOAD_FROM / 2))

    low, high = 0.5, 1.5
    moment = 8 / 15 * limit * radius
    for _ in range(12):
        middle = 0.5 * (low + high)
        holds = patch(elements).update(NORMAL_N, np.zeros(2), torsion_n_m=middle * moment)
        low, high = (middle, high) if holds else (low, middle)

    brush = patch(elements)
    centre = (0.0015, -0.001)
    brush.update(NORMAL_N, np.zeros(2), centre_m=centre)
    return {
        "elements": elements,
        "share_mean_error": float(np.abs(np.array(shares) - theory).mean()),
        "shift_rms_error": float(np.sqrt(np.mean((np.array(shifts) - expected) ** 2))) / full,
        "peak_pressure_ratio": float(pressure / peak),
        "residual_shift_ratio": residual_ratio(elements, left),
        "torsion_limit_ratio": 0.5 * (low + high),
        "centre_error_um": float(np.linalg.norm(brush.centre_m - centre)) * 1e6,
        "force_balance_error_n": float(abs(brush.normal_n.sum() - NORMAL_N)),
        "update_us": cost * 1e6,
    }, curve


def residual_ratio(elements: int, expected_m: float) -> float:
    """Shift left after loading to 80 % and back, over theory."""
    brush = patch(elements)
    for load in (0.0, UNLOAD_FROM, 0.0):
        brush.update(NORMAL_N, np.array([load * FRICTION * NORMAL_N, 0.0]))
    return float(brush.shift[0]) / expected_m


def run(output: Path, workers: int | None = None) -> None:
    results = [compare(n) for n in GRIDS]
    write_csv(output / "brush_validation.csv", [metrics for metrics, _ in results])
    write_csv(output / "brush_curves.csv", [row for _, curve in results for row in curve])
    finest = results[-1][0]
    write_summary(
        output / "brush_validation_summary.json",
        {k: v for k, v in finest.items() if k != "update_us"},
    )
