"""Detectors of Phase 04A, unchanged, on objects that turn; and detectors that look for it.

Rules: docs/rotational_slip_analysis.md, fixed before the dataset was recorded. The new
detectors are designed on the training and tuning sets of both phases, by the rules of
Phase 04A, and scored once on the new validation set.
"""

from __future__ import annotations

import dataclasses
import itertools
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.detection.detectors import (
    DetectorDesign,
    Index,
    Scorer,
    SlipDetector,
)
from tactile_intelligence.detection.evaluation import Truth, interval, resample_weights
from tactile_intelligence.detection.features import (
    AGGREGATE,
    CELL,
    NORMAL_ONLY,
    ROTATIONAL,
)
from tactile_intelligence.detection.filters import FILTERS
from tactile_intelligence.experiments.batch import default_workers, parallel_map
from tactile_intelligence.experiments.slip_scenarios import SlipSet
from tactile_intelligence.experiments.turn_dataset import load_turn
from tactile_intelligence.experiments.turn_scenarios import Turning, TurnSet
from tactile_intelligence.interfaces import (
    FingertipForce,
    FloatArray,
    Observation,
    TactileFrame,
    TactileSource,
)
from tactile_intelligence.studies import slip_recording, turn_recording
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.slip_detection import (
    DISTRIBUTED,
    PENALTIES,
    POINTS,
    SHAPES,
    Scored,
    _bootstrap_task,
    _slim,
    design,
    evaluate_scores,
    event_rates,
    load_designs,
    report_row,
    save_designs,
    scores_of,
    train_logistic,
)
from tactile_intelligence.studies.slip_features import FeatureSet, compute, sensor_positions

DESIGN_CONDITIONS = ("ideal", "moderate")
OTHER_CONDITIONS = ("low", "high", "noise", "dropout 5 %", "6 dead taxels", "combined")
OLD = ("D1 force ratio", "D2 ratio rate", "D3 distribution", "D4 distribution and rate")
INPUTS: dict[str, tuple[str, ...]] = {
    "D5 redesigned": DISTRIBUTED,
    "R2 rotational": (*DISTRIBUTED, *ROTATIONAL, *CELL),
    "forces only": AGGREGATE,
    "forces and moment": (*AGGREGATE, *CELL),
    "control: normal force": NORMAL_ONLY,
}
NEW = ("R1 mobilised friction", *INPUTS)
PRIMARY, BASELINE = "R2 rotational", "forces and moment"
# What ends the grasp: gross slip as in Phase 04A, or the first of gross slip and failure.
TARGETS = ("gross slip", "loss of hold")
GROUPS = {
    "held still": (Turning.CENTRED, Turning.OFF_CENTRE),
    "turned while lifting": (Turning.OFF_CENTRE_WEAK,),
    "moment": (Turning.SLOW, Turning.SUDDEN, Turning.SHORT, Turning.CYCLIC),
    "moment and shear": (Turning.COMBINED,),
    "shear": (Turning.SHEAR,),
}


def variants(name: str, train: FeatureSet) -> list[tuple[str, Scorer]]:
    if name == "R1 mobilised friction":
        return [("mobilised", Index("mobilised"))]
    return [(f"penalty {p:g}", train_logistic(train, INPUTS[name], p)) for p in PENALTIES]


def joined(first: FeatureSet, second: FeatureSet) -> FeatureSet:
    if first.first_s != second.first_s or first.features.shape[1] != second.features.shape[1]:
        raise ValueError("both sets must share the sequence")
    return FeatureSet(
        np.concatenate([first.features, second.features]),
        [*first.truths, *second.truths],
        [*first.names, *second.names],
        [*first.shapes, *second.shapes],
        [*first.loadings, *second.loadings],
        np.concatenate([first.frictions, second.frictions]),
        np.concatenate([first.displacement_m, second.displacement_m]),
        first.first_s,
    )


def loss_of_hold(truth: Truth) -> Truth:
    """The same episode, ended by whatever comes first: gross slip, 1 mm or 0.05 rad."""
    times = [t for t in (truth.gross_s, truth.failure_s) if np.isfinite(t)]
    if not times:
        return truth
    first = min(times)
    entered = [a for a, b in truth.near_limit if a <= first <= b + 0.05]
    near = min(entered[-1], first) if entered else first
    return dataclasses.replace(
        truth, gross_s=first, near_limit_s=near, until_s=max(first, truth.start_s)
    )


def for_target(data: FeatureSet, target: str) -> FeatureSet:
    if target == "gross slip":
        return data
    return dataclasses.replace(data, truths=[loss_of_hold(t) for t in data.truths])


def _mobilised_reference(data: FeatureSet, which: TurnSet, directory: Path) -> FloatArray:
    """Reference: the true mobilised friction, which no sensor reports."""
    start = round(data.first_s / 0.002)
    episodes = [load_turn(directory / which / f"{name}.npz") for name in data.names]
    return np.stack([e.utilisation[start:] for e in episodes]).astype(np.float64)


def make_designs(
    output: Path, turned: Path, slipped: Path, workers: int | None
) -> dict[tuple[str, str], dict[str, DetectorDesign]]:
    every = list(FILTERS)
    designs: dict[tuple[str, str], dict[str, DetectorDesign]] = {}
    chosen: list[Row] = []
    # One sensor condition after the other, to keep the memory small.
    for condition in DESIGN_CONDITIONS:
        old = compute(
            [(s, condition, every) for s in (SlipSet.TRAIN, SlipSet.TUNE)],
            slipped,
            workers,
            rotational=True,
        )
        new = compute(
            [(s, condition, every) for s in (TurnSet.TRAIN, TurnSet.TUNE)],
            turned,
            workers,
            rotational=True,
        )
        pairs = {
            name: (
                joined(old[SlipSet.TRAIN, condition, name], new[TurnSet.TRAIN, condition, name]),
                joined(old[SlipSet.TUNE, condition, name], new[TurnSet.TUNE, condition, name]),
            )
            for name in every
        }
        with ThreadPoolExecutor(workers or default_workers()) as threads:
            made = list(threads.map(lambda n, p=pairs: design((n, p), variants), NEW))
        for name, (found, trials, met) in zip(NEW, made, strict=True):
            designs[condition, name] = found
            best = max(trials, key=lambda t: t["tune_ap"])
            chosen.append(
                {
                    "condition": condition,
                    **best,
                    **{f"threshold_{p}": found[p].threshold for p in POINTS},
                    **{f"meets_limit_{p}": met[p] for p in POINTS},
                }
            )
    write_csv(output / "turn_detector_designs.csv", chosen)
    save_designs(output / "turn_detector_designs.json", designs)
    return designs


def frozen_designs(path: Path) -> dict[tuple[str, str], dict[str, DetectorDesign]]:
    """The detectors of Phase 04A with their original constants and thresholds."""
    result: dict[tuple[str, str], dict[str, DetectorDesign]] = {}
    for condition in DESIGN_CONDITIONS:
        by_point = {p: load_designs(path, condition, p) for p in POINTS}
        for name in (*OLD, "D5 aggregate", "D5 all"):
            label = f"04A {name}"
            result[condition, label] = {p: by_point[p][name] for p in POINTS}
    return result


def run(
    output: Path,
    workers: int | None = None,
    turned: Path = turn_recording.RECORDINGS,
    slipped: Path = slip_recording.RECORDINGS,
    old_designs: Path = Path("results/phase_04/detector_designs.json"),
) -> None:
    designs = {
        **frozen_designs(old_designs),
        **make_designs(output, turned, slipped, workers),
    }
    filters = {
        c: sorted({d["strict"].filter_name for (k, _), d in designs.items() if k == c})
        for c in DESIGN_CONDITIONS
    }
    requests = [
        (which, c, filters[c]) for which in (TurnSet.VALIDATE, TurnSet.FLATTER) for c in filters
    ]
    requests += [(TurnSet.VALIDATE, c, filters["moderate"]) for c in OTHER_CONDITIONS]
    data = compute(requests, turned, workers, rotational=True)
    evaluate(output, designs, data, turned, workers)
    write_csv(
        output / "turn_detector_timing.csv", [timing(designs["moderate", PRIMARY]["strict"])]
    )


def evaluate(
    output: Path,
    designs: dict[tuple[str, str], dict[str, DetectorDesign]],
    data: dict[tuple[TurnSet, str, str], FeatureSet],
    turned: Path,
    workers: int | None,
) -> None:
    rows: list[Row] = []
    parts: list[Row] = []
    kept: dict[tuple[str, str, str, str], Scored] = {}
    boots: list[tuple[str, FloatArray, FeatureSet]] = []
    names = sorted({n for _, n in designs}, key=lambda n: (not n.startswith("04A"), n))
    sets = (TurnSet.VALIDATE, TurnSet.FLATTER)
    for which, condition, name in itertools.product(sets, DESIGN_CONDITIONS, names):
        made = designs[condition, name]
        part = data[which, condition, made["strict"].filter_name]
        scores = scores_of(made["strict"].scorer, part)
        limits = {p: made[p].threshold for p in POINTS}
        rows += _rows(which, condition, name, scores, part, limits, kept)
        if which is TurnSet.VALIDATE and condition == "moderate":
            boots.append((name, scores, _slim(part)))
            parts += _by_part(name, scores, part, limits["strict"])
    for which in sets:
        part = data[which, "ideal", designs["ideal", PRIMARY]["strict"].filter_name]
        true = _mobilised_reference(part, which, turned)
        label = "reference: true mobilised friction"
        rows += _rows(which, "privileged", label, true, part, {"strict": 0.8}, {})
    for condition, name in itertools.product(OTHER_CONDITIONS, names):
        made = designs["moderate", name]
        part = data[TurnSet.VALIDATE, condition, made["strict"].filter_name]
        scores = scores_of(made["strict"].scorer, part)
        limits = {"strict": made["strict"].threshold}
        rows += _rows(TurnSet.VALIDATE, condition, name, scores, part, limits, {})
    write_csv(output / "turn_detection.csv", rows)
    write_csv(output / "turn_detection_parts.csv", parts)
    areas = dict(
        zip(
            [name for name, *_ in boots],
            parallel_map(_bootstrap_task, [(s, d) for _, s, d in boots], workers),
            strict=True,
        )
    )
    compared = _comparison(kept, areas)
    write_csv(output / "turn_detection_comparison.csv", compared)
    write_summary(output / "turn_detection_summary.json", _verdict(rows, parts))


def _rows(
    which: TurnSet,
    condition: str,
    name: str,
    scores: FloatArray,
    part: FeatureSet,
    limits: dict[str, float],
    kept: dict[tuple[str, str, str, str], Scored],
) -> list[Row]:
    rows: list[Row] = []
    for target, (point, threshold) in itertools.product(TARGETS, limits.items()):
        aimed = for_target(part, target)
        scored = evaluate_scores(scores, aimed, threshold)
        if which is TurnSet.VALIDATE and condition == "moderate" and point == "strict":
            kept[name, target, condition, point] = scored
        rows.append(
            {
                "set": which,
                "condition": condition,
                "detector": name,
                "target": target,
                "point": point,
                **report_row(scored),
            }
        )
    return rows


def _by_part(name: str, scores: FloatArray, part: FeatureSet, threshold: float) -> list[Row]:
    """Moderate errors, strict threshold: by shape and by kind of loading."""
    choices: dict[tuple[str, str], list[int]] = {
        ("shape", shape): [i for i, s in enumerate(part.shapes) if s == shape] for shape in SHAPES
    }
    choices |= {
        ("loading", group): [i for i, k in enumerate(part.loadings) if k in kinds]
        for group, kinds in GROUPS.items()
    }
    rows: list[Row] = []
    for (kind, value), keep in choices.items():
        for target in TARGETS:
            aimed = for_target(part.only(keep), target)
            scored = evaluate_scores(scores[keep], aimed, threshold)
            rates = event_rates(scored)
            rows.append(
                {
                    "detector": name,
                    "by": kind,
                    "part": value,
                    "target": target,
                    "events": sum(t.slips for t in aimed.truths),
                    "warnable": sum(t.warnable for t in aimed.truths),
                    "pr_auc": scored.samples["pr_auc"],
                    **{k: float(v[0]) for k, v in rates.items()},
                }
            )
    return rows


def _comparison(
    kept: dict[tuple[str, str, str, str], Scored],
    areas: dict[str, tuple[FloatArray, FloatArray]],
) -> list[Row]:
    """Paired differences with moderate errors at the strict threshold. The first is primary."""
    pairs = [
        (PRIMARY, BASELINE),
        (PRIMARY, "D5 redesigned"),
        (PRIMARY, "04A D5 all"),
        ("D5 redesigned", "04A D5 all"),
        ("R1 mobilised friction", BASELINE),
        (BASELINE, "forces only"),
    ]
    rows: list[Row] = []
    for (name, against), target in itertools.product(pairs, TARGETS):
        one, other = (kept[n, target, "moderate", "strict"] for n in (name, against))
        weights = resample_weights(len(one.truths))
        a, b = event_rates(one, weights), event_rates(other, weights)
        row: dict[str, Any] = {
            "detector": name,
            "against": against,
            "target": target,
            "primary": (name, against, target) == (PRIMARY, BASELINE, "gross slip"),
            "pr_auc": one.samples["pr_auc"] - other.samples["pr_auc"],
        }
        spread = areas[name][1] - areas[against][1]
        low, high = interval(spread) if target == "gross slip" else (np.nan, np.nan)
        row |= {"pr_auc_low": low, "pr_auc_high": high}
        for measure in ("in_time", "in_time_warnable", "false_per_min"):
            value = event_rates(one)[measure][0] - event_rates(other)[measure][0]
            low, high = interval(a[measure] - b[measure])
            row |= {measure: float(value), f"{measure}_low": low, f"{measure}_high": high}
        rows.append(row)
    return rows


def _verdict(rows: list[Row], parts: list[Row]) -> dict[str, Any]:
    """The criterion of Phase 04A, on the new validation set."""
    candidates = {}
    for row in rows:
        if (row["set"], row["condition"], row["point"], row["target"]) != (
            TurnSet.VALIDATE,
            "moderate",
            "strict",
            "gross slip",
        ):
            continue
        shapes = {
            p["part"]: p["in_time_warnable"]
            for p in parts
            if p["detector"] == row["detector"]
            and p["by"] == "shape"
            and p["target"] == "gross slip"
        }
        candidates[row["detector"]] = {
            "in_time_warnable": row["in_time_warnable"],
            "false_per_min": row["false_per_min"],
            "worst_shape": min(shapes.values()),
            "passes": bool(
                row["in_time_warnable"] >= 0.8
                and row["false_per_min"] <= 2
                and min(shapes.values()) >= 0.6
            ),
        }
    return {
        "criterion": "80 % of warnable events in time, 2 false alarms per minute, 60 % per shape",
        "detectors": candidates,
        "any_passes": any(c["passes"] for c in candidates.values()),
    }


def timing(made: DetectorDesign, steps: int = 1500) -> Row:
    """Computing time of the online detector for one gripper."""
    rng = np.random.default_rng(0)
    places = sensor_positions()
    values = np.abs(rng.normal(0.2, 0.05, (steps, 2, len(places), 3)))
    detector = SlipDetector(made)
    spent = []
    for step in range(steps):
        left, right = (
            TactileFrame(
                time_s=0.002 * step,
                source=TactileSource.TAXEL_ARRAY,
                positions_m=places,
                element_area_m2=6.25e-6,
                normal_n=values[step, finger, :, 0],
                shear_n=values[step, finger, :, 1:],
                valid=np.ones(len(places), dtype=np.bool_),
            )
            for finger in range(2)
        )
        nothing = FingertipForce(0.0, (0.0, 0.0))
        observation = Observation(0.002 * step, 0.05, 0.0, nothing, nothing, (left, right))
        begin = time.perf_counter()
        detector.update(observation, unloaded=step < 50, carrying=step >= 100)
        if step >= 100:
            spent.append(1e3 * (time.perf_counter() - begin))
    return {
        "detector": PRIMARY,
        "median_ms": float(np.median(spent)),
        "p99_ms": float(np.quantile(spent, 0.99)),
        "period_ms": 2.0,
    }
