"""Design the slip detectors on the training and tuning sets and score them on validation.

Follows docs/detector_evaluation_protocol.md. The recordings come from ``slip-recording``.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.detection.detectors import (
    DetectorDesign,
    ForceRatio,
    Index,
    Logistic,
    RatioRate,
    Scorer,
    ShearDistribution,
    fit_logistic,
)
from tactile_intelligence.detection.evaluation import (
    EpisodeScore,
    EventClass,
    RankedSamples,
    Truth,
    alarm_starts,
    choose_threshold,
    collect_samples,
    interval,
    resample_weights,
    sample_rates,
    score_alarms,
)
from tactile_intelligence.detection.features import (
    AGGREGATE,
    NORMAL_ONLY,
    SPATIAL,
    SPATIOTEMPORAL,
)
from tactile_intelligence.detection.filters import FILTERS
from tactile_intelligence.experiments.batch import default_workers, parallel_map
from tactile_intelligence.experiments.slip_scenarios import SlipSet
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.slip_features import CONDITIONS, FeatureSet, compute
from tactile_intelligence.studies.slip_recording import RECORDINGS

DESIGN_CONDITIONS = ("ideal", "moderate")
PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1)
LEADS_S = (0.02, 0.05, 0.1)
SHAPES = ("cuboid", "cylinder", "sphere")
REQUIRED_LEADS_MS = (0, 20, 50, 100, 200, 300)
# Shown as examples: the first validation episode of each kind, whatever it looks like.
EXAMPLES = (
    ("overload", "cuboid"),
    ("overload", "sphere"),
    ("step", "cylinder"),
    ("marginal", "sphere"),
)
SHIFTS = [s for s in SlipSet if s.startswith("shift-")]

DISTRIBUTED = (*AGGREGATE, *SPATIAL, *SPATIOTEMPORAL)
# Inputs of the statistical detector. Everything but the first two is an ablation.
LOGISTIC_INPUTS: dict[str, tuple[str, ...]] = {
    "D5 all": DISTRIBUTED,
    "D5 aggregate": AGGREGATE,
    "D5 spatial": SPATIAL,
    "D5 without limit use": tuple(n for n in DISTRIBUTED if not n.startswith("limit_use")),
    "D5 without rates": ("ratio", *SPATIAL),
    "control: normal force": NORMAL_ONLY,
}
SIMPLE: dict[str, list[Scorer]] = {
    "D1 force ratio": [ForceRatio()],
    "D2 ratio rate": [RatioRate()],
    "D3 distribution": [
        ShearDistribution("limit_use"),
        ShearDistribution("uniformity"),
        ShearDistribution("progress"),
    ],
    "D4 distribution and rate": [
        ShearDistribution(index, lead)
        for index in ("limit_use", "uniformity", "progress")
        for lead in LEADS_S
    ],
}
# "strict" is the operating point of the protocol. "risk" does not count alarms that were
# raised close to the true friction limit.
POINTS = ("strict", "risk")
DETECTORS = (*SIMPLE, *LOGISTIC_INPUTS)
MAIN = (*SIMPLE, "D5 aggregate", "D5 all")
Features = Mapping[tuple[SlipSet, str, str], FeatureSet]


@dataclass(frozen=True)
class Scored:
    """One detector on one feature set."""

    samples: dict[str, float]
    episodes: list[EpisodeScore]
    truths: list[Truth]


def average_precision(scores: FloatArray, data: FeatureSet, *, visible: bool = False) -> float:
    samples = collect_samples(scores, data.truths, data.first_s, visible_only=visible)
    return RankedSamples(samples).areas()[1]


def scores_of(scorer: Scorer, data: FeatureSet) -> FloatArray:
    return scorer.score(data.features.astype(np.float64))


def train_logistic(data: FeatureSet, names: Sequence[str], penalty: float) -> Scorer:
    """Fit on every fifth scored sample. All samples of an episode are on one side of a split."""
    shape = data.features.shape
    index = np.arange(shape[0] * shape[1], dtype=np.float64).reshape(shape[:2])
    samples = collect_samples(index, data.truths, data.first_s, every=5)
    chosen = data.features.reshape(-1, shape[2])[samples.score.astype(np.intp)]
    return fit_logistic(
        chosen.astype(np.float64), samples.positive.astype(np.float64), names, penalty
    )


def candidates(name: str, train: FeatureSet) -> list[tuple[str, Scorer]]:
    if name in SIMPLE:
        return [(_describe(s), s) for s in SIMPLE[name]]
    names = LOGISTIC_INPUTS[name]
    return [(f"penalty {p:g}", train_logistic(train, names, p)) for p in PENALTIES]


def _describe(scorer: Scorer) -> str:
    if isinstance(scorer, ShearDistribution):
        lead = f", lead {1000 * scorer.lead_s:.0f} ms" if scorer.lead_s else ""
        return f"{scorer.index}{lead}"
    return "-"


def design(
    task: tuple[str, dict[str, tuple[FeatureSet, FeatureSet]]],
    make: Callable[[str, FeatureSet], list[tuple[str, Scorer]]] = candidates,
) -> tuple[dict[str, DetectorDesign], list[Row], dict[str, bool]]:
    """Choose filter and constants by average precision, then the threshold by its rule.

    ``task`` holds the detector's name and (train, tune) features for every filter. ``make``
    returns the variants of a detector, fitted on the training set.
    """
    name, by_filter = task
    trials: list[Row] = []
    best: tuple[float, str, Scorer] | None = None
    for filter_name, (train, tune) in by_filter.items():
        for label, scorer in make(name, train):
            value = average_precision(scores_of(scorer, tune), tune)
            trials.append(
                {"detector": name, "filter": filter_name, "constants": label, "tune_ap": value}
            )
            if best is None or value > best[0]:
                best = value, filter_name, scorer
    assert best is not None
    _, filter_name, scorer = best
    tune = by_filter[filter_name][1]
    scores = scores_of(scorer, tune)
    made, met = {}, {}
    for point in POINTS:
        threshold, met[point] = choose_threshold(
            scores, tune.truths, tune.first_s, unjustified=point == "risk"
        )
        made[point] = DetectorDesign(scorer, filter_name, threshold)
    return made, trials, met


def evaluate_scores(scores: FloatArray, data: FeatureSet, threshold: float) -> Scored:
    samples = collect_samples(scores, data.truths, data.first_s)
    auroc, ap = RankedSamples(samples).areas()
    visible = RankedSamples(
        collect_samples(scores, data.truths, data.first_s, visible_only=True)
    ).areas()
    [starts] = alarm_starts(scores, np.array([threshold]), data.first_s)
    return Scored(
        {
            "auroc": auroc,
            "pr_auc": ap,
            "auroc_visible": visible[0],
            "pr_auc_visible": visible[1],
            **sample_rates(samples, threshold),
        },
        [score_alarms(s, t) for s, t in zip(starts, data.truths, strict=True)],
        data.truths,
    )


def _event_columns(scored: Scored) -> dict[str, FloatArray]:
    """Per-episode contributions, so that any resample is a weighted sum."""
    episodes, truths = scored.episodes, scored.truths
    slips = np.array([t.slips for t in truths], dtype=np.float64)
    warnable = np.array([t.warnable for t in truths], dtype=np.float64)

    def of(*kinds: EventClass) -> FloatArray:
        return np.array([e.event in kinds for e in episodes], dtype=np.float64)

    in_time, late, after = of(EventClass.IN_TIME), of(EventClass.LATE), of(EventClass.AFTER)
    return {
        "events": slips,
        "warnable": warnable,
        "in_time": in_time,
        "in_time_warnable": in_time * warnable,
        "before_onset": in_time + late,
        "detected": in_time + late + after,
        "unjustified": np.array([e.unjustified for e in episodes], dtype=np.float64),
        "false": np.array([len(e.false_alarms) for e in episodes], dtype=np.float64),
        "quiet_min": np.array([t.quiet_s for t in truths]) / 60,
        "quiet_episodes": 1 - slips,
        "alarmed_quiet": np.array(
            [float(not t.slips and bool(e.false_alarms)) for e, t in zip(episodes, truths)]  # noqa: B905
        ),
    }


_RATIOS = {
    "in_time": ("in_time", "events"),
    "in_time_warnable": ("in_time_warnable", "warnable"),
    "before_onset": ("before_onset", "events"),
    "detected": ("detected", "events"),
    "false_per_min": ("false", "quiet_min"),
    "unjustified_per_min": ("unjustified", "quiet_min"),
    "quiet_episodes_alarmed": ("alarmed_quiet", "quiet_episodes"),
}


def event_rates(scored: Scored, weights: FloatArray | None = None) -> dict[str, FloatArray]:
    """Event-level shares, one value per row of ``weights`` (resamples, episodes)."""
    columns = _event_columns(scored)
    w = np.ones((1, len(scored.truths))) if weights is None else weights
    sums = {name: w @ values for name, values in columns.items()}
    return {
        name: np.divide(sums[a], sums[b], out=np.full(len(w), np.nan), where=sums[b] > 0)
        for name, (a, b) in _RATIOS.items()
    }


def report_row(scored: Scored, resamples: int = 2000) -> dict[str, Any]:
    """Point estimates and episode-bootstrap intervals of the event-level results."""
    row: dict[str, Any] = dict(scored.samples)
    columns = _event_columns(scored)
    row["events"], row["warnable_events"] = (
        int(columns["events"].sum()),
        int(columns["warnable"].sum()),
    )
    weights = resample_weights(len(scored.truths), resamples)
    spread = event_rates(scored, weights)
    for name, value in event_rates(scored).items():
        low, high = interval(spread[name])
        row |= {name: float(value[0]), f"{name}_low": low, f"{name}_high": high}
    leads = np.array([e.lead_s for e in scored.episodes if np.isfinite(e.lead_s)])
    row["median_lead_ms"] = 1000 * float(np.median(leads)) if leads.size else float("nan")
    return row


def sample_intervals(
    scores: FloatArray, data: FeatureSet, resamples: int = 2000
) -> tuple[FloatArray, FloatArray]:
    """Bootstrap distributions of AUROC and average precision over episodes."""
    ranked = RankedSamples(collect_samples(scores, data.truths, data.first_s, every=5))
    weights = resample_weights(len(data.truths), resamples)
    areas = np.array([ranked.areas(w) for w in weights])
    return areas[:, 0], areas[:, 1]


def _design_task(
    task: tuple[str, str, dict[str, tuple[FeatureSet, FeatureSet]]],
) -> tuple[str, str, dict[str, DetectorDesign], list[Row], dict[str, bool]]:
    condition, name, by_filter = task
    return condition, name, *design((name, by_filter))


def _bootstrap_task(task: tuple[FloatArray, FeatureSet]) -> tuple[FloatArray, FloatArray]:
    return sample_intervals(*task)


def _slim(data: FeatureSet) -> FeatureSet:
    return dataclasses.replace(data, features=np.zeros((1, 1, 1), dtype=np.float32))


def _pairs(
    features: Features, condition: str, keep: Callable[[str], bool] = lambda _: True
) -> dict[str, tuple[FeatureSet, FeatureSet]]:
    def part(which: SlipSet, name: str) -> FeatureSet:
        data = features[which, condition, name]
        return data.only([i for i, s in enumerate(data.shapes) if keep(s)])

    return {n: (part(SlipSet.TRAIN, n), part(SlipSet.TUNE, n)) for n in FILTERS}


def run(output: Path, workers: int | None = None, recordings: Path = RECORDINGS) -> None:
    every_filter = list(FILTERS)
    design_sets = [
        (s, c, every_filter) for s in (SlipSet.TRAIN, SlipSet.TUNE) for c in DESIGN_CONDITIONS
    ]
    features = compute(design_sets, recordings, workers)

    tasks = [(c, n, _pairs(features, c)) for c in DESIGN_CONDITIONS for n in DETECTORS]
    designs: dict[tuple[str, str], dict[str, DetectorDesign]] = {}
    trials: list[Row] = []
    chosen: list[Row] = []
    with ThreadPoolExecutor(workers or default_workers()) as threads:
        # Threads, because the features are too large to copy to other processes.
        finished = list(threads.map(_design_task, tasks))
    for condition, name, made, tried, qualified in finished:
        designs[condition, name] = made
        trials += [{"condition": condition, **t} for t in tried]
        best = max(tried, key=lambda t: t["tune_ap"])
        chosen.append(
            {
                "condition": condition,
                **best,
                **{f"threshold_{p}": made[p].threshold for p in POINTS},
                **{f"meets_limit_{p}": qualified[p] for p in POINTS},
            }
        )
    write_csv(output / "detector_trials.csv", trials)
    write_csv(output / "detector_designs.csv", chosen)
    write_csv(
        output / "detector_weights.csv",
        [
            {"condition": c, "detector": n, "feature": f, "standardised_weight": w}
            for (c, n), d in designs.items()
            for scorer in [d["strict"].scorer]
            if isinstance(scorer, Logistic)
            for f, w in zip(scorer.names, scorer.weights, strict=True)
        ],
    )

    # Shape-specific and leave-one-shape-out designs, moderate errors only.
    keys = [
        (kind, shape, name)
        for kind in ("only", "without")
        for shape in SHAPES
        for name in ("D1 force ratio", "D3 distribution", "D5 aggregate", "D5 all")
    ]

    def adapted(key: tuple[str, str, str]) -> dict[str, DetectorDesign]:
        kind, shape, name = key
        pairs = _pairs(features, "moderate", lambda s: (s == shape) == (kind == "only"))
        return design((name, pairs))[0]

    with ThreadPoolExecutor(workers or default_workers()) as threads:
        transfer = dict(zip(keys, threads.map(adapted, keys), strict=True))

    used = {
        c: sorted({d["strict"].filter_name for (k, _), d in designs.items() if k == c})
        for c in DESIGN_CONDITIONS
    }
    moderate = sorted({*used["moderate"], *(d["strict"].filter_name for d in transfer.values())})
    requests: list[tuple[SlipSet, str, list[str]]] = [
        (SlipSet.VALIDATE, "ideal", sorted({*used["ideal"], *moderate})),
        *((SlipSet.VALIDATE, c, moderate) for c in CONDITIONS if c != "ideal"),
        *((s, "moderate", moderate) for s in SHIFTS),
        *((s, "ideal", used["ideal"]) for s in SHIFTS),
    ]
    data = compute(requests, recordings, workers)
    _validation(output, designs, data, workers)
    _conditions(output, designs, data)
    _generalisation(output, designs, transfer, data)
    save_designs(output / "detector_designs.json", designs)


def _validation(
    output: Path,
    designs: dict[tuple[str, str], dict[str, DetectorDesign]],
    data: Features,
    workers: int | None,
) -> None:
    rows: list[Row] = []
    leads: list[Row] = []
    curves: list[Row] = []
    by_shape: list[Row] = []
    scored_by: dict[tuple[str, str, str], Scored] = {}
    entries: list[tuple[str, str, FeatureSet, FloatArray, dict[str, float]]] = []
    for (condition, name), made in designs.items():
        part = data[SlipSet.VALIDATE, condition, made["strict"].filter_name]
        limits = {p: made[p].threshold for p in POINTS}
        entries.append((condition, name, part, scores_of(made["strict"].scorer, part), limits))
    for condition in DESIGN_CONDITIONS:
        entries.append(_privileged(designs, data, condition))
        entries.append(_known_friction(designs, data, condition))
    boots = parallel_map(_bootstrap_task, [(e[3], _slim(e[2])) for e in entries], workers)
    areas = {(c, n): b for (c, n, *_), b in zip(entries, boots, strict=True)}
    for condition, name, part, scores, limits in entries:
        roc, ap = (interval(a) for a in areas[condition, name])
        for point, threshold in limits.items():
            about = {"condition": condition, "detector": name, "point": point}
            scored = evaluate_scores(scores, part, threshold)
            scored_by[condition, name, point] = scored
            rows.append(
                {
                    **about,
                    **report_row(scored),
                    "auroc_low": roc[0],
                    "auroc_high": roc[1],
                    "pr_auc_low": ap[0],
                    "pr_auc_high": ap[1],
                }
            )
            for shape in SHAPES:
                keep = [i for i, s in enumerate(part.shapes) if s == shape]
                only = evaluate_scores(scores[keep], part.only(keep), threshold)
                by_shape.append({**about, "shape": shape, **report_row(only)})
            leads += _lead_rows(about, scored, part)
        curves += _curve_rows(condition, name, scores, part)
    write_csv(output / "detector_validation.csv", rows)
    write_csv(output / "detector_by_shape.csv", by_shape)
    write_csv(output / "detector_leads.csv", leads)
    write_csv(output / "detector_margins.csv", _margins(scored_by))
    write_csv(output / "detector_curves.csv", curves)
    write_csv(output / "detector_timelines.csv", _timelines(entries))
    _comparison(output, scored_by, areas)


def _margins(scored_by: dict[tuple[str, str, str], Scored]) -> list[Row]:
    """Share of events whose first warning leaves at least so much time before gross slip."""
    rows: list[Row] = []
    for (condition, name, point), scored in scored_by.items():
        lead = 1000 * np.array([e.lead_s for e in scored.episodes])
        events = np.array([t.slips for t in scored.truths], dtype=np.float64)
        warnable = np.array([t.warnable for t in scored.truths], dtype=np.float64)
        weights = resample_weights(len(events))
        for required in REQUIRED_LEADS_MS:
            # Leads are whole samples; the small term absorbs rounding.
            enough = np.nan_to_num(lead, nan=-np.inf) >= required - 1e-6
            low, high = interval(weights @ (enough * events) / (weights @ events))
            rows.append(
                {
                    "condition": condition,
                    "detector": name,
                    "point": point,
                    "required_ms": required,
                    "all_events": float((enough * events).sum() / events.sum()),
                    "all_events_low": low,
                    "all_events_high": high,
                    "warnable_events": float((enough * warnable).sum() / warnable.sum()),
                }
            )
    return rows


def _timelines(
    entries: list[tuple[str, str, FeatureSet, FloatArray, dict[str, float]]],
) -> list[Row]:
    """Scores over time as shares of the strict threshold, every 4 ms."""
    shown = ("D1 force ratio", "D3 distribution", "D5 aggregate", "D5 all")
    rows: list[Row] = []
    for condition, name, part, scores, limits in entries:
        if condition != "moderate" or name not in shown:
            continue
        for wanted in EXAMPLES:
            index = list(zip(part.loadings, part.shapes, strict=True)).index(wanted)
            truth = part.truths[index]
            for step in range(0, scores.shape[1], 2):
                time = part.first_s + 0.002 * step
                rows.append(
                    {
                        "episode": part.names[index],
                        "loading": wanted[0],
                        "shape": wanted[1],
                        "detector": name,
                        "time_s": time,
                        "score_over_threshold": float(scores[index, step] / limits["strict"]),
                        "risk_over_strict": limits.get("risk", np.nan) / limits["strict"],
                        "near_limit": truth.is_near_limit(time),
                        "gross_s": truth.gross_s,
                        "failure_s": truth.failure_s,
                    }
                )
    return rows


def _lead_rows(about: Row, scored: Scored, part: FeatureSet) -> list[Row]:
    return [
        {
            **about,
            "episode": part.names[index],
            "shape": part.shapes[index],
            "loading": part.loadings[index],
            "event": str(episode.event),
            "lead_ms": 1000 * episode.lead_s,
            "available_ms": 1000 * (truth.gross_s - truth.near_limit_s),
            "onset_to_failure_ms": 1000 * (truth.failure_s - truth.gross_s),
        }
        for index, (episode, truth) in enumerate(zip(scored.episodes, part.truths, strict=True))
        if episode.event is not None
    ]


def _privileged(
    designs: dict[tuple[str, str], dict[str, DetectorDesign]], data: Features, condition: str
) -> tuple[str, str, FeatureSet, FloatArray, dict[str, float]]:
    """D0: true motion of the object since the lift, alarm at half the failure criterion."""
    name = designs[condition, "D1 force ratio"]["strict"].filter_name
    part = data[SlipSet.VALIDATE, condition, name]
    return (
        condition,
        "D0 object motion",
        part,
        part.displacement_m.astype(np.float64),
        {"strict": 0.0005},
    )


def _known_friction(
    designs: dict[tuple[str, str], dict[str, DetectorDesign]], data: Features, condition: str
) -> tuple[str, str, FeatureSet, FloatArray, dict[str, float]]:
    """Reference: D1 if the true friction coefficient were known. Alarm at 80 % of the limit."""
    made = designs[condition, "D1 force ratio"]["strict"]
    part = data[SlipSet.VALIDATE, condition, made.filter_name]
    scores = scores_of(made.scorer, part) / part.frictions[:, None]
    return condition, "reference: known friction", part, scores, {"strict": 0.8}


def _curve_rows(condition: str, name: str, scores: FloatArray, part: FeatureSet) -> list[Row]:
    """ROC and precision-recall points, thinned to about 200."""
    ranked = RankedSamples(collect_samples(scores, part.truths, part.first_s))
    hits, false = ranked.curve()
    at = np.unique(np.searchsorted(hits + false, np.geomspace(1, hits[-1] + false[-1], 200)))
    at = at[at < hits.size]
    return [
        {
            "condition": condition,
            "detector": name,
            "recall": float(hits[i] / hits[-1]),
            "false_positive_rate": float(false[i] / false[-1]),
            "precision": float(hits[i] / (hits[i] + false[i])),
        }
        for i in at
    ]


def _comparison(
    output: Path,
    scored_by: dict[tuple[str, str, str], Scored],
    areas: dict[tuple[str, str], tuple[FloatArray, FloatArray]],
) -> None:
    """Paired differences to the aggregate-only detector, the same episodes in each resample."""
    rows: list[Row] = []
    others = [n for n in DETECTORS if n != "D5 aggregate"]
    for condition, point, name in itertools.product(DESIGN_CONDITIONS, POINTS, others):
        baseline = scored_by[condition, "D5 aggregate", point]
        scored = scored_by[condition, name, point]
        weights = resample_weights(len(baseline.truths))
        base, other = event_rates(baseline, weights), event_rates(scored, weights)
        row: dict[str, Any] = {
            "condition": condition,
            "point": point,
            "detector": name,
            "against": "D5 aggregate",
            "pr_auc": scored.samples["pr_auc"] - baseline.samples["pr_auc"],
        }
        row["pr_auc_low"], row["pr_auc_high"] = interval(
            areas[condition, name][1] - areas[condition, "D5 aggregate"][1]
        )
        for measure in ("in_time", "in_time_warnable", "false_per_min", "unjustified_per_min"):
            point_value = event_rates(scored)[measure][0] - event_rates(baseline)[measure][0]
            low, high = interval(other[measure] - base[measure])
            row |= {measure: float(point_value), f"{measure}_low": low, f"{measure}_high": high}
        rows.append(row)
    write_csv(output / "detector_comparison.csv", rows)


def _conditions(
    output: Path, designs: dict[tuple[str, str], dict[str, DetectorDesign]], data: Features
) -> None:
    """The detectors designed for moderate errors, unchanged, under every other sensor."""
    rows: list[Row] = []
    for condition, name, point in itertools.product(CONDITIONS, DETECTORS, POINTS):
        made = designs["moderate", name][point]
        part = data[SlipSet.VALIDATE, condition, made.filter_name]
        scored = evaluate_scores(scores_of(made.scorer, part), part, made.threshold)
        rows.append(
            {"condition": condition, "detector": name, "point": point, **report_row(scored)}
        )
    write_csv(output / "detector_conditions.csv", rows)


def _generalisation(
    output: Path,
    designs: dict[tuple[str, str], dict[str, DetectorDesign]],
    transfer: dict[tuple[str, str, str], dict[str, DetectorDesign]],
    data: Features,
) -> None:
    rows: list[Row] = []
    for condition, which, name, point in itertools.product(
        DESIGN_CONDITIONS, (SlipSet.VALIDATE, *SHIFTS), DETECTORS, POINTS
    ):
        made = designs[condition, name][point]
        part = data[which, condition, made.filter_name]
        scored = evaluate_scores(scores_of(made.scorer, part), part, made.threshold)
        rows.append(
            {
                "condition": condition,
                "set": which,
                "detector": name,
                "point": point,
                **report_row(scored),
            }
        )
    write_csv(output / "detector_shifts.csv", rows)

    rows = []
    names = ("D1 force ratio", "D3 distribution", "D5 aggregate", "D5 all")
    for shape, name, point in itertools.product(SHAPES, names, POINTS):
        for label, options in (
            ("all shapes", designs["moderate", name]),
            ("this shape only", transfer["only", shape, name]),
            ("the other shapes", transfer["without", shape, name]),
        ):
            made = options[point]
            part = data[SlipSet.VALIDATE, "moderate", made.filter_name]
            part = part.only([i for i, s in enumerate(part.shapes) if s == shape])
            scored = evaluate_scores(scores_of(made.scorer, part), part, made.threshold)
            rows.append(
                {
                    "tested_on": shape,
                    "designed_on": label,
                    "detector": name,
                    "point": point,
                    **report_row(scored),
                }
            )
    write_csv(output / "detector_geometry_transfer.csv", rows)


def save_designs(path: Path, designs: Mapping[tuple[str, str], dict[str, DetectorDesign]]) -> None:
    """The finished detectors, complete enough to run them online."""
    write_summary(
        path,
        {
            f"{condition} | {name}": {
                "kind": type(d["strict"].scorer).__name__,
                "scorer": dataclasses.asdict(d["strict"].scorer),  # type: ignore[call-overload]
                "filter_name": d["strict"].filter_name,
                "thresholds": {p: d[p].threshold for p in POINTS},
            }
            for (condition, name), d in designs.items()
        },
    )


def load_designs(path: Path, condition: str, point: str = "strict") -> dict[str, DetectorDesign]:
    """Detectors written by ``save_designs``, by name."""
    kinds: dict[str, Callable[..., Scorer]] = {
        k.__name__: k for k in (ForceRatio, RatioRate, ShearDistribution, Logistic, Index)
    }
    found = {}
    for key, value in json.loads(path.read_text()).items():
        if not key.startswith(f"{condition} | "):
            continue
        settings = {k: tuple(v) if isinstance(v, list) else v for k, v in value["scorer"].items()}
        found[key.split(" | ")[1]] = DetectorDesign(
            kinds[value["kind"]](**settings), value["filter_name"], value["thresholds"][point]
        )
    return found
