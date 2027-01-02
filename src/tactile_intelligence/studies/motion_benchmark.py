"""Pilot, tuning and the paired comparison of anticipatory grip control.

Rules: docs/phase_05b_experimental_protocol.md. ``pilot`` checks feasibility, ``tune`` chooses
the two laws and fixes the exposure, ``develop`` runs the comparison once.
"""

from __future__ import annotations

import csv
import dataclasses
import itertools
import json
import pickle
import time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.analysis.curves import (
    Difference,
    Runs,
    advantage,
    compare_exposure,
    compare_success,
    curve,
    exposure_for,
    intervals,
    power,
    resamples,
    success_at,
)
from tactile_intelligence.controllers.adaptive import LoadLaw
from tactile_intelligence.controllers.anticipation import AnticipationLaw
from tactile_intelligence.experiments.adaptive_batch import C1, C3_AGG, ORACLE
from tactile_intelligence.experiments.motion_episodes import (
    C4,
    C5,
    C6,
    CONTROLLERS,
    MotionTask,
    run_tasks,
)
from tactile_intelligence.experiments.motion_scenarios import MOTION_SIZE, MotionSet
from tactile_intelligence.experiments.provenance import git_revision
from tactile_intelligence.experiments.statistics import holm
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.studies.adaptive_benchmark import SUCCESS, runs_of
from tactile_intelligence.studies.motion_validation import LAWS
from tactile_intelligence.studies.output import Row, write_csv, write_summary

MARGIN = 0.10  # success, points
SAVING = 0.10  # exposure, share
RELIABILITY = 0.8
FROZEN = Path("results/phase_05b/frozen.json")
TOTALS = (0.45, 0.6, 0.8, 1.1, 1.5, 2.0, 2.8)
SETTINGS: dict[str, tuple[float, ...]] = {
    C1: (3.0, 4.5, 6.0, 8.0, 11.0, 16.0, 24.0),
    **dict.fromkeys((C3_AGG, C4, C5, C6), TOTALS),
    ORACLE: (0.8, 1.0, 1.25, 1.5, 1.8, 2.2, 3.0),
}
LEADS_S = (0.05, 0.10, 0.15)
COMPARISONS = {"P1": (C4, C1), "P2": (C5, C3_AGG), "P3": (C5, C4)}
SECONDARY = ((C5, C1), (C3_AGG, C1), (C6, C5), (C6, C3_AGG), (C6, C1), (ORACLE, C1), (ORACLE, C5))
FAMILIES = ("predictable", "unpredictable", "mixed", "undisturbed")


@dataclasses.dataclass(frozen=True)
class Rules:
    law: LoadLaw
    anticipation: AnticipationLaw
    settings: dict[str, tuple[float, ...]]
    exposure_n: float


def load_rules(path: Path = FROZEN) -> Rules:
    content = json.loads(path.read_text())
    return Rules(
        LoadLaw(**content["load_law"]),
        AnticipationLaw(**content["anticipation_law"]),
        {k: tuple(v) for k, v in content["settings"].items()},
        content["exposure_n"],
    )


def run_all(
    which: MotionSet,
    settings: Mapping[str, Sequence[float]],
    law: LoadLaw,
    anticipation: AnticipationLaw,
    workers: int | None = None,
) -> list[dict[str, Any]]:
    return run_tasks(
        [
            MotionTask(which, i, name, value, law, anticipation)
            for name, values in settings.items()
            for value in values
            for i in range(MOTION_SIZE[which])
        ],
        workers,
    )


def setting_rows(rows: Sequence[Row], weights: FloatArray | None = None) -> list[Row]:
    """Every controller and setting, over all scenarios and by family."""
    result: list[Row] = []
    for name in dict.fromkeys(r["controller"] for r in rows):
        mine = [r for r in rows if r["controller"] == name]
        runs = runs_of(rows, name)
        bounds = None if weights is None else intervals(runs, weights)
        for k, setting in enumerate(sorted({r["setting"] for r in mine})):
            part = [r for r in mine if r["setting"] == setting]

            def mean(key: str, among: Sequence[Row] = part) -> float:
                return float(np.mean([float(r[key]) for r in among])) if among else float("nan")

            row: dict[str, Any] = {
                "controller": name,
                "setting": setting,
                "episodes": len(part),
                "exposure_n": mean("exposure_n"),
                "success": mean(SUCCESS),
                "success_low": None if bounds is None else float(bounds[0][k]),
                "success_high": None if bounds is None else float(bounds[1][k]),
                "success_0.1_rad": mean("kept_0.1"),
                "success_0.2_rad": mean("kept_0.2"),
                "dropped": mean("dropped"),
                "peak_n": mean("peak_n"),
                "excess_n": mean("excess_n"),
                "above_1.5_need": mean("above_1.5_need"),
                "unnecessary_per_min": mean("unnecessary_per_min"),
            }
            for family in FAMILIES:
                among = [r for r in part if r["family"] == family]
                row[f"success {family}"] = mean(SUCCESS, among)
                row[f"exposure {family}"] = mean("exposure_n", among)
            result.append(row)
    return result


def checks(rows: Sequence[Row], settings: Mapping[str, Sequence[float]], count: int) -> Row:
    keys = {(r["controller"], r["setting"], r["scenario"]) for r in rows}
    expected = sum(len(v) for v in settings.values()) * count
    return {
        "episodes": len(rows),
        "complete": len(keys) == len(rows) == expected,
        "warnings": int(sum(r["warnings"] for r in rows)),
        "finite": all(r["finite"] for r in rows),
    }


def ranges(rows: Sequence[Row]) -> dict[str, tuple[float, float]]:
    """Lowest and highest mean exposure of every controller."""
    found = {}
    for name in dict.fromkeys(r["controller"] for r in rows):
        x = curve(runs_of(rows, name))[0][0]
        found[name] = (float(x[0]), float(x[-1]))
    return found


def pilot(output: Path, workers: int | None = None) -> None:
    """Feasibility, repeatability, run time and coverage. No comparison is claimed from it."""
    settings = {n: v[1:6:2] for n, v in SETTINGS.items()}
    law, anticipation = LAWS[1], AnticipationLaw()
    began = time.perf_counter()
    rows = run_all(MotionSet.PILOT, settings, law, anticipation, workers)
    spent = time.perf_counter() - began
    few = {n: v[:1] for n, v in settings.items()}
    again = run_all(MotionSet.PILOT, few, law, anticipation, workers)
    first = {(r["controller"], r["setting"], r["scenario"]): r for r in rows}
    same = all(repr(first[r["controller"], r["setting"], r["scenario"]]) == repr(r) for r in again)
    write_csv(output / "pilot.csv", rows)
    write_csv(output / "pilot_settings.csv", setting_rows(rows))
    write_summary(
        output / "pilot_summary.json",
        {
            **checks(rows, settings, MOTION_SIZE[MotionSet.PILOT]),
            "repeats_identical": same,
            "exposure_ranges_n": ranges(rows),
            "wall_s_per_episode": spent / len(rows),
        },
    )


def stored(
    path: Path, stamp: str, make: Callable[[], list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Runs ``make`` once and keeps the rows, so that a stop costs one part.

    A part is used again only for the same rules and the same commit.
    """
    if path.exists():
        made, rows = pickle.loads(path.read_bytes())
        if made != stamp:
            raise RuntimeError(f"{path} belongs to other rules or another commit")
        return list(rows)
    rows = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    unfinished.write_bytes(pickle.dumps((stamp, rows)))
    unfinished.rename(path)
    return rows


def tune(output: Path, workers: int | None = None) -> None:
    """Choose the common law, then the lead, then fix exposure and power."""
    which = MotionSet.TUNE
    store = output / "tuning_parts"
    stamp = repr((which, SETTINGS, LAWS, LEADS_S, git_revision()))
    probes = {n: SETTINGS[n][1:6:2] for n in (C3_AGG, C4, C5)}
    plain = AnticipationLaw()

    def part(name: str, settings: Mapping[str, Sequence[float]], law: LoadLaw, lead: float) -> Any:
        return stored(
            store / f"{name}.pickle",
            stamp,
            lambda: run_all(which, settings, law, AnticipationLaw(lead_s=lead), workers),
        )

    fixed = part("c1", {C1: SETTINGS[C1]}, LAWS[0], plain.lead_s)
    reference = runs_of(fixed, C1)
    trials: list[Row] = []

    def trial(names: Sequence[str], law: LoadLaw, lead_s: float) -> tuple[float, list[Any]]:
        rows = part(
            f"{law.base_n:g}_{law.floor_n:g}_{lead_s:g}",
            {n: probes[n] for n in names},
            law,
            lead_s,
        )
        gains = {n: advantage(runs_of(rows, n), reference) for n in names}
        for row in setting_rows(rows):
            trials.append(
                {
                    "base_n": law.base_n,
                    "floor_n": law.floor_n,
                    "lead_s": lead_s,
                    "advantage": gains[row["controller"]],
                    **row,
                }
            )
        return float(np.mean(list(gains.values()))), rows

    tried = [trial((C3_AGG, C4, C5), law, 0.10) for law in LAWS]
    best = int(np.argmax([score for score, _ in tried]))
    law = LAWS[best]
    leads: dict[float, float] = {}
    for lead in LEADS_S:
        if lead == plain.lead_s:  # already run with this law
            leads[lead] = float(
                np.mean([advantage(runs_of(tried[best][1], n), reference) for n in (C4, C5)])
            )
        else:
            leads[lead] = trial((C4, C5), law, lead)[0]
    lead = max(LEADS_S, key=lambda v: leads[v])
    anticipation = AnticipationLaw(lead_s=lead)
    write_csv(output / "tuning.csv", trials)
    final = list(fixed)
    for name in CONTROLLERS[1:]:
        final += part(f"final {name}", {name: SETTINGS[name]}, law, lead)
    write_csv(output / "tuning_episodes.csv", final)
    write_csv(output / "tuning_settings.csv", setting_rows(final))
    runs = {n: runs_of(final, n) for n in CONTROLLERS}
    wanted = float(exposure_for(reference, 0.7)[0])
    covered = max(low for low, _ in ranges(final).values())
    # NaN when C1 keeps more than 70 % even at its lowest setting.
    exposure = max(wanted, covered) if np.isfinite(wanted) else covered
    count = MOTION_SIZE[which]
    weights = resamples(count)
    share = count / MOTION_SIZE[MotionSet.DEVELOP]
    write_summary(
        output / "frozen.json",
        {
            "load_law": dataclasses.asdict(law),
            "anticipation_law": dataclasses.asdict(anticipation),
            "settings": {k: list(v) for k, v in SETTINGS.items()},
            "exposure_n": exposure,
            "exposure_where_c1_keeps_70": wanted if np.isfinite(wanted) else None,
            "lowest_exposure_all_cover": covered,
            "scores": {
                "law": {
                    f"{c.base_n:g}/{c.floor_n:g}": s for c, (s, _) in zip(LAWS, tried, strict=True)
                },
                "lead": {f"{k:g}": v for k, v in leads.items()},
            },
            "power": {
                key: power(
                    success_at(runs[a], exposure, weights)
                    - success_at(runs[b], exposure, weights),
                    MARGIN,
                    share,
                    0.05 / len(COMPARISONS),
                )
                for key, (a, b) in COMPARISONS.items()
            },
            "primary": {k: list(v) for k, v in COMPARISONS.items()},
        },
    )


def develop(
    output: Path,
    workers: int | None = None,
    frozen: Path = FROZEN,
    only: Sequence[str] | None = None,
) -> None:
    """The comparison, once, from a clean checkout. Controller by controller, kept on disk."""
    rules = load_rules(frozen)
    stamp = repr((rules, git_revision()))
    store = output / "parts"
    rows: list[dict[str, Any]] = []
    for name in only or CONTROLLERS:
        rows += stored(
            store / f"{name}.pickle",
            stamp,
            partial(
                run_all,
                MotionSet.DEVELOP,
                {name: rules.settings[name]},
                rules.law,
                rules.anticipation,
                workers,
            ),
        )
    if only is None:
        write_csv(output / "episodes.csv", rows)
        analyse(output, rows, rules)


def read_episodes(path: Path) -> list[dict[str, Any]]:
    """Rows of ``episodes.csv`` with their types back."""
    text, whole = {"controller", "load", "family", "shape"}, {"scenario", "warnings"}

    def value(key: str, raw: str) -> Any:
        if key in text:
            return raw
        if raw in ("True", "False", ""):
            return None if raw == "" else raw == "True"
        return int(raw) if key in whole else float(raw)

    with path.open(newline="") as stream:
        return [{k: value(k, v) for k, v in r.items()} for r in csv.DictReader(stream)]


def _named(found: Difference) -> dict[str, float]:
    names = {"value": "difference", "first": "first_value", "second": "second_value"}
    return {names.get(k, k): v for k, v in dataclasses.asdict(found).items()}


def recovered(
    runs: Mapping[str, Runs], name: str, reference: str, exposure: float, weights: FloatArray
) -> Row:
    """Share of the oracle's advantage over ``reference`` that ``name`` reaches."""

    def share(w: FloatArray | None) -> tuple[FloatArray, FloatArray]:
        base, best, mine = (success_at(runs[n], exposure, w) for n in (reference, ORACLE, name))
        gap = best - base
        return np.where(gap > 0, (mine - base) / np.where(gap > 0, gap, 1), np.nan), gap

    value, gap = share(None)
    samples, gaps = share(weights)
    usable = bool(np.isfinite(samples).mean() > 0.95 and np.nanquantile(gaps, 0.025) > 0)
    low, high = np.nanquantile(samples, [0.025, 0.975]) if usable else (np.nan, np.nan)
    return {
        "controller": name,
        "reference": reference,
        "oracle_advantage": float(gap[0]),
        "recovered": float(value[0]),
        "low": float(low),
        "high": float(high),
    }


def analyse(output: Path, rows: Sequence[Row], rules: Rules) -> None:
    """All tables of the comparison, from the episodes alone."""
    count = len({r["scenario"] for r in rows})
    weights = resamples(count)
    at = rules.exposure_n
    runs = {n: runs_of(rows, n) for n in CONTROLLERS}
    write_csv(output / "curves.csv", setting_rows(rows, weights))
    found = {
        k: compare_success(runs[a], runs[b], at, weights) for k, (a, b) in COMPARISONS.items()
    }
    adjusted = holm([d.p if np.isfinite(d.p) else 1.0 for d in found.values()])
    primary: list[Row] = [
        {
            "comparison": key,
            "first": COMPARISONS[key][0],
            "second": COMPARISONS[key][1],
            "exposure_n": at,
            **_named(d),
            "p_holm": p,
            "demonstrated": bool(p < 0.05 and d.value > 0),
            "meaningful": bool(p < 0.05 and d.value >= MARGIN),
            "equivalent": d.equivalent(MARGIN),
        }
        for (key, d), p in zip(found.items(), adjusted, strict=True)
    ]
    write_csv(output / "primary.csv", primary)

    pairs = [*COMPARISONS.values(), *SECONDARY]
    others: list[Row] = []
    for a, b in pairs:
        for exposure in (at, 1.25 * at, 1.5 * at, 2 * at):
            d = compare_success(runs[a], runs[b], exposure, weights)
            others.append(
                {"first": a, "second": b, "measure": "success", "at": exposure, **_named(d)}
            )
        for limit in ("kept_0.1", "kept_0.2"):
            d = compare_success(runs_of(rows, a, limit), runs_of(rows, b, limit), at, weights)
            others.append({"first": a, "second": b, "measure": limit, "at": at, **_named(d)})
    write_csv(output / "secondary.csv", others)

    savings: list[Row] = []
    for (a, b), rate in itertools.product(pairs, (0.7, RELIABILITY, 0.9)):
        d = compare_exposure(runs[a], runs[b], rate, weights)
        share = d.value / d.second
        savings.append(
            {
                "first": a,
                "second": b,
                "reliability": rate,
                **_named(d),
                "share": share,
                "meaningful": bool(share <= -SAVING and d.high < 0),
            }
        )
    write_csv(output / "force_savings.csv", savings)

    parts: list[Row] = []
    for key in ("family", "load", "shape"):
        for value in sorted({r[key] for r in rows}):
            chosen = [r for r in rows if r[key] == value]
            inside = {n: runs_of(chosen, n) for n in CONTROLLERS}
            drawn = resamples(inside[C1].success.shape[1], 4000)
            for a, b in pairs:
                # Exposures of a part differ from those of the whole set.
                d = compare_success(inside[a], inside[b], at, drawn)
                parts.append(
                    {
                        "by": key,
                        "part": value,
                        "scenarios": inside[C1].success.shape[1],
                        "first": a,
                        "second": b,
                        **_named(d),
                    }
                )
    write_csv(output / "parts.csv", parts)
    share_rows = []
    for family in ("all", *FAMILIES[:3]):
        chosen = [r for r in rows if family in ("all", r["family"])]
        inside = {n: runs_of(chosen, n) for n in CONTROLLERS}
        drawn = resamples(inside[C1].success.shape[1], 4000)
        for name, reference in itertools.product((C3_AGG, C4, C5, C6), (C1, C3_AGG)):
            if name != reference:
                share_rows.append(
                    {"family": family, **recovered(inside, name, reference, at, drawn)}
                )
    write_csv(output / "oracle_recovery.csv", share_rows)
    write_summary(
        output / "comparison_summary.json",
        {
            **checks(rows, rules.settings, count),
            "exposure_n": at,
            "success_at_exposure": {n: float(success_at(r, at)[0]) for n, r in runs.items()},
            "exposure_ranges_n": ranges(rows),
            "primary": {
                r["comparison"]: {
                    k: r[k] for k in ("demonstrated", "meaningful", "equivalent", "p_holm")
                }
                for r in primary
            },
        },
    )
