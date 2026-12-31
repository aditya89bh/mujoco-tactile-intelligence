"""Pilot, tuning and the paired comparison of adaptive grip controllers.

Rules: docs/phase_05_experimental_protocol.md. ``pilot`` checks feasibility, ``tune`` chooses the
laws and the exposure levels, ``develop`` runs the comparison once with everything frozen in
``frozen.json``. No function here can reach the held-out split.
"""

from __future__ import annotations

import csv
import dataclasses
import itertools
import json
import math
import pickle
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.analysis.curves import (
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
from tactile_intelligence.controllers.adaptive import LoadLaw, StepLaw
from tactile_intelligence.experiments.adaptive_batch import (
    C0,
    C1,
    C2_AGG,
    C2_DIST,
    C3_AGG,
    C3_DIST,
    CONTROLLERS,
    DONORS,
    ONLY_DEMAND,
    ONLY_FRICTION,
    ORACLE,
    YOKED_AGG,
    YOKED_DIST,
    Laws,
    run_set,
)
from tactile_intelligence.experiments.adaptive_scenarios import ADAPTIVE_SIZE, AdaptiveSet
from tactile_intelligence.experiments.provenance import git_revision
from tactile_intelligence.experiments.statistics import holm
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.studies.adaptive_validation import CANDIDATES, frozen_detectors
from tactile_intelligence.studies.output import Row, write_csv, write_summary

SUCCESS = "kept_0.05"
LEVELS = (0.5, 0.7, 0.9)
MARGIN = 0.10
FROZEN = Path("results/phase_05/frozen.json")
# Three settings each. The pilot decides how the seven of the comparison are spread.
PILOT_SETTINGS: dict[str, tuple[float, ...]] = {
    C0: (6.0, 12.0, 24.0),
    C1: (6.0, 12.0, 24.0),
    C2_DIST: (6.0, 12.0, 24.0),
    YOKED_DIST: (6.0, 12.0, 24.0),
    C2_AGG: (6.0, 12.0, 24.0),
    YOKED_AGG: (6.0, 12.0, 24.0),
    C3_AGG: (0.4, 0.8, 1.6),
    C3_DIST: (0.2, 0.4, 0.8),
    ONLY_DEMAND: (0.4, 0.8, 1.6),
    ONLY_FRICTION: (0.2, 0.4, 0.8),
    ORACLE: (1.0, 1.5, 2.2),
}
PILOT_LAWS = Laws(LoadLaw(10.0, 10.0), StepLaw(0.25))
STEP_LAWS = [StepLaw(share, decay) for share in (0.25, 0.5) for decay in (0.5, math.inf)]
FORCES = (4.0, 6.0, 9.0, 13.0, 18.0, 26.0, 38.0)
TOTALS = (0.45, 0.6, 0.8, 1.1, 1.5, 2.0, 2.8)
PATTERN = (0.2, 0.26, 0.34, 0.44, 0.57, 0.75, 0.95)
# Seven for the comparison, spread after the pilot; see the amendments in the protocol.
SETTINGS: dict[str, tuple[float, ...]] = {
    **dict.fromkeys((C0, C1, C2_DIST, YOKED_DIST, C2_AGG, YOKED_AGG), FORCES),
    **dict.fromkeys((C3_AGG, ONLY_DEMAND), TOTALS),
    **dict.fromkeys((C3_DIST, ONLY_FRICTION), PATTERN),
    ORACLE: (0.8, 1.0, 1.25, 1.5, 1.8, 2.2, 3.0),
}
PROBES: dict[str, tuple[float, ...]] = {
    n: SETTINGS[n][1:6:2] for n in (C2_DIST, YOKED_DIST, C2_AGG, C3_AGG, C3_DIST)
}
COMPARISONS = {
    "P1": (C3_AGG, C1),
    "P2": (C3_DIST, C3_AGG),
    "P3": (C2_DIST, YOKED_DIST),
}
SECONDARY = (
    (C3_DIST, C1),
    (C2_DIST, C1),
    (C2_AGG, C1),
    (C2_AGG, YOKED_AGG),
    (C2_DIST, C2_AGG),
    (C3_AGG, C2_DIST),
    (ONLY_DEMAND, C3_AGG),
    (ONLY_FRICTION, C3_AGG),
    (C1, C0),
    (ORACLE, C1),
    (ORACLE, C3_AGG),
)


def runs_of(rows: Sequence[Row], controller: str, success: str = SUCCESS) -> Runs:
    """Exposure and success as (settings, scenarios), scenarios in the order of their index."""
    chosen = [r for r in rows if r["controller"] == controller]
    settings = sorted({r["setting"] for r in chosen})
    scenarios = sorted({r["scenario"] for r in chosen})
    at = {(r["setting"], r["scenario"]): r for r in chosen}
    if len(at) != len(chosen) or len(at) != len(settings) * len(scenarios):
        raise ValueError(f"{controller} misses scenarios or has some twice")
    table = [[at[s, i] for i in scenarios] for s in settings]
    return Runs(
        np.array([[r["exposure_n"] for r in line] for line in table], dtype=np.float64),
        np.array([[float(r[success]) for r in line] for line in table], dtype=np.float64),
    )


def setting_rows(rows: Sequence[Row], weights: FloatArray | None = None) -> list[Row]:
    """Everything the protocol asks to report, for each controller and setting."""
    result: list[Row] = []
    for name in dict.fromkeys(r["controller"] for r in rows):
        chosen = [r for r in rows if r["controller"] == name]
        runs = runs_of(rows, name)
        bounds = None if weights is None else intervals(runs, weights)
        for k, setting in enumerate(sorted({r["setting"] for r in chosen})):
            part = [r for r in chosen if r["setting"] == setting]
            good = [r for r in part if r[SUCCESS]]
            failed = [r for r in part if r["failure_s"] is not None]
            calm = [r for r in part if r["family"] == "undisturbed"]

            def mean(key: str, among: Sequence[Row] = part) -> float:
                known = [float(r[key]) for r in among if r[key] is not None]
                return float(np.mean(known)) if known else float("nan")

            result.append(
                {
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
                    "exposure_zero_after_drop_n": mean("exposure_zero_n"),
                    "integral_n_s": mean("integral_n_s"),
                    "before_failure_n": mean("before_failure_n", failed),
                    "failure_s": mean("failure_s", failed),
                    "exposure_of_successes_n": mean("exposure_n", good),
                    "exposure_undisturbed_n": mean("exposure_n", calm),
                    "peak_n": mean("peak_n"),
                    "highest_peak_n": max(float(r["peak_n"]) for r in part),
                    "over_ceiling": mean("over_ceiling"),
                    "excess_n": mean("excess_n"),
                    "above_1.5_need": mean("above_1.5_need"),
                    "unnecessary_per_min": mean("unnecessary_per_min"),
                    "unnecessary_n": mean("unnecessary_n"),
                    "median_shift_mm": float(np.median([r["max_shift_mm"] for r in part])),
                    "median_turn_rad": float(np.median([r["max_turn_rad"] for r in part])),
                    "ripple_n": mean("ripple_n"),
                    "steps": mean("steps"),
                    "step_total_n": mean("step_total_n"),
                }
            )
    return result


def _checks(rows: Sequence[Row], settings: Mapping[str, Sequence[float]], count: int) -> Row:
    keys = [(r["controller"], r["setting"], r["scenario"]) for r in rows]
    expected = sum(len(v) for v in settings.values()) * count
    donors = [r for r in rows if r["donor"] >= 0]
    used: dict[tuple[str, float], list[int]] = {}
    for r in donors:
        used.setdefault((r["controller"], r["setting"]), []).append(r["donor"])
    return {
        "episodes": len(rows),
        "complete": len(set(keys)) == len(keys) == expected,
        "warnings": int(sum(r["warnings"] for r in rows)),
        "finite": all(r["finite"] for r in rows),
        "own_schedule_used": sum(r["donor"] == r["scenario"] for r in donors),
        "every_schedule_used_once": all(len(set(v)) == len(v) == count for v in used.values()),
    }


def pilot(output: Path, workers: int | None = None) -> None:
    """G8 to G10, run time and coverage. No comparison is claimed from it."""
    began = time.perf_counter()
    designs = frozen_detectors()
    rows = run_set(AdaptiveSet.PILOT, PILOT_SETTINGS, PILOT_LAWS, designs, workers)
    spent = time.perf_counter() - began
    # The first scenarios again: identical, or something is not deterministic.
    few = {name: values[:1] for name, values in PILOT_SETTINGS.items()}
    again = run_set(AdaptiveSet.PILOT, few, PILOT_LAWS, designs, workers)
    first = {(r["controller"], r["setting"], r["scenario"]): r for r in rows}
    # As text, because a missing time is not equal to itself.
    same = all(repr(first[r["controller"], r["setting"], r["scenario"]]) == repr(r) for r in again)
    write_csv(output / "pilot.csv", rows)
    write_csv(output / "pilot_settings.csv", setting_rows(rows))
    reference = runs_of(rows, C1)
    level = float(exposure_for(reference, 0.7)[0])
    ranges = {n: [float(v) for v in curve(runs_of(rows, n))[0][0][[0, -1]]] for n in CONTROLLERS}
    write_summary(
        output / "pilot_summary.json",
        {
            **_checks(rows, PILOT_SETTINGS, ADAPTIVE_SIZE[AdaptiveSet.PILOT]),
            "repeated_episodes": len(again),
            "repeats_identical": same,
            "exposure_where_c1_keeps_70": level,
            "exposure_ranges_n": ranges,
            "covers_that_exposure": {n: bool(r[0] <= level <= r[1]) for n, r in ranges.items()},
            "wall_s": round(spent, 1),
            "wall_s_per_episode": spent / len(rows),
        },
    )


def _text(law: LoadLaw | StepLaw) -> str:
    return " ".join(f"{k}={v:g}" for k, v in dataclasses.asdict(law).items())


def _score(table: Sequence[Row], law: str, names: tuple[str, str]) -> float:
    """Mean advantage over C1 of both signals with one law."""
    found = {r["controller"]: float(r["advantage"]) for r in table if r["law"] == law}
    if set(found) != set(names):
        raise ValueError(f"trials of {law} are incomplete")
    return float(np.mean([found[n] for n in names]))


def tune(
    output: Path,
    workers: int | None = None,
    settings: Mapping[str, Sequence[float]] | None = None,
    probes: Mapping[str, Sequence[float]] | None = None,
) -> None:
    """Choose one law for all C3 and one for all C2, then fix the exposure levels.

    ``probes`` are three settings of each tuned controller. ``settings`` are the seven of the
    comparison. They go into ``frozen.json`` with the laws. A complete ``tuning.csv`` in
    ``output`` is used instead of running the trials again.
    """
    settings, probes = settings or SETTINGS, probes or PROBES
    designs, which = frozen_detectors(), AdaptiveSet.TUNE
    fixed = run_set(which, {C1: settings[C1]}, Laws(), designs, workers)
    reference = runs_of(fixed, C1)
    path = output / "tuning.csv"
    if not path.exists():
        trials: list[Row] = []
        plans = [((C3_AGG, C3_DIST), Laws(load=law), _text(law)) for law in CANDIDATES]
        plans += [((C2_DIST, C2_AGG), Laws(step=law), _text(law)) for law in STEP_LAWS]
        for names, laws, label in plans:
            rows = run_set(which, {n: probes[n] for n in names}, laws, designs, workers)
            for part in setting_rows(rows):
                value = advantage(runs_of(rows, part["controller"]), reference)
                trials.append({"law": label, "advantage": value, **part})
        write_csv(path, trials)
    with path.open(newline="") as stream:
        table = list(csv.DictReader(stream))
    loads = [_score(table, _text(law), (C3_AGG, C3_DIST)) for law in CANDIDATES]
    steps = [_score(table, _text(law), (C2_DIST, C2_AGG)) for law in STEP_LAWS]
    best = Laws(CANDIDATES[int(np.argmax(loads))], STEP_LAWS[int(np.argmax(steps))])
    chosen = run_set(
        which,
        {n: probes[n] for n in (C3_AGG, C3_DIST, C2_DIST, YOKED_DIST)},
        best,
        designs,
        workers,
    )
    write_csv(output / "tuning_c1.csv", setting_rows(fixed))
    write_summary(
        output / "frozen.json",
        {
            "load_law": dataclasses.asdict(best.load),
            "step_law": {
                k: None if math.isinf(v) else v for k, v in dataclasses.asdict(best.step).items()
            },
            "scores": {
                "load": dict(zip(map(_text, CANDIDATES), loads, strict=True)),
                "step": dict(zip(map(_text, STEP_LAWS), steps, strict=True)),
            },
            "settings": {k: list(v) for k, v in settings.items()},
            "exposure_levels_n": {
                f"{level:g}": float(exposure_for(reference, level)[0]) for level in LEVELS
            },
            "power": _power([*fixed, *chosen], float(exposure_for(reference, 0.7)[0])),
            "margin": MARGIN,
            "success": SUCCESS,
            "primary": {k: list(v) for k, v in COMPARISONS.items()},
        },
    )


def _power(rows: Sequence[Row], exposure: float) -> dict[str, dict[str, float]]:
    """For the smallest improvement that matters, at Holm's strictest level, on 270 scenarios."""
    count = ADAPTIVE_SIZE[AdaptiveSet.TUNE]
    weights = resamples(count)
    share = count / ADAPTIVE_SIZE[AdaptiveSet.DEVELOP]
    return {
        key: power(
            success_at(runs_of(rows, a), exposure, weights)
            - success_at(runs_of(rows, b), exposure, weights),
            MARGIN,
            share,
            0.05 / len(COMPARISONS),
        )
        for key, (a, b) in COMPARISONS.items()
    }


@dataclasses.dataclass(frozen=True)
class Frozen:
    laws: Laws
    settings: dict[str, tuple[float, ...]]
    levels: dict[str, float]


def load_frozen(path: Path = FROZEN) -> Frozen:
    content = json.loads(path.read_text())
    step = {k: math.inf if v is None else v for k, v in content["step_law"].items()}
    return Frozen(
        Laws(LoadLaw(**content["load_law"]), StepLaw(**step)),
        {k: tuple(v) for k, v in content["settings"].items()},
        content["exposure_levels_n"],
    )


def run_in_parts(
    which: AdaptiveSet, rules: Frozen, store: Path, workers: int | None = None
) -> list[dict[str, Any]]:
    """``run_set`` controller by controller, kept on disk, so a stop costs one part.

    A part is used again only for the same rules and the same commit. Nothing is printed
    about results on the way.
    """
    stamp = repr((which, rules, git_revision()))
    store.mkdir(parents=True, exist_ok=True)
    yoked = {donor: name for name, donor in DONORS.items()}
    designs = frozen_detectors()
    rows: list[dict[str, Any]] = []
    for name in (n for n in rules.settings if n not in DONORS):
        group = {n: rules.settings[n] for n in (name, yoked.get(name)) if n in rules.settings}
        path = store / f"{name.replace(' ', '_')}.pickle"
        if path.exists():
            made, part = pickle.loads(path.read_bytes())
            if made != stamp:
                raise RuntimeError(f"{path} belongs to other rules or another commit")
        else:
            part = run_set(which, group, rules.laws, designs, workers)
            unfinished = path.with_suffix(".tmp")
            unfinished.write_bytes(pickle.dumps((stamp, part)))
            unfinished.rename(path)
        rows += part
    return rows


def develop(output: Path, workers: int | None = None, frozen: Path = FROZEN) -> None:
    """The comparison. Run once, from a clean checkout."""
    rules = load_frozen(frozen)
    rows = run_in_parts(AdaptiveSet.DEVELOP, rules, output / "parts", workers)
    write_csv(output / "episodes.csv", rows)
    analyse(output, rows, rules)


def read_episodes(path: Path) -> list[dict[str, Any]]:
    """Rows of ``episodes.csv`` with their types back."""
    text = {"controller", "load", "family", "shape"}
    whole = {"scenario", "donor", "steps", "warnings"}

    def value(key: str, raw: str) -> Any:
        if key in text:
            return raw
        if raw in ("True", "False"):
            return raw == "True"
        if raw == "":
            return None
        return int(raw) if key in whole else float(raw)

    with path.open(newline="") as stream:
        return [{k: value(k, v) for k, v in r.items()} for r in csv.DictReader(stream)]


def _part(rows: Sequence[Row], key: str, value: str) -> list[Row]:
    return [r for r in rows if r[key] == value]


def analyse(output: Path, rows: Sequence[Row], rules: Frozen) -> None:
    """All tables of the comparison, from the episodes alone."""
    names = [n for n in CONTROLLERS if any(r["controller"] == n for r in rows)]
    count = len({r["scenario"] for r in rows})
    weights = resamples(count)
    runs = {n: runs_of(rows, n) for n in names}
    write_csv(output / "curves.csv", setting_rows(rows, weights))
    middle = rules.levels["0.7"]
    primary = {
        k: compare_success(runs[a], runs[b], middle, weights) for k, (a, b) in COMPARISONS.items()
    }
    adjusted = holm([d.p if np.isfinite(d.p) else 1.0 for d in primary.values()])
    table: list[Row] = []
    for (key, (a, b)), p in zip(COMPARISONS.items(), adjusted, strict=True):
        found = primary[key]
        table.append(
            {
                "comparison": key,
                "first": a,
                "second": b,
                "exposure_n": middle,
                **_named(found),
                "p_holm": p,
                "demonstrated": bool(p < 0.05 and found.value > 0),
                "equivalent": found.equivalent(MARGIN),
            }
        )
    write_csv(output / "primary.csv", table)

    others: list[Row] = []
    pairs = [*COMPARISONS.values(), *SECONDARY]
    for (a, b), (level, exposure) in itertools.product(pairs, rules.levels.items()):
        others.append(
            {
                "first": a,
                "second": b,
                "at": f"exposure where C1 keeps {level} in tuning",
                "level": exposure,
                "measure": "success",
                **_named(compare_success(runs[a], runs[b], exposure, weights)),
            }
        )
    for (a, b), rate in itertools.product(pairs, (0.7, 0.8, 0.9)):
        others.append(
            {
                "first": a,
                "second": b,
                "at": "equal reliability",
                "level": rate,
                "measure": "exposure_n",
                **_named(compare_exposure(runs[a], runs[b], rate, weights)),
            }
        )
    for limit in ("kept_0.1", "kept_0.2"):
        wide = {n: runs_of(rows, n, limit) for n in names}
        for key, (a, b) in COMPARISONS.items():
            others.append(
                {
                    "first": a,
                    "second": b,
                    "at": f"{key} with {limit.removeprefix('kept_')} rad allowed",
                    "level": middle,
                    "measure": "success",
                    **_named(compare_success(wide[a], wide[b], middle, weights)),
                }
            )
    write_csv(output / "secondary.csv", others)
    write_csv(output / "parts.csv", _by_part(rows, names, rules))
    write_csv(output / "common_successes.csv", _both_succeed(rows, runs, middle))
    oracle_gap = {
        level: {n: _maybe(success_at(runs[n], exposure)) for n in names}
        for level, exposure in rules.levels.items()
    }
    write_summary(
        output / "comparison_summary.json",
        {
            **_checks(rows, rules.settings, count),
            "exposure_levels_n": rules.levels,
            "success_at_levels": oracle_gap,
            "exposure_for_70_percent": {n: _maybe(exposure_for(runs[n], 0.7)) for n in names},
            "exposure_for_80_percent": {n: _maybe(exposure_for(runs[n], 0.8)) for n in names},
            "donors_that_dropped": _donor_drops(rows),
            "primary": {
                r["comparison"]: {
                    "demonstrated": r["demonstrated"],
                    "equivalent": r["equivalent"],
                    "p_holm": r["p_holm"],
                }
                for r in table
            },
        },
    )


def _maybe(value: FloatArray) -> float | None:
    return float(value[0]) if np.isfinite(value[0]) else None


def _named(found: Any) -> dict[str, float]:
    """Fields as columns; ``first`` and ``second`` of a table are the controllers' names."""
    names = {"value": "difference", "first": "first_value", "second": "second_value"}
    return {names.get(k, k): v for k, v in dataclasses.asdict(found).items()}


def _by_part(rows: Sequence[Row], names: Sequence[str], rules: Frozen) -> list[Row]:
    """Success at the three levels and paired differences by family, loading and shape."""
    result: list[Row] = []
    for key in ("family", "load", "shape"):
        for value in sorted({r[key] for r in rows}):
            chosen = _part(rows, key, value)
            runs = {n: runs_of(chosen, n) for n in names}
            count = runs[names[0]].success.shape[1]
            weights = resamples(count, 2000)
            for name in names:
                for level, exposure in rules.levels.items():
                    result.append(
                        {
                            "by": key,
                            "part": value,
                            "scenarios": count,
                            "first": name,
                            "second": "",
                            "level": level,
                            "success": _maybe(success_at(runs[name], exposure)),
                            "low": None,
                            "high": None,
                        }
                    )
            for a, b in COMPARISONS.values():
                found = compare_success(runs[a], runs[b], rules.levels["0.7"], weights)
                result.append(
                    {
                        "by": key,
                        "part": value,
                        "scenarios": count,
                        "first": a,
                        "second": b,
                        "level": "0.7",
                        "success": found.value,
                        "low": found.low,
                        "high": found.high,
                    }
                )
    return result


def _nearest(runs: Runs, exposure_n: float) -> int:
    return int(np.abs(runs.exposure_n.mean(axis=1) - exposure_n).argmin())


def _both_succeed(rows: Sequence[Row], runs: Mapping[str, Runs], middle: float) -> list[Row]:
    """Force in scenarios that both complete, each at its setting nearest to the exposure."""
    result: list[Row] = []
    for a, b in [*COMPARISONS.values(), *SECONDARY]:
        one, other = (_nearest(runs[n], middle) for n in (a, b))
        good = (runs[a].success[one] > 0) & (runs[b].success[other] > 0)
        first, second = runs[a].exposure_n[one][good], runs[b].exposure_n[other][good]
        settings = [
            sorted({r["setting"] for r in rows if r["controller"] == n})[k]
            for n, k in ((a, one), (b, other))
        ]
        result.append(
            {
                "first": a,
                "second": b,
                "first_setting": settings[0],
                "second_setting": settings[1],
                "both_succeed": int(good.sum()),
                "only_first": int(((runs[a].success[one] > 0) & ~good).sum()),
                "only_second": int(((runs[b].success[other] > 0) & ~good).sum()),
                "first_exposure_n": float(first.mean()) if good.any() else None,
                "second_exposure_n": float(second.mean()) if good.any() else None,
                "median_difference_n": float(np.median(first - second)) if good.any() else None,
            }
        )
    return result


def _donor_drops(rows: Sequence[Row]) -> dict[str, float]:
    """Share of yoked episodes whose schedule ends early because the donor dropped its object."""
    dropped = {(r["controller"], r["setting"], r["scenario"]): r["dropped"] for r in rows}
    return {
        name: float(
            np.mean(
                [
                    dropped[DONORS[name], r["setting"], r["donor"]]
                    for r in rows
                    if r["controller"] == name
                ]
            )
        )
        for name in DONORS
        if any(r["controller"] == name for r in rows)
    }
