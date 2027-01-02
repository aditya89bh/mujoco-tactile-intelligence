"""Single episodes of Phase 05B to look at, as curves and videos. They prove nothing.

Pilot scenarios, each controller at its tuned setting nearest to the primary exposure. A case
is always the first scenario of its kind, so that nobody picks a pretty one.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.experiments.adaptive_batch import C1, C3_AGG
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.motion_episodes import C4, C5, make, run_motion
from tactile_intelligence.experiments.motion_scenarios import (
    MOTION_SIZE,
    Kind,
    MotionSet,
    motion_need,
    sample_motion,
)
from tactile_intelligence.studies.adaptive_benchmark import SUCCESS
from tactile_intelligence.studies.motion_benchmark import FROZEN, Rules, load_rules
from tactile_intelligence.studies.motion_latency import middle_settings
from tactile_intelligence.studies.output import write_csv

SHOWN = (C1, C3_AGG, C4, C5)
TIMELINE = "Planned stop"
Kept = dict[str, bool]
# Case: families, condition, film and the two controllers in it.
KINDS: dict[str, tuple[tuple[str, ...], Callable[[Kept], bool], str, tuple[str, str]]] = {
    "Planned motion: feed-forward holds, fixed force does not": (
        ("predictable",),
        lambda k: k[C4] and not k[C1],
        "anticipation_success",
        (C1, C4),
    ),
    "Load from outside: only the reaction helps": (
        ("unpredictable", "mixed"),
        lambda k: k[C5] and not k[C4],
        "anticipation_is_blind",
        (C4, C5),
    ),
    "Fixed force holds, the hybrid does not": (
        ("predictable", "unpredictable", "mixed"),
        lambda k: k[C1] and not k[C5],
        "anticipation_failure",
        (C1, C5),
    ),
}


def _kept(task: tuple[int, dict[str, float], Rules]) -> Kept:
    index, settings, rules = task
    made = sample_motion(MotionSet.PILOT, index)
    return {
        name: bool(
            run_motion(
                made, make(name, settings[name], made, rules.law, rules.anticipation)
            ).outcome[SUCCESS]
        )
        for name in SHOWN
    }


def _rows(case: str, index: int, settings: dict[str, float], rules: Rules) -> list[dict[str, Any]]:
    made = sample_motion(MotionSet.PILOT, index)
    times, need = motion_need(made.config, made.plan)
    rows: list[dict[str, Any]] = []
    for name in SHOWN:
        controller = make(name, settings[name], made, rules.law, rules.anticipation)
        series = run_motion(made, controller).series
        for k in range(0, len(series["time_s"]), 5):
            t = float(series["time_s"][k])
            motion = made.plan.preview(t).rows[0]
            rows.append(
                {
                    "case": case,
                    "scenario": index,
                    "load": str(made.kind),
                    "controller": name,
                    "setting": settings[name],
                    "time_s": round(t, 4),
                    "side_m_s2": float(motion[0]),
                    "up_m_s2": float(motion[1]),
                    "twist_rad_s2": float(motion[4]),
                    "need_n": float(np.interp(t, times, need)),
                    "setpoint_n": float(series["setpoint_n"][k]),
                    "force_n": float(series["force_n"][k]),
                    "shift_mm": 1e3 * float(series["shift_m"][k]),
                    "turn_rad": float(series["turn_rad"][k]),
                }
            )
    return rows


def run(output: Path, workers: int | None = None, frozen: Path = FROZEN) -> None:
    """Videos need ``ffmpeg`` and a renderer."""
    from tactile_intelligence.studies.figures import read

    rules = load_rules(frozen)
    settings = middle_settings(rules, read(frozen.parent / "tuning_settings.csv"), 1.0)
    count = MOTION_SIZE[MotionSet.PILOT]
    found = parallel_map(_kept, [(i, settings, rules) for i in range(count)], workers)
    drawn = [sample_motion(MotionSet.PILOT, i) for i in range(count)]
    stop = next(i for i, s in enumerate(drawn) if s.kind is Kind.BRAKE)
    rows = _rows(TIMELINE, stop, settings, rules)
    for case, (families, wanted, film, pair) in KINDS.items():
        index = next(
            (i for i, s in enumerate(drawn) if s.family in families and wanted(found[i])), None
        )
        if index is None:
            print(f"no pilot scenario for: {case}")
            continue
        rows += _rows(case, index, settings, rules)
        if shutil.which("ffmpeg"):
            from tactile_intelligence.adaptive_media import compare_video

            made = drawn[index]
            compare_video(
                made.config,
                [(n, make(n, settings[n], made, rules.law, rules.anticipation)) for n in pair],
                output / "videos" / f"{film}.mp4",
                play=lambda controller, watch, made=made: run_motion(  # type: ignore[misc]
                    made, controller, on_control=watch
                ),
                needs=motion_need(made.config, made.plan),
                view=(0.3, 180),
            )
    write_csv(output / "examples.csv", rows)
