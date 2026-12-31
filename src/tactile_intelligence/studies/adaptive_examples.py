"""Single episodes to look at, as curves and videos. They prove nothing.

They come from the pilot scenarios. Each controller runs at the frozen setting whose exposure
in the comparison is nearest to the middle level. The case is always the first scenario of its
kind, so that nobody picks a pretty one.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.experiments.adaptive_batch import C1, C3_AGG, C3_DIST, build
from tactile_intelligence.experiments.adaptive_episodes import run_adaptive
from tactile_intelligence.experiments.adaptive_scenarios import (
    ADAPTIVE_SIZE,
    AdaptiveSet,
    needed_over_time,
    sample_adaptive,
)
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.studies.adaptive_benchmark import FROZEN, Frozen, load_frozen
from tactile_intelligence.studies.figures import read
from tactile_intelligence.studies.output import write_csv

SHOWN = (C1, C3_AGG, C3_DIST)
Kept = dict[str, bool]
KINDS: dict[str, tuple[str, str, Callable[[Kept], bool]]] = {
    "Sudden load: only tactile control holds": (
        "sudden",
        "grip_adaptive_success",
        lambda k: not k[C1] and k[C3_AGG] and k[C3_DIST],
    ),
    "Turning load: totals hold, pattern does not": (
        "rotational",
        "grip_totals_against_pattern",
        lambda k: k[C3_AGG] and not k[C3_DIST],
    ),
    "Tactile control fails too": (
        "",
        "grip_adaptive_failure",
        lambda k: not k[C1] and not k[C3_AGG] and not k[C3_DIST],
    ),
}


def _kept(task: tuple[int, dict[str, float], Frozen]) -> Kept:
    index, settings, rules = task
    config = sample_adaptive(AdaptiveSet.PILOT, index).config
    return {
        name: bool(
            run_adaptive(config, build(name, value, config, rules.laws, {})).outcome["kept_0.05"]
        )
        for name, value in settings.items()
    }


def run(output: Path, workers: int | None = None, frozen: Path = FROZEN) -> None:
    """Needs ``curves.csv`` of the comparison. Videos need ``ffmpeg`` and a renderer."""
    rules = load_frozen(frozen)
    table = read(output / "curves.csv")
    settings = {
        name: float(
            min(
                (r for r in table if r["controller"] == name),
                key=lambda r: abs(float(r["exposure_n"]) - rules.levels["0.7"]),
            )["setting"]
        )
        for name in SHOWN
    }
    count = ADAPTIVE_SIZE[AdaptiveSet.PILOT]
    found = parallel_map(_kept, [(i, settings, rules) for i in range(count)], workers)
    rows: list[dict[str, Any]] = []
    for case, (family, film, wanted) in KINDS.items():
        fits = (
            i
            for i in range(count)
            if family in ("", sample_adaptive(AdaptiveSet.PILOT, i).family) and wanted(found[i])
        )
        index = next(fits, None)
        if index is None:
            print(f"no pilot scenario for: {case}")
            continue
        config = sample_adaptive(AdaptiveSet.PILOT, index).config
        times, need = needed_over_time(config)
        for name in SHOWN:
            made = build(name, settings[name], config, rules.laws, {})
            series = run_adaptive(config, made).series
            for k in range(0, len(series["time_s"]), 5):
                rows.append(
                    {
                        "case": case,
                        "scenario": index,
                        "controller": name,
                        "setting": settings[name],
                        "time_s": round(float(series["time_s"][k]), 4),
                        "need_n": float(np.interp(series["time_s"][k], times, need)),
                        "force_n": float(series["force_n"][k]),
                        "shift_mm": 1e3 * float(series["shift_m"][k]),
                        "turn_rad": float(series["turn_rad"][k]),
                    }
                )
        if shutil.which("ffmpeg"):
            from tactile_intelligence.adaptive_media import compare_video

            pair = (C3_AGG, C3_DIST) if "pattern" in film else (C1, C3_AGG)
            compare_video(
                config,
                [(n, build(n, settings[n], config, rules.laws, {})) for n in pair],
                output / "videos" / f"{film}.mp4",
            )
    write_csv(output / "examples.csv", rows)
