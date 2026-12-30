"""Where the false alarms come from: every one on the validation set, with its circumstances.

Descriptive and run after the validation. It changes no detector and no threshold.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tactile_intelligence.detection.evaluation import alarm_starts, score_alarms
from tactile_intelligence.experiments.slip_dataset import RECORDINGS
from tactile_intelligence.experiments.slip_scenarios import SlipSet
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.slip_detection import load_designs, scores_of
from tactile_intelligence.studies.slip_features import FeatureSet, compute

NAMES = ("D1 force ratio", "D3 distribution", "D5 all")
SETTLED_S = 0.15  # after the lift begins


def list_false_alarms(data: FeatureSet, scores: np.ndarray, threshold: float) -> list[Row]:
    [starts] = alarm_starts(scores, np.array([threshold]), data.first_s)
    rows: list[Row] = []
    for i, (times, truth) in enumerate(zip(starts, data.truths, strict=True)):
        for time in score_alarms(times, truth).false_alarms:
            rows.append(
                {
                    "episode": data.names[i],
                    "shape": data.shapes[i],
                    "loading": data.loadings[i],
                    "after_lift_ms": 1000 * (time - data.first_s),
                    "during_lift_off": time - data.first_s < SETTLED_S,
                    "near_limit": truth.is_near_limit(time),
                }
            )
    return rows


def run(output: Path, workers: int | None = None, recordings: Path = RECORDINGS) -> None:
    rows: list[Row] = []
    for condition in ("ideal", "moderate"):
        points = {p: load_designs(output / "detector_designs.json", condition, p) for p in
                  ("strict", "risk")}  # fmt: skip
        filters = sorted({points["strict"][n].filter_name for n in NAMES})
        data = compute([(SlipSet.VALIDATE, condition, filters)], recordings, workers)
        for name in NAMES:
            for point, designs in points.items():
                made = designs[name]
                part = data[SlipSet.VALIDATE, condition, made.filter_name]
                about = {"condition": condition, "detector": name, "point": point}
                found = list_false_alarms(part, scores_of(made.scorer, part), made.threshold)
                rows += [{**about, **r} for r in found]
    write_csv(output / "false_alarms.csv", rows)
    write_summary(output / "false_alarms_summary.json", {"alarms": len(rows)})
