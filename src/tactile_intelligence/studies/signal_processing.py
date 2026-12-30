"""What each causal filter removes, what it delays, and what it costs to run.

Uses synthetic signals and the tuning set only. The effect on every detector is in
``detector_trials.csv``, which the design step writes.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from tactile_intelligence.detection.detectors import (
    DetectorDesign,
    ForceRatio,
    Logistic,
    ShearDistribution,
    SlipDetector,
)
from tactile_intelligence.detection.features import FEATURES
from tactile_intelligence.detection.filters import FILTERS, SPATIAL_FILTERS, Filter
from tactile_intelligence.experiments.slip_dataset import SAMPLE_S, load, reported_frames
from tactile_intelligence.experiments.slip_scenarios import SlipSet
from tactile_intelligence.interfaces import (
    FingertipForce,
    FloatArray,
    Observation,
    TactileFrame,
    TactileSource,
)
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.slip_detection import average_precision, scores_of
from tactile_intelligence.studies.slip_features import CONDITIONS, compute, sensor_positions
from tactile_intelligence.studies.slip_recording import RECORDINGS

EXAMPLE = "tune-003"  # slow overload of a box


def response(make: Callable[[], Filter], signal: FloatArray) -> FloatArray:
    chosen = make()
    return np.array([chosen.update(np.array([v]))[0] for v in signal])


def characterise(name: str) -> Row:
    """Noise gain, step response and lag behind a ramp, in the filter's own terms."""
    make = FILTERS[name]
    noise = np.random.default_rng(0).standard_normal(20_000)
    step = response(make, np.r_[np.zeros(100), np.ones(200)])[100:]
    ramp = response(make, np.arange(400.0))
    spike = response(make, np.r_[np.zeros(100), 1.0, np.zeros(100)])
    ms = 1000 * SAMPLE_S
    return {
        "filter": name,
        "noise_left": float(response(make, noise)[1000:].std()),
        "step_half_ms": ms * int(np.argmax(step >= 0.5)),
        "step_90_ms": ms * int(np.argmax(step >= 0.9)),
        "overshoot": max(0.0, float(step.max() - 1)),
        "ramp_lag_ms": ms * float(399 - ramp[-1]),
        "spike_left": float(np.abs(spike).max()),
    }


def _on_tactile_signals(recordings: Path, workers: int | None) -> dict[str, Row]:
    """Effect on the distribution index, with moderate errors, over the tuning set."""
    names = [*FILTERS, *SPATIAL_FILTERS]
    data = compute([(SlipSet.TUNE, "moderate", names)], recordings, workers)
    index = FEATURES.index("limit_use")
    rows: dict[str, Row] = {}
    for name in names:
        part = data[SlipSet.TUNE, "moderate", name]
        # A held object without disturbance: whatever varies fast is noise.
        still = [i for i, kind in enumerate(part.loadings) if kind == "stable"]
        held = part.features[still, 400:700, index]
        rows[name] = {
            "index_noise": float(np.diff(held, axis=1).std() / np.sqrt(2)),
            "limit_use_ap": average_precision(scores_of(ShearDistribution(), part), part),
            "uniformity_ap": average_precision(
                scores_of(ShearDistribution("uniformity"), part), part
            ),
            "ratio_ap": average_precision(scores_of(ForceRatio(), part), part),
        }
    return rows


def example_signals(recordings: Path) -> list[Row]:
    """One fingertip of one episode, raw and filtered."""
    episode = load(recordings / SlipSet.TUNE / f"{EXAMPLE}.npz")
    reported, _ = reported_frames(episode, CONDITIONS["moderate"].errors)
    ideal = episode.frames[:, 0].astype(np.float64)
    noisy = reported[:, 0].astype(np.float64)
    taxel = int(np.argmax(ideal[episode.start, :, 0]))
    names = ("moving average 30 ms", "median 30 ms", "low-pass 15 Hz", "Savitzky-Golay 60 ms")
    signals = {
        "ideal": ideal[:, taxel, 2],
        "raw": noisy[:, taxel, 2],
        **{n: response(FILTERS[n], noisy[:, taxel, 2]) for n in names},
    }
    return [
        {"time_s": float(episode.time_s[k]), **{n: float(s[k]) for n, s in signals.items()}}
        for k in range(episode.start, len(ideal))
    ]


def timing(updates: int = 2000) -> list[Row]:
    """Wall time of the online detector for one control step, single thread."""
    rng = np.random.default_rng(0)
    places = sensor_positions()
    frames = [
        TactileFrame(
            0.0,
            TactileSource.TAXEL_ARRAY,
            places,
            1.0,
            rng.uniform(0, 1, 64),
            rng.uniform(0, 0.4, (64, 2)),
            np.ones(64, dtype=np.bool_),
        )
        for _ in range(2)
    ]
    force = FingertipForce(10.0, (0.0, 4.0))
    seen = Observation(0.0, 0.05, 0.0, force, force, (frames[0], frames[1]))
    size = len(FEATURES)
    every = Logistic(FEATURES, (0.0,) * size, (1.0,) * size, (0.1,) * size, 0.0)
    rows: list[Row] = []
    for name, scorer, filter_name in (
        ("D3, no filter", ShearDistribution(), "none"),
        ("D3, exponential", ShearDistribution(), "exponential 5 ms"),
        ("D3, median 30 ms", ShearDistribution(), "median 30 ms"),
        ("D5, exponential", every, "exponential 5 ms"),
    ):
        detector = SlipDetector(DetectorDesign(scorer, filter_name, 0.8))
        detector.update(seen, unloaded=True)
        spent = []
        for _ in range(updates):
            begun = time.perf_counter()
            detector.update(seen, carrying=True)
            spent.append(time.perf_counter() - begun)
        micro = 1e6 * np.array(spent[100:])
        rows.append(
            {
                "detector": name,
                "median_us": float(np.median(micro)),
                "p99_us": float(np.quantile(micro, 0.99)),
            }
        )
    # What an aggregate detector needs: two sums, a norm, a division, one filter.
    chosen = FILTERS["exponential 5 ms"]()
    spent = []
    for _ in range(updates):
        begun = time.perf_counter()
        total = chosen.update(
            np.array([[f.normal_n.sum(), *f.shear_n.sum(axis=0)] for f in frames])
        )
        _ = (np.linalg.norm(total[:, 1:], axis=1) / total[:, 0]).mean() > 0.4
        spent.append(time.perf_counter() - begun)
    micro = 1e6 * np.array(spent[100:])
    rows.append(
        {
            "detector": "D1 alone, exponential",
            "median_us": float(np.median(micro)),
            "p99_us": float(np.quantile(micro, 0.99)),
        }
    )
    return rows


def run(output: Path, workers: int | None = None, recordings: Path = RECORDINGS) -> None:
    tactile = _on_tactile_signals(recordings, workers)
    blank = dict.fromkeys(characterise("none"), None)
    rows = [
        {**(characterise(n) if n in FILTERS else {**blank, "filter": n}), **tactile[n]}
        for n in itertools.chain(FILTERS, SPATIAL_FILTERS)
    ]
    write_csv(output / "filters.csv", rows)
    write_csv(output / "filter_example.csv", example_signals(recordings))
    spent = timing()
    write_csv(output / "detector_timing.csv", spent)
    write_summary(
        output / "signal_processing_summary.json",
        {str(r["detector"]): f"{r['median_us']:.0f} us" for r in spent},
    )
