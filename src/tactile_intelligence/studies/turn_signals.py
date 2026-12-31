"""What turning looks like to a fingertip, beside the same grasp pulled straight.

Demonstrations, not a benchmark: the same grip and the same share of the friction limit,
once as a force, once as a moment, once as both. Columns starting with ``obs_`` come from
the ideal taxels, all others from the simulation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tactile_intelligence.analysis.partial_slip import winkler_contact
from tactile_intelligence.analysis.rotation import moment_capacity
from tactile_intelligence.config import (
    ControllerConfig,
    DisturbanceConfig,
    ExperimentConfig,
    FingertipConfig,
    GripperConfig,
    ObjectConfig,
    ObjectShape,
    SequenceConfig,
)
from tactile_intelligence.detection.features import ALL_FEATURES
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.slip_dataset import reported_frames
from tactile_intelligence.experiments.turn_dataset import TurnEpisode, record_turn
from tactile_intelligence.experiments.turn_scenarios import (
    Turning,
    TurnScenario,
    effective_radius,
)
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.slip_features import CONDITIONS, extract, sensor_positions

GRIP_N, FRICTION, MASS_KG = 10.0, 0.5, 0.1
SIZES: dict[ObjectShape, tuple[float, ...]] = {
    "cuboid": (0.05, 0.05, 0.08),
    "cylinder": (0.05, 0.08),
    "sphere": (0.05,),
}
# Direction in the plane of force and moment, as shares of their own limits.
LOADS = {"force": 0.0, "force and moment": math.pi / 4, "moment": math.pi / 2}
PROFILES = {"slow": ("ramp", 1.6, 1.3), "sudden": ("step", 0.3, 1.2)}
SHOWN_FEATURES = (
    "ratio",
    "uniformity",
    "limit_use",
    "moment_ratio",
    "mobilised",
    "moment_use",
    "even_use",
    "cell_moment",
    "centre_shift",
    "active_change",
    "ratio_asymmetry",
)
SNAPSHOTS = (0.5, 0.8, 0.95)


def signal_case(shape: ObjectShape, load: str, profile: str) -> TurnScenario:
    kind, duration, level = PROFILES[profile]
    skin = FingertipConfig()
    obj = ObjectConfig(shape, SIZES[shape], MASS_KG, FRICTION)
    radius, _ = winkler_contact(GRIP_N, effective_radius(skin, obj), skin.normal_stiffness_n_m3)
    weight, limit = MASS_KG * 9.81, 2 * FRICTION * GRIP_N
    pull = max(0.0, level * limit * math.cos(LOADS[load]) - weight)
    moment = level * 2 * moment_capacity(GRIP_N, FRICTION, radius) * math.sin(LOADS[load])
    if load == "moment":
        pull = 0.0
    config = ExperimentConfig(
        name=f"{shape}-{load}-{profile}",
        object=obj,
        gripper=GripperConfig(friction_loss_n=0.0),
        controller=ControllerConfig(target_force_n=GRIP_N),
        sequence=SequenceConfig(
            settle_s=0.05, grasp_s=0.6, lift_s=0.6, hold_s=2.0, release_s=0.05
        ),
        disturbances=(
            DisturbanceConfig(0.2, duration, (0.0, 0.0, -pull), (moment, 0.0, 0.0), kind),  # type: ignore[arg-type]
        ),
        fingertip=skin,
    )
    return TurnScenario(config, Turning.COMBINED)


def _lead(earlier: float, later: float) -> float | None:
    value = 1e3 * (later - earlier)
    return value if math.isfinite(value) else None


def _first(mask: np.ndarray, times: np.ndarray, start_s: float) -> float:
    found = np.flatnonzero(mask & (times >= start_s))
    return float(times[found[0]]) if found.size else math.nan


def describe(episode: TurnEpisode, load: str, profile: str) -> Row:
    """When the stages of slip come, relative to gross slip and to losing the object."""
    time = episode.time_s
    begin = 0.05 + 0.6 + 0.6 + 0.2
    events = episode.events
    partial = _first(episode.slipped_fraction >= 0.1, time, begin)
    half = _first(episode.slipped_fraction >= 0.5, time, begin)
    near = _first(episode.utilisation >= 0.8, time, begin)
    at = episode.turn_rad, episode.displacement_m
    gross = events.gross_s
    row = round(gross / 0.002) if math.isfinite(gross) else -1
    reading = _moment(episode, "ideal") - episode.moment_n_m
    carried = slice(episode.start, round(min(events.scored_until_s, time[-1]) / 0.002))
    noisy = _moment(episode, "moderate") - episode.moment_n_m
    largest = float(np.abs(episode.moment_n_m[carried]).max())
    return {
        "shape": episode.shape,
        "load": load,
        "profile": profile,
        "partial_to_gross_ms": _lead(partial, gross),
        "half_slid_to_gross_ms": _lead(half, gross),
        "mobilised_80_to_gross_ms": _lead(near, gross),
        "mobilised_80_to_failure_ms": _lead(near, events.failure_s),
        "gross_to_failure_ms": _lead(gross, events.failure_s),
        "turn_at_gross_mrad": 1e3 * abs(float(at[0][row])),
        "shift_at_gross_um": 1e6 * float(at[1][row]),
        "largest_moment_mnm": 1e3 * largest,
        # Relative to a real moment only.
        "moment_error_ideal": None if load == "force" else _spread(reading[carried]) / largest,
        "moment_error_moderate": None if load == "force" else _spread(noisy[carried]) / largest,
    }


def _spread(error: np.ndarray) -> float:
    return float(np.sqrt((error**2).mean()))


def _moment(episode: TurnEpisode, condition: str) -> np.ndarray:
    """Moment (N m) of each fingertip as a sensor would report it."""

    frames, _ = reported_frames(episode, CONDITIONS[condition].errors)
    places = sensor_positions()
    shear = frames[..., 1:].astype(np.float64)
    return np.asarray((places[:, 0] * shear[..., 1] - places[:, 1] * shear[..., 0]).sum(axis=-1))


def series(episode: TurnEpisode, load: str, every: int = 5) -> list[Row]:
    """The slow ramp over time, every 10 ms: sensor quantities and privileged ones."""
    features = extract([episode], CONDITIONS["ideal"], ["none"], rotational=True)["none"][0]
    frames = episode.frames.astype(np.float64)
    skin = FingertipConfig()
    stiffness = skin.shear_stiffness_n_m3 * (0.02 / skin.taxels) ** 2
    moment = _moment(episode, "ideal")
    rows: list[Row] = []
    until = round(min(episode.events.scored_until_s + 0.1, episode.time_s[-1]) / 0.002)
    for step in range(episode.start, until, every):
        frame = frames[step]
        stretched = np.linalg.norm(frame[..., 1:], axis=-1)[frame[..., 0] > 0.02] / stiffness
        values = features[step - episode.start]
        rows.append(
            {
                "shape": episode.shape,
                "load": load,
                "time_s": float(episode.time_s[step]),
                "mobilised": float(episode.utilisation[step]),
                "slipped_fraction": float(episode.slipped_fraction[step]),
                "sliding_fraction": float(
                    episode.sliding[step].sum() / max(1, (frame[..., 0] > 1e-6).sum())
                ),
                "turn_mrad": 1e3 * float(episode.turn_rad[step]),
                "shift_um": 1e6 * float(episode.displacement_m[step]),
                "contact_moment_mnm": 1e3 * float(np.abs(episode.moment_n_m[step]).mean()),
                # The pads face each other, so their moments have opposite signs.
                "obs_moment_mnm": 1e3 * float(np.abs(moment[step]).mean()),
                "obs_shear_n": float(np.linalg.norm(frame[..., 1:].sum(axis=1), axis=-1).mean()),
                "obs_active_taxels": float((frame[..., 0] > 0.02).sum(axis=1).mean()),
                "obs_patch_stretch_um": 1e6 * float(stretched.mean()) if stretched.size else 0.0,
                **{f"obs_{n}": float(values[ALL_FEATURES.index(n)]) for n in SHOWN_FEATURES},
            }
        )
    return rows


def snapshots(episode: TurnEpisode, load: str) -> list[Row]:
    """Every taxel of the left fingertip when the ramp uses 50, 80 and 95 % of the friction."""
    rows: list[Row] = []
    places = sensor_positions()
    begin = round((0.05 + 0.6 + 0.6 + 0.2) / 0.002)
    for level in SNAPSHOTS:
        found = np.flatnonzero(episode.utilisation[begin:] >= level)
        if not found.size:
            continue
        step = begin + int(found[0])
        for index, (y, z) in enumerate(places.tolist()):
            normal, *shear = episode.frames[step, 0, index].tolist()
            rows.append(
                {
                    "load": load,
                    "mobilised": level,
                    "y_mm": 1e3 * y,
                    "z_mm": 1e3 * z,
                    "obs_normal_n": normal,
                    "obs_shear_y_n": shear[0],
                    "obs_shear_z_n": shear[1],
                    "sliding": int(episode.sliding[step, 0, index]),
                }
            )
    return rows


def _task(task: tuple[ObjectShape, str, str]) -> tuple[Row, list[Row], list[Row]]:
    shape, load, profile = task
    episode = record_turn(signal_case(shape, load, profile))
    slow = profile == "slow"
    return (
        describe(episode, load, profile),
        series(episode, load) if slow else [],
        snapshots(episode, load) if slow and shape == "cuboid" else [],
    )


def run(output: Path, workers: int | None = None) -> None:
    tasks = [(s, load, p) for p in PROFILES for s in SIZES for load in LOADS]
    done = parallel_map(_task, tasks, workers)
    stages = [d[0] for d in done]
    write_csv(output / "turn_stages.csv", stages)
    write_csv(output / "turn_series.csv", [r for d in done for r in d[1]])
    write_csv(output / "turn_snapshots.csv", [r for d in done for r in d[2]])
    write_summary(output / "turn_signals_summary.json", {"cases": len(stages)})
