"""Sensor sources, the error pipeline, derived estimates and the privileged boundary."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from helpers import config_for, grasp_and_lift

from tactile_intelligence.analysis.tactile import estimate_contact, shear_utilisation
from tactile_intelligence.config import FingertipConfig, SensorErrorConfig, TactileConfig
from tactile_intelligence.interfaces import FloatArray, TactileFrame, TactileSource
from tactile_intelligence.sensors.errors import SensorErrors

SMALL = FingertipConfig(taxels=6)
COUNT = 400


def frame(time_s: float, normal: float | FloatArray, shear: float = 0.0) -> TactileFrame:
    return TactileFrame(
        time_s=time_s,
        source=TactileSource.TAXEL_ARRAY,
        positions_m=np.zeros((COUNT, 2)),
        element_area_m2=1e-6,
        normal_n=np.broadcast_to(np.asarray(normal, dtype=np.float64), (COUNT,)).copy(),
        shear_n=np.full((COUNT, 2), shear),
        valid=np.ones(COUNT, dtype=np.bool_),
    )


def respond(normals: Any, shear: float = 0.0, **errors: Any) -> list[TactileFrame]:
    """Reported frames for a series of uniform loads, 1 ms apart."""
    sensor = SensorErrors(SensorErrorConfig(**errors), COUNT, 0)
    reported = []
    for step, normal in enumerate(normals):
        true = frame(step * 1e-3, normal, shear)
        sensor.advance(true)
        reported.append(sensor.latest(true))
    return reported


def test_ideal_mode_changes_nothing() -> None:
    for step, reading in enumerate(respond([0.0, 0.3, 0.123456789], shear=0.05)):
        assert reading.time_s == step * 1e-3
        assert reading.valid.all()
    assert (reading.normal_n == 0.123456789).all()
    assert (reading.shear_n == 0.05).all()


def test_noise_and_bias_have_the_stated_spread() -> None:
    noisy = respond([1.0] * 200, noise_n=0.01)
    samples = np.array([r.normal_n for r in noisy]) - 1.0
    assert samples.mean() == pytest.approx(0, abs=2e-4)
    assert samples.std() == pytest.approx(0.01, rel=0.02)
    biased = respond([1.0] * 2, bias_n=0.02)
    assert (biased[0].normal_n == biased[1].normal_n).all()
    assert (biased[0].normal_n - 1).std() == pytest.approx(0.02, rel=0.15)


def test_gain_crosstalk_and_drift() -> None:
    gain = respond([1.0, 2.0], gain_error=0.05)
    assert gain[1].normal_n == pytest.approx(2 * gain[0].normal_n)
    assert (gain[0].normal_n - 1).std() == pytest.approx(0.05, rel=0.15)
    crossed = respond([2.0], shear=0.1, crosstalk=0.03)[0]
    assert crossed.shear_n == pytest.approx(0.16)
    assert crossed.normal_n == pytest.approx(2.0)
    drift = respond([1.0] * 1001, drift_n_s=0.01)
    assert (drift[0].normal_n == 1.0).all()
    assert (drift[-1].normal_n - 1).std() == pytest.approx(0.01, rel=0.15)


def test_saturation_and_resolution() -> None:
    clipped = respond([5.0], shear=-2.0, saturation_normal_n=3.0, saturation_shear_n=1.0)[0]
    assert (clipped.normal_n == 3.0).all()
    assert (clipped.shear_n == -1.0).all()
    assert respond([0.1234], resolution_n=0.01)[0].normal_n[0] == pytest.approx(0.12)


def test_hysteresis_loop_has_the_stated_width_and_no_offset_in_size() -> None:
    up = np.linspace(0, 1, 101)
    reported = np.array([r.normal_n[0] for r in respond([*up, *up[::-1]], hysteresis_n=0.02)])
    assert reported[50] == pytest.approx(0.48)
    assert reported[151] == pytest.approx(0.52)
    assert reported[100] == pytest.approx(0.98)


def test_sampling_holds_and_delay_shifts() -> None:
    held = respond(np.arange(10.0), period_s=0.004)
    assert [r.normal_n[0] for r in held] == [0, 0, 0, 0, 4, 4, 4, 4, 8, 8]
    late = respond(np.arange(10.0), delay_s=0.003)
    assert not late[2].valid.any()
    assert [r.normal_n[0] for r in late[3:]] == list(range(7))
    # The stamp is the time of sampling, so the host can see the age.
    assert late[9].time_s == pytest.approx(0.006)


def test_dropout_keeps_the_last_value_and_marks_it() -> None:
    reported = respond(np.arange(1.0, 101.0), dropout=0.2)
    lost = np.array([~r.valid for r in reported])
    assert lost.mean() == pytest.approx(0.2, abs=0.01)
    before, now = reported[-2], reported[-1]
    assert (now.normal_n[now.valid] == 100.0).all()
    assert (now.normal_n[~now.valid] == before.normal_n[~now.valid]).all()


def test_errors_repeat_exactly_for_a_seed_and_differ_between_seeds() -> None:
    first, again, other = (
        respond([1.0] * 5, noise_n=0.01, bias_n=0.01, dropout=0.1, seed=s)[-1].normal_n
        for s in (3, 3, 4)
    )
    assert (first == again).all()
    assert (first != other).any()


def test_reset_restores_the_sensor() -> None:
    sensor = SensorErrors(SensorErrorConfig(noise_n=0.1, hysteresis_n=0.1), COUNT, 1)
    runs = []
    for _ in range(2):
        for step in range(5):
            sensor.advance(frame(step * 1e-3, float(step)))
        runs.append(sensor.latest(frame(0, 0)).normal_n)
        sensor.reset()
    assert (runs[0] == runs[1]).all()


def test_estimates_state_what_they_assume() -> None:
    reading = TactileFrame(
        time_s=0.0,
        source=TactileSource.TAXEL_ARRAY,
        positions_m=np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 5.0]]) * 1e-3,
        element_area_m2=2e-6,
        normal_n=np.array([1.0, 3.0, 9.0]),
        shear_n=np.array([[0.3, 0.4], [0.0, 0.3], [0.0, 0.0]]),
        valid=np.array([True, True, False]),
    )
    estimate = estimate_contact(reading)
    assert estimate.pressure_pa == pytest.approx([5e5, 1.5e6, 0])
    assert estimate.contact_area_m2 == pytest.approx(4e-6)
    assert estimate.centre_m == pytest.approx([0.5e-3, 0])
    assert reading.total.normal_n == 4.0
    assert shear_utilisation(reading)[:2] == pytest.approx([0.5, 0.1])
    assert np.isnan(shear_utilisation(reading)[2])
    empty = estimate_contact(reading, threshold_n=100.0)
    assert np.isnan(empty.centre_m).all()


def test_a_taxel_array_needs_a_compliant_fingertip() -> None:
    with pytest.raises(ValueError, match="compliant fingertip"):
        config_for("cuboid", tactile=TactileConfig())


@pytest.mark.physics
@pytest.mark.parametrize("source", ["load_cell", "brush_model"])
def test_model_based_sources_work_on_rigid_pads_without_touching_the_physics(
    source: Any,
) -> None:
    runs = []
    for tactile in (None, TactileConfig(source=source)):
        config = config_for("cuboid", tactile=tactile, object={"mass_kg": 0.3})
        *_, (bench, _) = grasp_and_lift(config, 8.0, steps=1200)
        runs.append(np.array(bench.data.qpos))
    assert (runs[0] == runs[1]).all()
    observation = bench.observe()
    assert observation.tactile is not None
    for reading, cell in zip(
        observation.tactile, (observation.left, observation.right), strict=True
    ):
        assert reading.source == source
        assert reading.total.normal_n == pytest.approx(cell.normal_n)
        assert reading.total.shear_n == pytest.approx(cell.shear_n, abs=1e-6)


@pytest.mark.physics
def test_sensor_errors_change_readings_and_never_the_physics() -> None:
    errors = SensorErrorConfig(noise_n=0.02, bias_n=0.01, period_s=0.01, delay_s=0.005)
    ends, readings = [], []
    for tactile in (None, TactileConfig(errors=errors)):
        config = config_for("cuboid", fingertip=SMALL, tactile=tactile)
        *_, (bench, _) = grasp_and_lift(config, 8.0, steps=700)
        ends.append(np.array(bench.data.qpos))
        tactile_frames = bench.observe().tactile
        assert tactile_frames is not None
        readings.append(tactile_frames[0].normal_n)
    assert (ends[0] == ends[1]).all()
    assert np.abs(readings[0] - readings[1]).max() > 1e-3
