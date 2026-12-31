from __future__ import annotations

import ast
import itertools
from pathlib import Path

import pytest

from tactile_intelligence.config import ControllerConfig, GripperConfig
from tactile_intelligence.controllers import (
    FixedEffortController,
    ForceController,
    build_controller,
)
from tactile_intelligence.interfaces import FingertipForce, GripMode, GripRequest, Observation

PACKAGE = Path(__file__).parents[1] / "src/tactile_intelligence"
GRIP = GripRequest(GripMode.GRIP, 10.0)
OPEN = GripRequest(GripMode.OPEN, 10.0)


def seen(normal_n: float, right_n: float | None = None) -> Observation:
    right = normal_n if right_n is None else right_n
    return Observation(
        0.0, 0.05, 0.0, FingertipForce(normal_n, (0, 0)), FingertipForce(right, (0, 0))
    )


def test_c0_ignores_the_measured_force() -> None:
    controller = FixedEffortController()
    assert {controller.update(seen(f), GRIP) for f in (0.0, 5.0, 50.0)} == {10.0}
    assert controller.update(seen(5.0), OPEN) < 0


def test_c1_approaches_gently_until_both_fingers_touch() -> None:
    controller = ForceController(ControllerConfig(kind="c1_force"), 60.0)
    assert controller.update(seen(0.0), GRIP) == 4.0
    assert controller.update(seen(3.0, 0.1), GRIP) == 4.0


def test_c1_ramps_the_setpoint_at_the_configured_rate() -> None:
    config = ControllerConfig(
        kind="c1_force", kp=0.0, ki_per_s=0.0, force_rate_n_s=100.0, setpoint_taper_s=0.002
    )
    controller = ForceController(config, 60.0)
    efforts = [controller.update(seen(2.0), GRIP) for _ in range(60)]
    assert efforts[0] == pytest.approx(2.2)
    assert efforts[9] == pytest.approx(4.0)
    assert efforts[-1] == pytest.approx(10.0)


def test_c1_setpoint_tapers_into_the_target() -> None:
    config = ControllerConfig(
        kind="c1_force", kp=0.0, ki_per_s=0.0, force_rate_n_s=100.0, setpoint_taper_s=0.05
    )
    controller = ForceController(config, 60.0)
    efforts = [controller.update(seen(2.0), GRIP) for _ in range(300)]
    steps = [b - a for a, b in itertools.pairwise(efforts)]
    assert max(steps) == pytest.approx(0.2)
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(steps))
    assert efforts[-1] == pytest.approx(10.0, abs=1e-3)
    assert max(efforts) <= 10.0


@pytest.mark.parametrize(("gain", "friction"), [(0.7, 0.3), (1.0, 0.0), (1.3, -0.3)])
def test_c1_removes_gain_error_and_drive_friction(gain: float, friction: float) -> None:
    """Against a first-order plant the integrator reaches the target exactly."""
    config = ControllerConfig(kind="c1_force")
    controller = ForceController(config, 60.0)
    force = 2.0
    for _ in range(1000):
        effort = controller.update(seen(force), GRIP)
        force += 0.3 * (gain * effort - friction - force)
    assert force == pytest.approx(10.0, abs=1e-3)


def test_c1_saturates_without_winding_up() -> None:
    controller = ForceController(ControllerConfig(kind="c1_force"), 12.0)
    for _ in range(5000):
        assert 0.0 <= controller.update(seen(1.0), GRIP) <= 12.0
    # With a wound-up integrator the effort would stay at its limit for seconds.
    recovery = [controller.update(seen(12.0), GRIP) for _ in range(50)]
    assert recovery[-1] < 11.0


def test_c1_restarts_after_losing_contact_and_after_opening() -> None:
    controller = ForceController(ControllerConfig(kind="c1_force"), 60.0)
    for _ in range(200):
        controller.update(seen(5.0), GRIP)
    assert controller.update(seen(0.0), GRIP) == 4.0
    assert controller.update(seen(5.0), OPEN) < 0
    first = controller.update(seen(5.0), GRIP)
    controller.reset()
    assert controller.update(seen(5.0), GRIP) == first


def test_factory_builds_the_configured_baseline() -> None:
    gripper = GripperConfig()
    assert isinstance(build_controller(ControllerConfig(), gripper), FixedEffortController)
    force = build_controller(ControllerConfig(kind="c1_force"), gripper)
    assert isinstance(force, ForceController)


# Detectors read observations only. Controllers may use these three, so they obey the same rule.
# ``detection.evaluation`` works with true labels and stays out of reach.
DETECTION = ("filters", "features", "detectors")


@pytest.mark.parametrize(
    "path",
    [
        *sorted((PACKAGE / "controllers").glob("*.py")),
        *(PACKAGE / "detection" / f"{name}.py" for name in DETECTION),
        PACKAGE / "interfaces.py",
    ],
    ids=lambda p: p.name,
)
def test_controllers_cannot_reach_the_simulator(path: Path) -> None:
    """Only configuration, observation types and detectors, which obey this rule too."""
    imported = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    allowed = (
        "tactile_intelligence.config",
        "tactile_intelligence.interfaces",
        *(f"tactile_intelligence.detection.{name}" for name in DETECTION),
    )
    for name in imported:
        assert name != "mujoco"
        if name.startswith("tactile_intelligence"):
            assert name in allowed or name.startswith("tactile_intelligence.controllers")
