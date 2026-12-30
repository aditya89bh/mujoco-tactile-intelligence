"""Grip controllers. This package must not import MuJoCo or privileged types."""

from tactile_intelligence.config import ControllerConfig, GripperConfig
from tactile_intelligence.controllers.fixed import FixedEffortController
from tactile_intelligence.controllers.force import ForceController
from tactile_intelligence.interfaces import GripController


def build_controller(config: ControllerConfig, gripper: GripperConfig) -> GripController:
    """Create the configured baseline."""
    if config.kind == "c0_fixed":
        return FixedEffortController()
    return ForceController(config, max_effort_n=gripper.max_force_n)


__all__ = ["FixedEffortController", "ForceController", "build_controller"]
