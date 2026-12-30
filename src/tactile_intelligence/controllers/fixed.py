"""C0: fixed gripping force, commanded open loop."""

from __future__ import annotations

from tactile_intelligence.interfaces import GripMode, GripRequest, Observation

OPENING_EFFORT_N = 4.0


class FixedEffortController:
    """Commands the target force as effort and never looks at the force signal.

    Actuator gain error and drive friction therefore appear directly in the
    contact force.
    """

    def reset(self) -> None:
        """C0 has no state."""

    def update(self, observation: Observation, request: GripRequest) -> float:
        return request.target_force_n if request.mode is GripMode.GRIP else -OPENING_EFFORT_N
