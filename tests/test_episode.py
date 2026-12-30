from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tactile_intelligence.config import ControllerKind, ExperimentConfig, load_config
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.experiments.episode import (
    EpisodeInterruptedError,
    EpisodeResult,
    run_episode,
)
from tactile_intelligence.experiments.metrics import Outcome
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.experiments.trace import Trace

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture(scope="module")
def stable() -> EpisodeResult:
    return run_episode(load_config(CONFIGS / "stable_grasp.toml"))


def test_stable_grasp_is_lifted_held_and_released(stable: EpisodeResult) -> None:
    trace, metrics = stable.trace, stable.metrics
    assert metrics.outcome is Outcome.HELD
    assert metrics.slip_time_s is None
    assert metrics.drop_time_s is None
    # In-hand motion stays far below the 1 mm slip threshold.
    assert metrics.max_displacement_m < 1e-5
    hold = trace["phase"] == Phase.HOLD
    height = trace["truth/object_position_m"][:, 2]
    assert height[hold][-1] - height[0] == pytest.approx(0.10, abs=2e-3)
    assert not trace["truth/support_normal_n"][hold].any()
    # Released: the object is back on the support and the pads are clear.
    assert trace["truth/support_normal_n"][-1] > 0
    assert not trace["truth/pad_normal_n"][-1].any()


@pytest.mark.parametrize("kind", ["c0_fixed", "c1_force"])
def test_insufficient_force_drops_the_object(kind: ControllerKind) -> None:
    config = load_config(CONFIGS / "object_drop.toml")
    controller = dataclasses.replace(config.controller, kind=kind)
    metrics = run_episode(dataclasses.replace(config, controller=controller)).metrics
    assert metrics.outcome is Outcome.DROPPED
    assert metrics.slip_time_s is not None
    assert metrics.drop_time_s is not None
    assert metrics.slip_time_s < metrics.drop_time_s
    assert metrics.hold_force_error_n is None
    assert metrics.max_friction_utilisation == pytest.approx(1.0, abs=1e-6)


def test_a_gripper_that_never_reaches_the_object_did_not_grasp() -> None:
    base = ExperimentConfig()
    config = dataclasses.replace(base, sequence=dataclasses.replace(base.sequence, grasp_s=0.02))
    assert run_episode(config).metrics.outcome is Outcome.NOT_GRASPED


def test_disturbance_reaches_the_object_and_is_rejected() -> None:
    result = run_episode(load_config(CONFIGS / "disturbed_hold.toml"))
    wrench = result.trace["truth/external_wrench"]
    assert wrench[:, 2].min() == pytest.approx(-6.0, abs=1e-3)
    assert result.metrics.outcome is Outcome.HELD


def test_repeated_episodes_are_bitwise_identical(stable: EpisodeResult) -> None:
    again = run_episode(stable.config)
    assert again.trace.digest == stable.trace.digest
    assert again.metrics == stable.metrics


def test_reset_restores_a_used_environment(stable: EpisodeResult) -> None:
    environment = GripperBench(stable.config)
    run_episode(stable.config, environment)
    assert run_episode(stable.config, environment).trace.digest == stable.trace.digest


def test_a_fresh_process_reproduces_the_trace(stable: EpisodeResult) -> None:
    program = (
        "import sys; from pathlib import Path;"
        "from tactile_intelligence.config import load_config;"
        "from tactile_intelligence.experiments.episode import run_episode;"
        "print(run_episode(load_config(Path(sys.argv[1]))).trace.digest)"
    )
    output = subprocess.run(
        [sys.executable, "-c", program, str(CONFIGS / "stable_grasp.toml")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert output.stdout.strip() == stable.trace.digest


def test_trace_survives_a_save_and_load(stable: EpisodeResult, tmp_path: Path) -> None:
    stable.trace.save(tmp_path / "trace.npz")
    loaded = Trace.load(tmp_path / "trace.npz")
    assert loaded.digest == stable.trace.digest
    assert np.isfinite(loaded["obs/normal_n"]).all()


def test_an_interrupted_episode_returns_no_result() -> None:
    steps = iter([True] * 900 + [False])
    with pytest.raises(EpisodeInterruptedError):
        run_episode(ExperimentConfig(), on_step=lambda: next(steps))
