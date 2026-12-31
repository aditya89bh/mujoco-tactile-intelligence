"""The laboratory's appearance, its example tasks and what the media code computes."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tactile_intelligence.cli import main
from tactile_intelligence.config import ManipulationConfig, load_manipulation
from tactile_intelligence.environments.panda_cell import PandaCell
from tactile_intelligence.experiments.manipulation import CARRY, Status, run_manipulation
from tactile_intelligence.laboratory_media import _Plots, in_hand_displacement_mm
from tactile_intelligence.simulation.decoration import CAMERAS, VISUAL_GROUP
from tactile_intelligence.simulation.laboratory import build_cell_spec
from tactile_intelligence.simulation.library import LIBRARY
from tactile_intelligence.studies import laboratory_figures

EXAMPLES = Path(__file__).parents[1] / "configs/laboratory"


@pytest.mark.parametrize("name", LIBRARY)
def test_decoration_has_no_mass_and_no_contacts(name: str) -> None:
    config = ManipulationConfig()
    episode = dataclasses.replace(config.episode, object=LIBRARY[name])
    config = dataclasses.replace(config, episode=episode)
    plain, full = (build_cell_spec(config, visuals=v).compile() for v in (False, True))
    visual = full.geom_group == VISUAL_GROUP
    assert visual.sum() > 150
    assert not (full.geom_contype[visual] | full.geom_conaffinity[visual]).any()
    assert (full.geom_contype > 0).sum() == (plain.geom_contype > 0).sum()
    np.testing.assert_array_equal(plain.body_mass, full.body_mass)
    np.testing.assert_array_equal(plain.body_inertia, full.body_inertia)


def test_every_viewpoint_exists() -> None:
    model = PandaCell(ManipulationConfig(), visuals=True).model
    names = {model.camera(i).name for i in range(model.ncam)}
    assert names >= {*CAMERAS, "top", "gripper"}
    assert model.nlight == 3


def test_decoration_stays_clear_of_the_moving_arm() -> None:
    """Collision hulls of the robot never enter the equipment around the example task."""
    config = load_manipulation(EXAMPLES / "pick_and_place.toml")
    cell = PandaCell(config, visuals=True)
    model, data = cell.model, cell.data
    gantry = [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] == 0
        and model.geom_group[g] == VISUAL_GROUP
        and model.geom_pos[g][2] > 0.3
        and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
    ]
    links = [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] > 0 and model.geom_contype[g] and model.geom_group[g] == 3
    ]
    assert gantry
    assert links
    closest, step = np.inf, 0

    def on_step() -> bool:
        nonlocal closest, step
        if step % 250 == 0:
            for a in gantry:
                for b in links:
                    closest = min(closest, mujoco.mj_geomDistance(model, data, a, b, 1.0, None))
        step += 1
        return True

    assert run_manipulation(config, cell, on_step).status is Status.COMPLETED
    assert closest > 0.05


@pytest.mark.parametrize(
    ("name", "status"),
    [("disturbance_held", Status.COMPLETED), ("disturbance_drop", Status.DROPPED)],
)
def test_example_tasks_end_as_described(name: str, status: Status) -> None:
    result = run_manipulation(load_manipulation(EXAMPLES / f"{name}.toml"))
    assert result.status is status
    assert result.returned_home
    assert result.trace is not None
    # The rig touched the object while the arm held it.
    held = np.isin(result.trace["phase"], CARRY)
    assert result.trace["truth/support_normal_n"][held].max() > 1.0


def test_plots_reveal_the_trace_up_to_the_present(capsys: pytest.CaptureFixture[str]) -> None:
    path = EXAMPLES / "disturbance_held.toml"
    result = run_manipulation(load_manipulation(path))
    assert result.trace is not None
    shift = in_hand_displacement_mm(result.trace)
    assert np.isnan(shift[0])
    assert np.nanmax(shift) < 1.0
    plots = _Plots(result, (480, 420))
    begin, end = plots.at(0), plots.at(10**9)
    assert begin.shape == end.shape == (420, 480, 3)
    assert (begin != end).any()
    # The command line runs the same task.
    assert main(["lab", str(path)]) == 0
    assert "status: completed" in capsys.readouterr().out


def test_figures_are_drawn_from_the_committed_results(tmp_path: Path) -> None:
    laboratory_figures.run(Path(__file__).parents[1] / "results/phase_02", tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 4


def test_only_the_compliant_fingertip_lets_an_off_centre_object_turn() -> None:
    from tactile_intelligence.laboratory_media import in_hand_turn_deg

    largest = {}
    for pads in ("rigid", "compliant"):
        config = load_manipulation(Path(f"configs/laboratory/offcentre_{pads}.toml"))
        result = run_manipulation(config)
        assert result.trace is not None
        largest[pads] = float(np.nanmax(in_hand_turn_deg(result.trace)))
    assert largest["rigid"] < 0.01
    assert largest["compliant"] == pytest.approx(18.4, abs=1.0)
