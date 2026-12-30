from __future__ import annotations

import numpy as np
import pytest

from tactile_intelligence.config import ExperimentConfig, ObjectConfig, PartConfig
from tactile_intelligence.simulation.model import OBJECT, build_model
from tactile_intelligence.simulation.objects import mass_properties

COMPOUND = ObjectConfig(
    "compound",
    (0.06, 0.08, 0.06),
    mass_kg=1.2,
    parts=(
        PartConfig("cuboid", (0.06, 0.08, 0.02), (0.0, 0.0, -0.02), 0.6),
        PartConfig("cylinder", (0.03, 0.05), (0.01, 0.02, 0.0), 0.3, axis="x"),
        PartConfig("sphere", (0.02,), (0.0, -0.03, 0.02), 0.1),
    ),
)


def test_compound_mass_properties_match_mujocos_own() -> None:
    """Compare the parallel-axis sum with what MuJoCo infers from the same geoms."""
    import mujoco

    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name=OBJECT)
    body.add_freejoint()
    kinds = {
        "cuboid": mujoco.mjtGeom.mjGEOM_BOX,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    }
    for part in COMPOUND.parts:
        half = [s / 2 for s in part.size_m]
        geom = body.add_geom(type=kinds[part.shape], size=half + [0] * (3 - len(half)))
        geom.pos, geom.mass = part.position_m, part.mass_fraction * COMPOUND.mass_kg
        if part.axis == "x":
            geom.quat = [0.5**0.5, 0, 0.5**0.5, 0]
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rotation = data.ximat[1].reshape(3, 3)
    centre, inertia = mass_properties(COMPOUND)
    assert centre == pytest.approx(model.body(OBJECT).ipos, abs=1e-12)
    expected = rotation @ np.diag(model.body(OBJECT).inertia) @ rotation.T
    assert inertia == pytest.approx(expected, abs=1e-12)


def test_compound_properties_reach_the_compiled_model() -> None:
    model = build_model(ExperimentConfig(object=COMPOUND))
    centre, inertia = mass_properties(COMPOUND)
    assert model.body(OBJECT).mass[0] == pytest.approx(1.2)
    assert model.body(OBJECT).ipos == pytest.approx(centre)
    assert sorted(model.body(OBJECT).inertia) == pytest.approx(sorted(np.linalg.eigvalsh(inertia)))


def test_shifted_centre_of_mass_keeps_the_central_moments() -> None:
    shifted = ObjectConfig(centre_of_mass_shift_m=(0.0, 0.01, -0.005))
    centre, inertia = mass_properties(shifted)
    assert centre == pytest.approx([0, 0.01, -0.005])
    assert inertia == pytest.approx(mass_properties(ObjectConfig())[1])


@pytest.mark.parametrize(
    "changes",
    [
        {"shape": "compound", "size_m": (0.05, 0.05, 0.05)},
        {"parts": COMPOUND.parts},
        {
            "shape": "compound",
            "size_m": (0.05, 0.05, 0.05),
            "parts": (PartConfig("sphere", (0.05,), (0.0, 0.0, 0.0), 0.9),),
        },
    ],
)
def test_inconsistent_compounds_are_rejected(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ObjectConfig(**changes)  # type: ignore[arg-type]
