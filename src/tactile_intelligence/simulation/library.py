"""Representative industrial objects, next to the three test shapes of Phase 01.

Masses and friction coefficients are plausible round numbers, not measurements. Every
object is rigid: a cardboard box here does not dent and a bottle does not slosh. Use
``dataclasses.replace`` to change mass, friction, inertia or geometry.
"""

from __future__ import annotations

from tactile_intelligence.config import ObjectConfig, PartConfig

LIBRARY: dict[str, ObjectConfig] = {
    "cuboid": ObjectConfig("cuboid", (0.05, 0.05, 0.08)),
    "cylinder": ObjectConfig("cylinder", (0.05, 0.09)),
    "sphere": ObjectConfig("sphere", (0.05,)),
    # Milled aluminium block with a turned boss.
    "machined_part": ObjectConfig(
        "compound",
        (0.05, 0.07, 0.07),
        mass_kg=0.53,
        friction=0.35,
        parts=(
            PartConfig("cuboid", (0.05, 0.07, 0.05), (0.0, 0.0, -0.010), 0.9),
            PartConfig("cylinder", (0.036, 0.02), (0.0, 0.0, 0.025), 0.1),
        ),
    ),
    "carton": ObjectConfig("cuboid", (0.06, 0.09, 0.08), mass_kg=0.18, friction=0.45),
    # Tub with a rim wider than the body: the pads meet the body below it.
    "container": ObjectConfig(
        "compound",
        (0.07, 0.084, 0.08),
        mass_kg=0.25,
        friction=0.30,
        parts=(
            PartConfig("cuboid", (0.066, 0.08, 0.07), (0.0, 0.0, -0.005), 0.92),
            PartConfig("cuboid", (0.07, 0.084, 0.01), (0.0, 0.0, 0.035), 0.08),
        ),
    ),
    "bottle": ObjectConfig(
        "compound",
        (0.062, 0.062, 0.13),
        mass_kg=0.50,
        friction=0.45,
        parts=(
            PartConfig("cylinder", (0.062, 0.085), (0.0, 0.0, -0.0225), 0.90),
            PartConfig("cylinder", (0.045, 0.015), (0.0, 0.0, 0.0275), 0.06),
            PartConfig("cylinder", (0.028, 0.03), (0.0, 0.0, 0.050), 0.04),
        ),
    ),
    # Cast bracket: base plate, off-centre web and a cross-bored lug.
    "bracket": ObjectConfig(
        "compound",
        (0.05, 0.08, 0.07),
        mass_kg=0.55,
        friction=0.40,
        parts=(
            PartConfig("cuboid", (0.05, 0.08, 0.02), (0.0, 0.0, -0.025), 0.395),
            PartConfig("cuboid", (0.05, 0.04, 0.05), (0.0, -0.005, 0.010), 0.494),
            PartConfig("cylinder", (0.024, 0.05), (0.0, 0.028, -0.003), 0.111, axis="x"),
        ),
    ),
    # A housing with its heavy component at one end.
    "unbalanced_housing": ObjectConfig(
        "cuboid",
        (0.05, 0.09, 0.08),
        mass_kg=0.40,
        friction=0.50,
        centre_of_mass_shift_m=(0.0, 0.018, -0.010),
    ),
}
