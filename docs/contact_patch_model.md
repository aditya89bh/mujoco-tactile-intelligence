# Brush contact patch

An observer behind an ordinary contact. It takes the total normal force, its centre, the
tangential force and the moment about the normal, and distributes them over a grid of
independent spring bristles. Code: `BrushPatch` in `analysis/partial_slip.py`.

**It never writes to the simulation.** A test compares traces with and without it. Its
sliding states are what the model says happens inside the contact. **They are a
model-derived reference, not an observation of a physical truth.**

## Model

Pad of curvature radius `R`, bristles at `r_i`, stiffness `kn`, `ks` per bristle:

1. **Pressure.** Bristle `i` carries `max(0, kn (d + g · r_i - |r_i|² / 2R))`. Compression `d`
   and tilt `g` are solved so that the forces add up to the load and its centre.
2. **Shear.** A rigid motion `(u_y, u_z, θ)` stretches every bristle by `ks`. A bristle
   whose shear exceeds `μ N_i` slides and keeps shear `μ N_i` along its direction.
3. **Equilibrium.** Newton's method finds the motion at which the bristles carry the
   tangential force and the moment. If none exists, the patch slides as a whole.
4. **History.** Every bristle keeps its shear, so loading and unloading differ.

Outputs: normal and shear force, sliding state and slipped distance per bristle, sliding
share, rigid shift, centre of pressure.

## Validation

`tactile-bench study brush-validation`; 10 N, friction 0.5, radius 40 mm, 20 x 20 mm pad.
Closed forms are in [the literature review](tactile_sensor_research.md#models).

![Brush model against closed forms](figures/brush_validation.png)

| Grid | Sliding share, mean error | Shift, rms error | Peak pressure | Shift left after 80 % | Moment limit | Time per update |
| --- | --- | --- | --- | --- | --- | --- |
| 4 x 4 | 0.332 | 12.3 % | 0.886 | 0.00 | 0.88 | 0.2 ms |
| 8 x 8 | 0.080 | 0.8 % | 0.942 | 1.19 | 1.01 | 0.3 ms |
| 16 x 16 | 0.028 | 0.2 % | 0.985 | 1.00 | 1.00 | 0.7 ms |
| 40 x 40 | 0.008 | 0.0 % | 0.998 | 1.00 | 1.00 | 4 ms |
| 80 x 80 | 0.003 | 0.0 % | 0.999 | 1.00 | 1.00 | 16 ms |

The last four quantities are relative to theory. Forces balance to 1e-14 N and an
off-centre load is reproduced exactly.

- It converges to theory. **On an 8 x 8 grid the sliding share moves in five steps**, so
  "20 % slipped" and "25 % slipped" cannot be told apart.
- A 4 x 4 grid shows no partial slip here: its four loaded bristles are equal by symmetry.
- Loads close to the limit must be approached in steps (`carries`). One jump from rest to
  more than 98 % of the limit may not converge, and the patch is then reported as sliding.

## As a sensor

`TactileConfig(source="brush_model")` drives the brush with the load cell, on rigid or
compliant pads. It then needs a friction coefficient, which no sensor supplies, and
assumes a centred load. **A frame from this source contains no information beyond the
three forces of the load cell and those two guesses.** It is useful to test interfaces and
as a control: a detector that does well on it has not used distributed sensing.

## Limits

Independent bristles, one friction coefficient, quasi-static, small shift, one curvature.
The object's own shape is not known to the brush.
