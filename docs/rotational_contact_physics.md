# Contact physics of an object that turns in the grasp

Closed forms and a small dynamic model for a grasp loaded beside its centre, compared with the simulation. Code: `analysis/rotation.py`,
which does not read MuJoCo. Tables: `offcentre_*.csv` and `twist_curves.csv` in `results/phase_04b`.

## Symbols and assumptions

Two fingertips press with `N` each on an object of friction `μ`. Its centre of mass lies `d` beside the axis between the fingers. The
fingertip has crown radius `R` and is a layer of independent springs with stiffness `k_n`, `k_s` per area (N/m³).

**Assumed throughout:** circular patch, flat rigid object, one Coulomb coefficient, springs that do not feel their neighbours, pressure unaffected by shear, motion only in
the plane of the pads.
**Not covered:** viscoelasticity, adhesion, different static and kinetic friction, edges of the pad, cylinders (the patch is then an ellipse).

## Closed forms

| Quantity | Formula | Nominal case |
| --- | --- | --- |
| Moment of the weight | `M = m (g + z̈) d`, half per finger | 17.7 mN m for 0.3 kg at 6 mm |
| Patch radius | `a = (4 R N / π k_n)^(1/4)` | 7.15 mm at 8.23 N |
| Moment capacity of one patch | `8/15 μ N a` | 15.7 mN m |
| Elastic stiffness of one patch | `π k_s a⁴ / 2` | 0.66 N m/rad |
| Scale of turning | `θ₀ = (μ a / 2R)(k_n / k_s)` | 45 mrad |
| Force and moment together | `(F/μN)² + (M/M_max)² = 1` | exact on the axes only |
| Rest angle if the grip cannot hold it level | `cos θ = M_max / M` | |

The factor `8/15 = 0.533` belongs to the parabolic pressure of a spring layer. Even pressure gives 2/3, an elastic half-space 0.589.

**Partial slip.** A ring at radius `r` sticks while `k_s θ r ≤ μ p(r)`. Slip starts at the edge and moves inwards. With `b = θ/θ₀` the sticking
radius is `ρa`, `bρ = 1 - ρ²`. In translation the stretch is the same everywhere. In rotation it grows with `r`, exactly where the pressure is lowest.

**Three consequences**

1. **Turning is not small.** `θ₀` is about the permitted 0.05 rad itself. A shift at the same share of the limit is only about 0.2 mm, against 1 mm allowed.
   *The compliant fingertip is relatively much softer in rotation.*
2. **Making the skin stiffer in all directions does not help.** The patch shrinks, so that the elastic stiffness of the patch, `2 R N k_s / k_n`, stays the same while
   the moment capacity falls as `k^(-1/4)`.
3. **A flatter tip helps twice:** elastic stiffness `∝ R` and capacity `∝ R^(1/4)`.

## Dynamic reference

Closed forms describe a slow load. The weight arrives within about 40 ms of lift-off, so `OffCentreLift` integrates the rigid object (two shifts, one angle)
between two brush patches with bristle memory, dampers and a table. It takes the motion of the gripper as input. It was written to be independent of MuJoCo: explicit
integration, no constraint solver, no added inertia of the skin.

**Not independent:** both use the same law of friction and the same spring layer. Agreement shows that the simulation solves *this model* correctly. It does not show
that the model describes rubber.

## Simulation against theory

![Moment against angle](figures/twist_curves.png)

- **Slow moment on the rig:** the simulation follows the brush model on the same grid closely at 10 N. The closed form differs a little from both, because
  2.5 mm taxels resolve a 7 mm patch coarsely.
- **Lifts:** simulated over reference is 1.056 in the nominal case and between 0.99 and 1.15 for flat objects on tips up to 80 mm radius, over a range of
  8 to 2000 mrad. On a nearly flat tip (160 mm) it is 1.28, at a turn of only 11 mrad.

![One factor at a time](figures/offcentre_factors.png)

The model does **not** cover coupled taxels, added torsional friction, cylinders and spheres. The first two turn less than it says, the last two more.

## Do independent springs resist rotation enough?

**Yes for the moment capacity, and the missing coupling is not what made check A2 fail.**

- A patch of independent springs carries a moment because its springs sit at a distance from the centre. No extra torsional friction is needed. Giving every taxel its own,
  as rigid pads have it, would count the same effect twice.
- Coupling neighbours lowers the largest turn by 25 % (0.25 of the skin's stiffness) and 35 % (0.5, the most this model allows), from 75 to 56 and 49 mrad. **That is a real
  effect which the default lacks, but it leaves the object at the limit of 50 mrad, not clearly inside it.**
- The most questionable assumption works the other way. The default has `k_s = k_n`. For rubber `G ≈ E/3`, and a third of the shear stiffness turns
  the object by 261 instead of 75 mrad. **Real soft skin may well turn more than this one**, unless it is thin or bonded. Only hardware can tell.

## Why rigid pads never showed this

Rigid pads carry the moment through one contact point with a torsional friction coefficient of 5 mm. That has a limit but **no compliance**: below the limit nothing turns
(0.0002 mrad in the nominal case). The passed check A2 of rigid pads therefore tested the capacity only. They hide turning; they do not prevent it in reality.
