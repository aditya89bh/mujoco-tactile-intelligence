# Compliant taxel fingertip

The fingertip that passed [the gates](tactile_physics_validation.md). Code:
`simulation/taxels.py`, `FingertipConfig`. **Every stiffness, mass and time constant here is
an assumption or a numerical device**; [the literature review](tactile_sensor_research.md)
says how they compare with measurements.

## Design

An `n x n` grid of small spheres on a 20 x 20 mm pad. Each sits on three springs with dampers
(normal, two shear directions), and their tips lie on a sphere of 40 mm radius. The spring
force is the reading; the contact force is the truth it is compared with.

| Parameter | Value | Kind |
| --- | --- | --- |
| Grid | 8 x 8, pitch 2.5 mm | choice, see [resolution](#resolution) |
| Skin stiffness, normal and shear | 1.6e8 N/m³ (1000 N/m per taxel) | assumed; a thin, stiff elastomer |
| Curvature radius | 40 mm | assumed |
| Skin mass | 2 g per fingertip | assumed |
| Added inertia, normal and shear | 0.32 kg per fingertip | **numerical**: resists only motion relative to the pad, has no weight |
| Damping ratio | 0.7 | numerical; no measured value was found |
| Share of the normal compliance in the contact | 0.7 | numerical |
| Contact time constant | 3 ms | numerical |
| Friction regularisation | 60 ms | numerical |
| Noslip | 10 iterations, tolerance 0 | numerical |
| Coupling between taxels | 0 | assumed: independent springs |

Rigid pads remain the default. Models, digests and results without a `[fingertip]` table are
bit for bit those of Phase 02.

## What had to be solved

**1. Contacts that float.** In MuJoCo's convex contact a sliding taxel lifts off in proportion
to its speed. A lightly loaded edge taxel is indented by micrometres and loses contact. The
lift scales with the time constant of the friction rows, so friction is regularised slowly
(60 ms), and 70 % of the normal compliance is put into the contact, where it gives indentation.
A resting contact of impedance `d` has stiffness

```
k_c = 1 / ((1 - d) T² A)      A: inverse inertia at the contact, T: time constant
```

`d` is chosen so that spring and contact in series have exactly the stated skin stiffness.

**2. A test rig that did not represent the gripper.** The same settings made contacts 160 times
stiffer on the rig than in the gripper. MuJoCo includes added joint inertia in `A` only if the
body has a moving ancestor. The rig's pad now hangs on a joint with a very large inertia, and
a test checks that rig and gripper agree. **Before this was found, three designs passed or
failed on the rig for the wrong reason.**

**3. Creep of sticking taxels.** The noslip solver stops when its improvement falls below a
tolerance. With 64 small contacts the default stops too early: the patch crept by 18 µm/s and
its sliding share was off by 0.15. With tolerance 0 it always runs its 10 iterations: no creep,
error 0.004.

**4. Elastic shift against the slip criterion.** At friction 0.8 and 0.8 kg the skin of
design 5 shifted so far that 1 mm was reached before gross slip. The shear stiffness was raised
from 1.12e8 to 1.6e8 N/m³. A softer skin is just as physical; but "1 mm of motion" then no
longer means slip. **Any later work with softer skins needs another failure criterion.**

## Designs that were tried

| Design | Change | Failed gates |
| --- | --- | --- |
| 1 | Phase 02 feasibility study | G1, G6, G9 |
| 2 | Stiffer contact | G1, G2, G6, G8, G9, G10 |
| 3 | Added inertia in shear | passed the rig; on the bench G1, G3, G4, G6, G8 |
| 4 | Compliance shared with the contact | G2, G5, G9, G12 on the rig; bench not run |
| 5 | Friction solver converged | G1 only (one sphere at 1.116) |
| **6** | Stiffer in shear | **none** |

Values: `results/phase_03/rejected_designs.csv` and `gates.csv`.

![Validation](figures/taxel_validation.png)

## Sensitivity

`tactile-bench study tactile-sweeps`; one factor at a time, flat object, 10 N.

![Sensitivity](figures/tactile_sensitivity.png)

| Varied | Range | Effect |
| --- | --- | --- |
| Skin stiffness | x 0.125 to x 4 | **Shift at 80 % load 0.59 to 0.09 mm**, as the closed form. Contact 64 to 12 taxels. Peak pressure 41 to 200 kPa |
| Shear stiffness | x 0.25 to x 2 | Shift inversely proportional: 0.78 to 0.10 mm |
| Normal force | 1 to 20 N | Contact 12 to 44 taxels, shift 0.07 to 0.28 mm |
| Friction | 0.2 to 1.0 | Shift proportional. The sliding share at a given load does not change |
| Curvature radius | 20 and 80 mm | Contact 16 and 44 taxels |
| Coupling of neighbours | 0.1 to 0.5 | **The edge slips earlier; difference to the brush model 0.03 to 0.08** |
| Damping ratio, added inertia, timestep | 0.4-0.9, x 0.75-1.5, 0.25-1 ms | None that matters |
| Object shape | 25 mm ball or cylinder | Contact 16 and 20 taxels, shift 0.36 and 0.27 mm |

- **What does not depend on the assumed skin:** the friction limit, the order of slip (edge
  first), the sliding share as a function of `load / limit` up to the grid, and gross slip at
  the limit.
- **What does:** every distance, pressure and contact area. A statement such as "slip is visible
  0.2 mm before the object moves" is a statement about the assumed stiffness.
- **The default is close to numerical limits.** The skin stiffness cannot be changed alone:
  softer than half is rejected, twice as stiff is unstable. Added inertia must change in proportion,
  which keeps all periods. The study does so.
- **Strong coupling is not usable.** At coupling 1.0 the solver returned contacts that *pull*
  with 15 N. It raised no warning, and the total force was correct. Values above 0.5 are now
  rejected, and a test checks that no contact pulls. Coupled skins are not validated.

## Resolution

![Resolution](figures/taxel_resolution.png)

| Grid | Taxels in contact at 10 N | Sliding share, error to theory | Centre of pressure, error | Physics step, one fingertip | Bench episode, wall time per simulated second |
| --- | --- | --- | --- | --- | --- |
| Rigid pad | | | | | 0.3 s |
| Rigid pad and brush | | | | brush: 0.3 ms per update | 0.9 s |
| 4 x 4 | 4 | 0.32 | 0.54 mm | 0.02 ms | 0.8 s |
| **8 x 8** | 32 | 0.08 | 0.03 mm | 0.21 ms | 1.4 s |
| 16 x 16 | 112 | 0.03 | 0.03 mm | 2.7 ms | 3.9 s |

Times are single-process, the fastest of two or three runs on a shared cloud CPU. They varied by
up to a factor of two between runs of the study; read them as orders of magnitude. Bench times include
extracting truth and labels in Python.

- **4 x 4 cannot show partial slip** on a flat object: its four loaded taxels are equal.
- **8 x 8 is the default.** It has five steps between stick and gross slip.
- 16 x 16 resolves twice as many steps for about twelve times the physics cost. The centre of
  pressure gains nothing. Worth it only if Phase 04 finds that the number of steps limits a
  detector.

Friction limits do not depend on the pad: 0.978-0.991 for rigid pads and all three grids.

## Limits

- Independent springs. The skin does not bulge, spread load sideways or deform by large strains.
- Static and sliding friction are equal and do not depend on pressure or speed, so real
  precursors such as micro-vibration cannot appear.
- The object is rigid. Its edges cut the patch sharply.
- Added inertia limits how fast the skin can respond: its natural period is
  about 8 ms in the normal and 14 ms in the shear direction. Vibration cues above some 50 Hz are outside the model.
- Agreement with the brush model shows that the array solves its own equations. Whether an
  elastomer obeys them is a question for hardware.
