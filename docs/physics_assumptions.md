# Physics assumptions and conventions

Numbers come from `tactile-bench study physics` and the tests in
`tests/test_contacts.py` and `tests/test_physics_validation.py`. They describe this
model. None is a calibration against hardware.

## Units and frames

- SI units. **Grip force is the normal force per finger**, never the sum.
- World: x is the closing axis, z is up, the support surface is z = 0.
- Pad frame: x along the inward normal, z up, y completes a right-handed frame. The
  left finger closes towards +x.
- Contact forces are those acting **on the object**; contact normals point **into**
  it, whichever geom MuJoCo lists first.
- Sliding velocity is object relative to pad at the contact point.

Contact forces, gravity and the external wrench reproduce the object's linear and
angular acceleration to 1e-6 N and N m at every step of a grasp, lift and disturbed
hold for all three shapes. A wrong sign, unit, frame or contact position would break
that balance.

## Assumptions

| Assumption | Consequence |
| --- | --- |
| Rigid objects, flat pads | No object deformation. The compliant objects of Phase 07 need a new model |
| One Coulomb coefficient | Static and sliding friction are equal, so there is no stick-slip and no force drop at breakaway |
| Point contacts | No partial slip inside a patch: incipient slip does not exist in this model ([alternatives](incipient_slip_feasibility.md)) |
| No tangential compliance | A held object does not shift under load, unlike one held by elastomer pads |
| Torsional friction 5 mm | A fixed effective patch radius. A real patch grows with force |
| Compliance in the contact, not the pad body | Compression is penetration between rigid shapes |
| Ideal load cells | No noise, drift, bandwidth or saturation until Phases 03 and 09 |
| Friction does not depend on speed, wear, humidity or temperature | Results do not transfer to a material |

## Solver settings

| Setting | Value | Evidence |
| --- | --- | --- |
| Friction cone | elliptic | A pyramidal cone let the object creep 20 mm during a lift and 2 s hold at 1.5 times the required force |
| `noslip_iterations` | 10 | Same hold without it: 2.6 mm of creep at `impratio` 10 and 25 mm at `impratio` 1. With it: 0.4 µm |
| Integrator | Euler | `implicitfast` moved the object 0.3 mm in the gripper during a lift |
| Timestep | 1 ms | The measured friction limit is the same at 0.5, 1 and 2 ms |

## Pad compliance and sliding chatter

MuJoCo's convex contact model couples sliding to separation. Balancing its reference
acceleration at steady sliding speed `v` requires a compression of about

```
r = 2 μ v τ        (τ: contact time constant, critical damping)
```

A pad compressed by less than that cannot slide steadily. It opens and closes, and
the normal force alternates between zero and several times the command. A stiff pad
compresses by about 4 µm here, so it chatters above roughly 1 mm/s.

![Normal-force ripple against sliding speed](figures/sliding_ripple.png)

The default pad therefore stiffens progressively: 1.4 to 2.8 mm of compression
between 3 and 40 N. Its predicted smooth range is about 90 mm/s for a 0.1 kg object.
A slip detector trained on the stiff pad would have learned the chatter.

Two artefacts remain:

- **Normal force rises during slip.** Sliding pushes the damped fingers apart. The
  rise is 6-8 % in slow slip and over a third in a violent one (an extra 8 N pull on
  a 0.3 kg object held at 6 N). On hardware the normal force need not rise. Phase 04 must not use this rise
  as a slip cue.
- **Stiffness depends on geometry.** Effective stiffness scales with the number of
  contact points and the object's inertia, because MuJoCo defines contact dynamics in
  terms of acceleration. Pressures cannot be read from penetration.

## On the arm

- MuJoCo's contacts ignore the velocity-product term `J̇ q̇`. On rotating joints a firmly
  held object then drifts by millimetres. `simulation/contact_bias.py` restores the term.
  No parameter on this page was changed.
- The friction limits, the timestep independence and the rise of the normal force during
  slip are the same as on the bench.
- Joint damping is integrated explicitly (`euler_explicit`).

Evidence: [dynamic physics validation](dynamic_physics_validation.md).

## A condition of the noslip solver

MuJoCo's noslip pass had no effect on an object that could slide in only one tangential
direction against a fixed pad: it crept at 1.3 mm/s with 0 or 1000 iterations. Freeing
the second direction, without loading it, stopped the creep. The likely reason is the
singular friction block of such a contact; MuJoCo's source was not consulted. A free
object always satisfies the condition. Test fixtures with few degrees of freedom may not.
