# Compliant fingertip: validation gates

The criteria below were committed before the fingertip existed in the gripper. Results
follow in a separate section and never replace a criterion.

## Rules

1. The fingertip may enter the Panda cell only if **every gate passes**.
2. A failed gate is recorded. The design may then change, and all gates run again. The
   criterion may not change.
3. Every design that was tried is listed, with the gate it failed.
4. If no design passes, the rigid pads stay and Phase 03 reports the failure.
5. The rise of the grip force during slip is measured but is **not** a gate, because the
   rigid pads have it too. It is never a slip signal.

## Starting design

From the Phase 02 feasibility study: 8 x 8 taxels on a 20 x 20 mm pad with 40 mm radius of
curvature, springs of 1000 N/m (normal) and 700 N/m (shear) per taxel, critical damping,
1 ms step, elliptic cone, noslip 10, impratio 10. Other resolutions keep the stiffness per
area, so that they approximate the same skin.

## Two test rigs

- **Fingertip rig:** one fingertip, one flat rigid object, prescribed normal and tangential
  force. The friction limit is known exactly.
- **Gripper bench** of Phase 01, with two fingertips in place of the pads.

## Gates

| Gate | Quantity | Criterion | Why this number |
| --- | --- | --- | --- |
| G1 friction limit, bench | Smallest holding force over prediction, 27 cases of Phase 01 | Every case 0.93-1.05 | Rigid pads gave 0.945-0.992 on bench and arm. The bracket is ±0.003. Elastic shift uses up part of the 1 mm slip allowance, which moves the ratio up |
| G2 friction limit, rig | Load at which the object slides away | 0.98-1.02 of `mu N` | Nothing but friction is involved; the load ramp is sampled every 0.5 % |
| G3 force balance | Vertical pad force against weight; left against right; normal force against command, held still | Each within 1 % | Equilibrium is exact. Residual motion after 1 s is the only error |
| G4 creep | Drift of the held object in the last second of a 2 s hold at 1.5 times the limit | At most 10 µm | 1 % of the slip criterion. Rigid pads: at most 3.5 µm in 2 s |
| G5 creep in partial slip | The same on the rig at 90 % of the limit | At most 10 µm/s | A partly sliding patch must stand still under a constant load |
| G6 chatter | Standard deviation of the grip force while sliding at 3-100 mm/s, over the command | At most 5 % in every speed bin | The accepted pads of Phase 01 stay below 1.5 %, the rejected ones reach 9-140 % |
| G7 stability | Solver warnings, non-finite states; kinetic energy of an unloaded, disturbed fingertip | None; decays below 1 % within 0.2 s | Critically damped springs with a period of about 10 ms |
| G8 timestep | Friction ratio and sliding share at 0.5 ms against 1 ms | Within 0.02 and 0.03 | Bisection resolves 0.003. One taxel of 52 in contact is 0.02 |
| G9 slip progression | Sliding share against load, compared with the brush model on the same grid | Mean difference at most 0.05; never falls by more than 0.05 while the load rises | The feasibility study found 0.06 against the continuous theory, most of which is the grid's |
| G10 transition | Load at which every loaded taxel slides | 0.97-1.02 of the limit | The last ring slides just below the limit on a coarse grid |
| G11 force consistency | Sum of taxel readings against contact force, held still | Within 1 % normal, 1 % of the normal force in shear | The springs carry the whole contact force in equilibrium |
| G12 unloading | Shear displacement left after loading to 80 % and back to zero, against the brush model | Within 15 % | Residual slip is history. A model that forgets it cannot represent unloading |
| G13 energy | Work done on the fingertip over a closed load cycle | Not negative beyond 1 % of the stored energy | Friction and damping only dissipate |

Gates G2, G5 and G8 to G13 run at 10 N and friction 0.5, and G2, G9 and G10 also at 2 and
20 N and at friction 0.3 and 0.8.

## Checks on the arm

Fixed after the bench gates and before the arm study. One exploratory run had been seen by
then: a 0.3 kg cuboid at 12 N, moved 0.24 m in 0.8 s, shifted 53 µm with the
rotating-contact correction and 8 mm without it.

| Check | Quantity | Criterion | Why this number |
| --- | --- | --- | --- |
| A1 | Friction limit under smooth motion, over the prediction for 1 mm of slip | 0.93-1.07 | The band of G1 around a prediction that already includes the slip |
| A2 | Off-centre and unbalanced limits, over the brush model under combined force and moment | 0.90-1.10 | The brush's own error for moments is 2 %; the 1 mm and rotation allowances add to it |
| A3 | Displacement in a 15 N grip during fast motions; drift in the hold after it | At most 100 µm; at most 10 µm/s | A tenth of the slip criterion, because the skin must shift under load; G4 |
| A4 | Newton-Euler residual on the object | At most 1 % of its weight | G3 |
| A5 | Sum of taxels against contact force: held still, and during fast motion | 1 %; 2 % of the grip force | G11; the skin's own 2 g accelerate too |
| A6 | Grip-force ripple while sliding below 100 mm/s | At most 5 % | G6 |
| A7 | A3 at 0.5 ms against 1 ms | Within 20 µm | A fifth of A3 |
| A8 | Rejected plans, solver warnings, non-finite states | None | |

If a check fails, rigid pads stay the default in the Panda cell and the failure is reported.

## What the gates cannot show

They test whether the fingertip solves its own model correctly: independent springs with
Coulomb friction. They do not test whether a real elastomer behaves that way.

# Results

Commands: `tactile-bench study tactile-gates` and `arm-tactile`. Tables in `results/phase_03`.

## Bench: design 6 passes every gate

| Gate | Criterion | Rigid pads of Phase 01 | Design 6 |
| --- | --- | --- | --- |
| G1 friction limit, 27 cases | 0.93-1.05 | 0.947-0.984 | 0.966-1.022 |
| G2 slide-away on the rig | 0.98-1.02 | | 0.998 |
| G3 force balance | 1 % | | 0.0002 % |
| G4 drift in the hold | 10 µm in 1 s | below 3.5 µm in 2 s | 2.6 µm (0.1 kg sphere); otherwise below 0.02 µm |
| G5 creep at 90 % | 10 µm/s | cannot be tested | below 0.001 µm/s |
| G6 ripple while sliding | 5 % | 1.5 % | 3.8 % (0.1 kg sphere); boxes and cylinders below 1 % |
| G7 stability | no warnings, 1 % energy | | none, 0 % |
| G8 0.5 against 1 ms | 0.02 / 0.03 | | 0.006 / 0.000 |
| G9 sliding share against brush | 0.05, falls 0.05 | no partial slip | 0.004, 0 |
| G10 all taxels slide | 0.97-1.02 | | 1.000 |
| G11 readings | 1 % | | below 0.0001 % |
| G12 shift after unloading | 15 % | no shift | 7.3 % |
| G13 loop work | not negative | | 22 % of the stored energy dissipated |

![Taxel validation](figures/taxel_validation.png)

Five designs failed before it. They are listed with their failures in
[the design document](taxel_array_design.md#designs-that-were-tried).

## Changes to the measurement, none to a criterion

- **G6.** The criterion says "while sliding at 3-100 mm/s". Phase 01's script counted samples
  only after the object had left the table. That worked because rigid pads lift an object at
  95 % of the friction limit: their grip force rises when they slide. The compliant fingertips
  do not do this, so the object correctly stays on the table while they slide over it, and
  high speeds were never sampled. The new protocol lifts faster and counts these samples. It
  also stops after 4 mm of travel, because a ball beyond that leaves the curved tip and loses
  grip force for a geometric reason. **Under the original protocol design 6 passes as well**
  (at most 0.4 % ripple), but only bins up to 30 mm/s fill. Both are in `gate_sliding.csv`.
- **G2** is measured by bisecting a held load, as the criterion is worded, not read off a ramp.
- **G8** compares the mean difference of the sliding share over the ramp.
- **The rig was corrected** after design 3 passed it and failed in the gripper: see
  [the design document](taxel_array_design.md#what-had-to-be-solved). Designs 1 to 3 were judged
  on the old rig; each also failed on the bench, which was not affected.

## Does the grip force still rise during slip?

Change of the grip force while the object slides, 5 % below the friction limit:

| Sliding speed | Rigid, box and cylinder | Taxels, box and cylinder | Rigid, sphere | Taxels, sphere |
| --- | --- | --- | --- | --- |
| 3-10 mm/s | +4 to +9 % | +0.1 to +1.0 % | +4 to +6 % | -0.3 to +0.4 % |
| 10-30 mm/s | +9 to +18 % | +0.5 to +1.7 % | +7 to +12 % | +0.4 to +0.6 % |
| 30-60 mm/s | +12 to +24 % | +0.5 to +2.2 % | +10 to +18 % | -1.1 to -0.6 % |
| 60-100 mm/s | +14 to +23 % | +0.8 to +2.7 % | +11 to +20 % | -8 to -3 % |

In the violent case of Phase 02 (8 N extra pull at 6 N grip) the rise is 2.5 % instead of 37 %.

**The artefact is reduced about tenfold on flat and cylindrical objects, not removed.** On a
light ball the grip force *falls* by 8 % at 60-100 mm/s, because the ball moves off the
crown of the tip. Neither may be used as a slip signal.

## Arm: one check fails

| Check | Criterion | Taxels | Rigid pads |
| --- | --- | --- | --- |
| A1 friction limit, 9 cases | 0.93-1.07 | 0.995-1.024 | 0.96-1.01 (Phase 02) |
| **A2 off-centre limits, 4 cases** | 0.90-1.10 | **outside the tested 0.75-1.25** | 0.96-0.98 |
| A3 displacement in fast motion | 100 µm | 53 µm | 3 to 22 µm |
| A3 drift afterwards | 10 µm/s | 0.04 µm/s | 0.02 µm/s |
| A4 force residual | 1 % | 1e-14 | 1e-14 |
| A5 taxel sum, held / moving | 1 % / 2 % | 0.1 % / 0.2 % | |
| A6 ripple while sliding | 5 % | 0.4 % | |
| A7 0.5 against 1 ms | 20 µm | 0.1 µm | |
| A8 warnings, non-finite | none | none | |

**A2 failed, so rigid pads remain the default in the Panda cell** and the fingertip is not
approved there. The criterion is unchanged and nothing was tuned.

What is known about the failure:

- The object pivots about the closing axis. With the pads 6 mm beside the centre of mass, the
  predicted 6.9 N lets it turn by 18°. 1.3 times that force stops it at 3.0°, just over the
  permitted 2.9° (0.05 rad); 1.5 times the force keeps it at 1.9°. At 14 mm the picture is the same.
- **Part of it was a mistake in the prediction.** It asked when the patch gives way and forgot
  that a compliant patch turns before that. The brush model itself reaches 2.9° at 1.09 to 1.15
  times the predicted force.
- **The rest is lift-off.** The load arrives within 40 ms, the object overshoots, and the edge that slid
  does not slide back: 2.9° where the brush model gives 1.6° for a slowly applied load.
- **The patch itself behaves.** If force and moment rise slowly on a held object, gross slip comes
  at 1.01, 1.04, 1.08, 1.09 and 1.09 of the brush model for levers of 0, 3, 6, 10 and 14 mm
  (`slow_moment.csv`). This test was added after the failure, to find its cause. It does not
  replace A2.

**Phase 04B explained it:** with elastic rotation and lift-off dynamics in the prediction, simulation and theory agree
([investigation](offcentre_grasp_investigation.md), [gates under rotation](fingertip_design_validation.md)). A2 stays failed as written, and
the fingertip stays unapproved on the arm.

**The correction for rotating joints is still needed, and more so.** Without it the object creeps by
4.5 to 8.1 mm during the five motions, against 1 to 2 mm on rigid pads. With it, 53 µm of
elastic shift remain, almost all of it from lifting the weight.

All nine library objects were carried through a combined move with a 4 N push at 30 N grip, on both
kinds of pads. On taxels the bottle turned by 49 mrad and the unbalanced housing by 35 mrad: close to the
50 mrad limit, for the reason above. On rigid pads all stayed below 0.3 mrad.

Cost: 4.4 to 5.8 s of wall time per simulated second against 0.8 to 1.3 s for rigid pads, four
processes at once.
