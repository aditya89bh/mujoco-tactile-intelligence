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
