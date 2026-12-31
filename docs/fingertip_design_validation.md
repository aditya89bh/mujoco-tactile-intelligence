# Fingertip designs under rotation: gates and candidates

Fixed before any revised design was simulated. [Results](#results) follow at the end and never replace a criterion.

**What was already known when this was written:**

- The current design had been simulated in six off-centre lifts and in one twist ramp with its load cycles on the rig. Its moment
  limit (0.967 of the brush model) and its agreement with the dynamic reference (1-9 %) had been seen before the bands of T3, T11 and T14 were
  chosen. For design 6 these gates are therefore descriptive, not blind.
- The analytical reference had been evaluated for other radii, stiffnesses, damping and a finer grid. It predicted that flatter tips turn less. The candidates
  were chosen knowing that. No candidate had been run in MuJoCo.

## Rules

1. A revised fingertip may replace the current one on the arm only if it passes **all** gates of Phase 03 (G1-G13), all gates
   below (T1-T14) and **all eight checks on the arm (A1-A8), with A2 as it was written**.
2. If several pass, the one closest to the current design is taken. If none passes, rigid pads stay the default.
3. Whatever happens, the current design stays available and the original result of A2 stays in the tables.
4. Every candidate needs a reason that does not mention a gate. No candidate is added after the first results.

## Gates under rotation

| Gate | Quantity | Criterion | Why this number |
| --- | --- | --- | --- |
| T1 equilibrium | Moment of both pads against weight times lever, held still | 1 % | G3 |
| T2 twist | Angle under a slowly rising moment at 50 and 80 % of capacity, against the brush model on the same grid | 10 % | The closed form and the brush differ by up to 14 % on this grid, so nothing finer can be resolved |
| T3 moment capacity | Largest constant moment that holds, over the brush model | 0.95-1.05 | Twice the band of G2: the angle grows without bound near the limit, so any finite test falls short |
| T4 shear and moment | The same beside a constant shear of 30, 60 and 80 % of the friction limit | 0.93-1.07 | T3 and G2 together |
| T5 reading | Moment from the taxels against moment in the contact | 1 % of capacity | G11 |
| T6 hold | Turning and sliding in the last second of a 2 s off-centre hold at 1.5 times the required force | 1 mrad/s, 10 µm/s | 2 % of the rotation limit; G4 |
| T7 progression | Sliding share against the brush model; radius of the first sliding taxels over the mean of the loaded ones | 0.05; above 1 | G9; slip must start at the edge |
| T8 transition | Moment at which every loaded taxel slides, over the brush model | 0.97-1.10 | Wider above than G10: the innermost taxels slide only after a large turn |
| T9 creep | Turning at 90 % of capacity | 1 mrad/s | T6 |
| T10 chatter | Ripple of the grip force while the object turns, over the command | 5 % | G6 |
| T11 stability | Solver warnings, non-finite states, load cycles: 10th peak angle over the first | none; at most 1.05 | Friction with memory must settle under a repeated load |
| T12 timestep | Largest angle in an off-centre lift, 0.5 against 1 ms | 2 % | G8 |
| T13 energy | Work over a closed moment cycle | not negative beyond 1 % of the stored energy | G13 |
| T14 lift | Largest angle in off-centre lifts against the dynamic reference | 20 % | The reference shares the friction law but no code, and leaves out the skin's inertia and pressure shifts |

## A second check on the arm, beside A2

**A2d:** smallest force that keeps the object within 1 mm and 0.05 rad, over the force that the *dynamic reference*
([rotational_contact_physics.md](rotational_contact_physics.md)) requires for the same motion and the same limits: 0.90-1.10. The four cases of A2 and four
new ones with other masses, friction and levers. **A2d does not replace A2 and cannot approve a fingertip.** It decides whether the simulation is
wrong or the old prediction was.

## Candidates

| Design | Change against design 6 | Reason |
| --- | --- | --- |
| 6 | none | Reference |
| 7 flatter | Radius 80 instead of 40 mm | Pads that handle flat goods are flat or slightly crowned. Theory: the turning scale falls as `R^(-3/4)` |
| 8 nearly flat | Radius 160 mm | The same, up to the point where the patch reaches the pad's edge |
| 9 coupled | Springs between neighbours, 0.25 of the skin's stiffness | An elastomer is continuous: a taxel pulls its neighbours along |
| 10 strongly coupled | 0.5, the largest value without pulling contacts | The same |
| 11 thin layer | Four times as stiff in all directions, inertia matched | A quarter of the thickness |
| 12 soft in shear | Shear stiffness a third of the normal one | `G = E/3` for rubber. **Expected to be worse.** It tests whether the current assumption is favourable |
| 13 fine | 16 x 16 taxels | Whether the grid is the problem |

**Not candidates, because no physical reason was found:** more shear stiffness than normal stiffness, and more damping. The taxels'
damping gives the held object about 11-14 % of critical damping in rotation, already the upper end for rubber with a loss factor of 0.1-0.3. Both are
shown as sensitivities only. A flat pad without any crown is excluded: all taxels would carry the same force and translational slip would
have no precursor.

---

# Results

Tables: `design_*.csv` in `results/phase_04b`.

## On the bench: no design passes every gate

| Design | Gates failed under rotation | Gates of Phase 03 failed |
| --- | --- | --- |
| 6 current | T2, T3, T12 | none |
| 7 flatter | T3, T12, T14 | G6 |
| 8 nearly flat | T7, T12, T14 | none |
| 9 coupled | T2, T3, T5, T7, T12, T14 | G9 |
| 10 strongly coupled | T2, T3, T5, T7, T8, T12, T14 | G9 |
| 11 thin layer | T2, T6, T8, T11 | G6, G12 |
| 12 soft in shear | T2, T3, T4, T8 | G1 |
| 13 fine | T3, T7, T8, T12 | none |

**By rule 2 the rigid pads stay the default on the arm.** No gate was loosened and no design was added.

Design 6 in detail:

| Gate | Result | Criterion | |
| --- | --- | --- | --- |
| T1 equilibrium | below 0.1 % | 1 % | pass |
| T2 twist | 3 % at 10 and 20 N, **45 % at 2 N** | 10 % | **fail** |
| T3 moment capacity | 0.96-0.98, **0.88 at 2 N** | 0.95-1.05 | **fail** |
| T4 shear and moment | up to 1.05 | 0.93-1.07 | pass |
| T5 reading | 0.3 % | 1 % | pass |
| T7 progression | 0.026 | 0.05 | pass |
| T8 transition | 1.08 | 0.97-1.10 | pass |
| T9 creep | 0.004 mrad/s | 1 mrad/s | pass |
| T11 load cycles | 0.98, no warnings | 1.05 | pass |
| T12 timestep | **3.8 %** in one of six lifts | 2 % | **fail** |
| T13 energy | never negative | -1 % | pass |
| T14 lift | up to 1.08 | 0.80-1.20 | pass |

T1, T6 and T10 are within their bands for all designs except T6 of design 11.

## What the failures mean

- **T2 and T3 of design 6 are a fault of the test, not of the fingertip.** At 2 N the patch is so soft that the probe's own inertia turns a slow ramp into a swing. With
  a light probe (2e-5 kg m²), added as a diagnosis *after* the failure, angles agree within 2 % (7.5 % at 2 N) and capacity is 0.976-0.995. **The gate stays failed:** it was
  fixed first, and a better test is for a next version.
- **T12 is genuine.** In the lift that ends closest to the friction limit (6 mm, 1.3 times static), 1 ms and 0.5 ms give 52.7 and 54.7 mrad. The angle grows
  steeply there, so small differences are magnified. Six of eight designs fail it. A simulation at 0.5 ms would be the remedy, at twice the cost.
- **Coupled skin could not pass T2, T7 and T14**, since brush model and reference have no coupling. Those three say "different", not "wrong". It also
  fails gates that do not depend on them (T5, T12).
- **Zeros in the table for designs 12 and 13** mean that no limit was found in the tested range, not that it is zero. Design 12 is so soft that objects shift by over 1 mm elastically.
- **Design 11 ratchets**: the angle of the 10th load cycle is 1.44 times the first.

## What the designs would bring

Largest turn at 1.3 times the static requirement, 6 mm beside:

| Design | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Turn (mrad) | 53 | 30 | 15 | 45 | 37 | 40 | 190 |

**Flatter tips are the promising direction, as theory said:** half the turn at twice the radius. Their misses are close (G6 5.4 % instead of 5 %, T3 0.94 instead of 0.95).
Against a flat face the pressure is more even, though, so a nearly flat tip should leave less partial slip to observe before gross slip. **Design 12, the more realistic one for rubber, turns
most.** The current fingertip is a favourable assumption.

## On the arm

![Designs](figures/fingertip_designs.png)

- **Current design:** A1 and A3-A8 pass, **A2 fails** as in Phase 03. Full table: [report](phase_04b_report.md#6-checks-on-the-arm).
- **A2d:** 0.99-1.02 of the dynamic reference in eight cases, four of them new. The simulation is right about this model; the old prediction was not.
- **Design 8 meets A2 as written** (1.04-1.09), but not three bench gates. It is not accepted, and its other arm checks were not run.
- **Design 7** misses A2 at 1.12-1.16 and above. All others miss it by more.

