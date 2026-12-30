# Fingertip designs under rotation: gates and candidates

Fixed before any revised design was simulated. Results are in a separate section and never replace a criterion.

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
damping gives the held object about 11 % of critical damping in rotation, already the upper end for rubber with a loss factor of 0.1-0.3. Both are
shown as sensitivities only. A flat pad without any crown is excluded: all taxels would carry the same force and translational slip would
have no precursor.
