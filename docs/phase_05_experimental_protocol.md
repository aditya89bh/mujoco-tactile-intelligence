# Phase 05: protocol for adaptive grip control

**Approved with amendments, and written before any adaptive controller was run.** Later changes appear only in [Amendments](#amendments), with date and reason.
The first proposal is in the history of this file.

## Question

At the same exposure to grip force, does tactile feedback keep more objects? Does a *distributed* sensor add anything to the totals of the same sensor?
Every controller holds more if it squeezes harder, so **all claims rest on whole curves of success against force.**

## Decisions

| | |
| --- | --- |
| Force convention | **Normal force of one finger**, mean of both, as since Phase 01. The object feels it from both sides |
| Ceiling | **40 N per finger** on every commanded set-point |
| Success | Two-pad contact to the end, at most 1 mm and at most **0.05 rad**, both since the lift. 0.1 and 0.2 rad are reported beside it |
| Where | Bench, compliant fingertip (design 6, unchanged). The Panda keeps rigid pads |
| Sensor | The moderate errors of Phase 04 on every taxel, new random errors for each scenario |
| Primary direction | Continuous regulation. Event-triggered control is secondary |
| Closed | The held-out controller split, until Phase 10 |
| Frozen | Fingertip, contact and solver settings, detectors with their thresholds, all earlier results and criteria |

## Controllers

| | Set-point | Swept |
| --- | --- | --- |
| C0 | Fixed motor effort. No force loop. Historical baseline | Effort |
| C1 | Fixed force | Force |
| C2 distributed | Base force; an alarm of the frozen detector *R2 rotational* adds a step | Base force |
| C2 aggregate | The same with the frozen detector *forces and moment* | Base force |
| Yoked, one for each C2 | The same base force with the steps of *another* episode | Base force |
| C3 aggregate | Continuous law on the utilisation computed from totals | Target utilisation |
| C3 distributed | The same law on the utilisation computed from the taxels | Target utilisation |
| Two ablations of C3 | Only the demand, or only the friction estimate, comes from the taxels | Target utilisation |
| Oracle | True load, friction and lever, 0.2 s ahead. Privileged | Safety factor |

11 configurations. All but C0 command the **same inner loop**: C1 with its Phase 01 gains, rate limit (200 N/s), taper, period (2 ms) and effort limit. No controller sees mass,
friction, shape or a label.

### The common signal

`u` is the share of the available friction in use: `u = D / (mu N)`, with the friction force in use `D`. Both versions are 1 at gross slip, for a force, a moment or both.

| | Aggregate | Distributed |
| --- | --- | --- |
| `D` | `sqrt(T^2 + (M / (8/15 a))^2)` | `sum of the shear of every taxel`, whatever its direction |
| `mu` | 0.2, assumed | At least 0.2, and the largest ratio of shear to normal force that the edge has carried since the lift |

- `N`, `T`, `M`: total normal force, total shear, moment about the centre of pressure. **Computed from the same erroneous taxels** after the same smoothing (10 ms), so the
  errors of both signals are correlated as they would be in one sensor.
- `a`: patch radius of this fingertip on a flat face at that force (4.2 mm at 1 N, fourth-root law). An object that is curved has a smaller patch, and neither version knows it.
- 0.2 is the lower bound on friction already assumed in Phase 04. True friction lies between 0.3 and 0.7.
- **This compares two uses of one sensor.** It is no comparison with a commercial force and torque sensor. One with its own assumed errors is a secondary experiment.
- **Ablations** separate the two things a pattern can tell: where the shear is (`D`), and how much friction there is (`mu`).

### The continuous law

```text
wanted   = u N / u_target                                    rises at once
setpoint = max(floor, min(40 N, wanted))                     starts at the base force, falls with 0.5 s
```

Without slip and with a pure force, `u N` does not depend on `N`: the law is then feed-forward and cannot oscillate. During slip `D` grows with `N` and the law
squeezes until the object holds or 40 N is reached. That is intended.

If a taxel delivers nothing for 20 ms it is left out. If less than half of a fingertip is usable the set-point is kept and never falls; after 0.1 s it rises to 1.5 times its value.

### The event-triggered law

An alarm adds a share of the base force, again after every 0.1 s while it lasts. Steps decay with a time constant or stay.

### Yoked control

- Same base force, same scenario, and the steps (time since the lift, size) that the C2 of the *same base force* made in **another scenario of the same loading family**.
- Donors are assigned by a fixed random derangement: every schedule is used once, none by its own episode. The number and size of steps are therefore equal in total.
- Force exposure is measured, not assumed equal: the comparison is made at equal exposure on the curves.
- A donor that dropped its object has no later steps. The share of such donors is reported.

## Scenarios

New random streams, never used before. Object, friction (0.3-0.7), mass (0.15-0.5 kg), errors of the drive and sensor errors are drawn for each scenario.

| Loading | Share | Family |
| --- | --- | --- |
| None, centred | 1/3 | undisturbed |
| Slow shear: ramp or cycles | 1/9 | slow |
| Sudden shear: step or shock | 1/9 | sudden |
| Slow moment: ramp or cycles | 1/9 | rotational |
| Sudden moment: step or shock | 1/9 | rotational |
| Lift beside the centre of mass | 1/9 | rotational |
| Slow shear and moment | 1/9 | rotational |

Sizes are drawn so that a disturbance needs 1.3 to 3 times the static grip of the undisturbed object, at most 30 N. The grip force of the controller plays no part.

| Split | Scenarios | Use |
| --- | --- | --- |
| Pilot | 90 | Gates below. No comparison is claimed from it |
| Tuning | 135 | Gains, steps, exposure levels |
| Development | 270 | The comparison reported. Opened once, after everything is frozen |

## Force and failure

- **An episode ends when two-pad contact is lost for 20 ms**: the gripper is empty, and what it does then says nothing about the grasp. Shifts and turns do not end it.
- **Exposure**, the axis of all curves: mean true normal force over the *whole* horizon (lift and hold, 1.9 s). **After a drop the last set-point is carried forward.** Otherwise early
  drops would look gentle.
- Reported beside it: integrated force; mean force before failure; time to failure; exposure of successful episodes; exposure of scenarios that both compared
  controllers complete; exposure with zero after a drop; peak force; share of episodes above 40 N.
- **Unnecessary rise:** the set-point grows by more than 5 % within 50 ms while true mobilised friction is below 0.8.
- Force remains a proxy for the risk of damage.

## Validation before any comparison

Fixed limits. A failure of G1-G4 or G8 for a C3 controller stops the phase.

| Gate | Test | Limit |
| --- | --- | --- |
| G1 | Undisturbed hold, 0-20 ms sensor delay: ripple of the force (standard deviation about its 50 ms mean) | 2 % |
| G2 | Step of load: overshoot of the grip force over its final value | 25 % |
| G3 | Growth of ripple from the first to the second half of the hold | No growth above 1 % of the force |
| G4 | Demand above 40 N: set-point and effort stay within limits, and fall towards the present demand with the time constant afterwards (anti-windup). *Redefined, see amendment 5* | Always |
| G5 | Rate of the set-point | At most 200 N/s |
| G6 | **More grip lowers `u`:** a forced rise by 50 % at constant load | Falls in every case that is not sliding |
| G7 | Invalid, missing or non-finite frames | No exception, no release |
| G8 | Pilot: solver warnings, non-finite values | None |
| G9 | Pilot: repeated episodes are identical; every scenario present for every controller | All |
| G10 | Pilot: each curve covers the exposure at which C1 keeps 70 % | Yes, or the settings are changed before tuning |

The delay is swept to 50 ms and reported. The loop is also linearised; **a phase margin there says nothing about the global behaviour of a sliding contact.** False alarms of the frozen
detectors under a changing grip are measured and reported; detectors are not changed.

## Tuning

- Candidates, C3: base 6 or 10 N, floor equal to the base or 3 N. **One choice for all C3 versions**, so only the signal differs.
- Candidates, C2: step 25 or 50 % of the base, decay 0.5 s or none. One choice for both detectors.
- **Rule:** largest mean advantage over the C1 curve at equal exposure, averaged over three settings and over both signals. No version is favoured.
- Exposure levels: where C1 keeps 50, **70** and 90 % of the tuning set.

## Analysis

1. Seven settings for every controller, all paired by scenario. Success at a given exposure is read by linear interpolation between neighbouring settings. **No extrapolation.**
2. **Primary, at the exposure where C1 keeps 70 % of the tuning set:**

| | Comparison | Asks |
| --- | --- | --- |
| P1 | C3 aggregate - C1 | Does adaptation help? |
| P2 | C3 distributed - C3 aggregate | Do the taxels add to their totals? |
| P3 | **C2 distributed** - its yoked control | Is the timing of the warnings worth anything? |

3. 10 000 bootstrap samples of scenarios; the curves are interpolated anew in each. Two-sided p-values from the same samples, Holm's correction over the three.
4. **The smallest improvement that matters: 10 percentage points.**
5. **Not significant is not equal.** Equivalence is claimed only if the whole 95 % interval lies within ±10 points. Otherwise the answer is "not demonstrated".
6. Secondary: the levels 50 and 90 %; exposure at equal reliability; C2 aggregate against its yoked control; ablations; loading families and shapes (about 30 to 120 scenarios each, so
   only indications); angular limits; sensor errors.

## Stop

- A stability gate fails: stop and report.
- P1, P2 or P3 not demonstrated: say so. No arm experiment follows without approval.

## Cost

11 configurations x 7 settings x 270 scenarios = 20 790 episodes, about 5 000 for tuning, and 90 x 11 x 3 = 2 970 for the pilot, at about 2 s on one core: about four hours on four
cores. The pilot measures it.

## Amendments

**Before the first commit of this page.** The code was tried on 27 of the 90 pilot scenarios, with this effect:

1. **Base force of C3: 6 or 10 N, not 3 or 5 N.** The full weight reaches the skin within 80 ms of lift-off. Sensor delay (10 ms), smoothing (10 ms) and the taper of the inner loop
   (45 ms) together are as slow, so heavy objects slipped before any law could react. In exchange the grip may relax to a lower floor afterwards.
2. **Lever of the centre of mass: at most 12 mm, 4 mm for a ball**, as in Phase 04B. Without that limit balls rolled away before they were grasped.

**2026-12-31, after the stability tests and before the pilot.**

3. **No lead term.** All candidates with a lead of 50 ms broke gate G2: 35 % overshoot, 25 % allowed. The gate stays, the candidates go. Four laws remain for tuning.
4. **G2 measures from the force just before the step.** One case counted a grip that was still relaxing from its base force as overshoot.
5. **G4 was wrong and is redefined. As first written it failed in all 16 cases.** It expected the set-point to return towards its floor after an overload. But the law follows
   the demand that the sensor reports, and that stays high: shear remains locked in the skin after a squeeze under load. Some cases never reached 40 N or lost the object, and tested
   nothing. New test: with a demand above the ceiling, the set-point falls towards *what the law wants by then* within its time constant. That is what anti-windup means.
6. The locked-in shear itself is no error of the test. It makes the distributed signal squeeze longer than needed and counts against it in the comparison.

**2026-12-31, after the pilot and before tuning.** 2 970 episodes. G8 and G9 pass: no solver warning, nothing missing, repeats identical.

7. **G10: settings widened.** C1 keeps 70 % at 10.4 N. The curves of C3 aggregate, demand-only and the oracle did not reach that force with the three pilot settings.
   The seven settings now go up to a target of 2.8 for aggregate signals, 0.95 for distributed ones, and 0.8 to 3.0 times the need for the oracle.
8. **A target above 1 is meaningful for the aggregate signal**: it assumes a friction of 0.2, below that of most objects, so its scale is stretched. It is a setting, not the true share used.
9. **A base force of 10 N cannot be compared below 10 N.** Should tuning choose it, the lowest exposure level stays empty for C3. Nothing is extrapolated.

**2026-12-31, during tuning, before the comparison.**

10. **Tuning stopped with an error after its last trial.** Two groups of runs shared one key, and the power calculation missed rows. The trial table, from which the laws are chosen, was not affected
    and is used as it was (commit `0851f95`). C1 and the chosen laws run again, on unchanged simulation code, for exposure levels and power.
11. The comparison is stored controller by controller, so that a stop does not cost the whole run. Its results are looked at only when all parts are there.

## Frozen, 2026-12-31, before the development set is opened

`results/phase_05/frozen.json` holds everything the comparison uses.

| | Value |
|---|---|
| C3, both signals | base 10 N, floor 10 N, release 0.5 s, no lead |
| C2, both signals | step of 25 % of the base, fading with 0.5 s |
| Exposure where C1 keeps 50 / 70 / 90 % | 7.49 / **10.89** / 19.24 N |
| Smallest difference found with 80 % power | P1 3.8, P2 2.4, P3 1.7 points |

- **Tuning gives no reason to expect a large gain.** Mean advantage over C1: C3 aggregate +2.0 points, C3 distributed +0.3, C2 aggregate 0.0, C2 distributed -1.6. Written down here so
  that the outcome cannot be told as a surprise later.
- With a floor of 10 N, C3 has no value at the lowest level (7.49 N). At the middle level it lies just above its floor, so there it differs from C1 only when the load asks for more.
- The power is high because paired controllers keep nearly the same objects at that level.

**2026-12-31, while the comparison runs, before any of its results were looked at.**

12. **Two tables lost the names of the controllers.** In `primary.csv` and `secondary.csv` the measured success of both controllers overwrote the columns with their names. A test of the
    tables on invented episodes showed it. Episodes, statistics and rules are not affected. The run continues on the frozen commit, and `study adaptive-tables` writes its tables again from
    the saved episodes.

**2026-12-31, after the comparison was seen. Nothing above changes, and neither do its results.**

13. **Ten scenarios fail for a reason that is not grip regulation.** All ten off-centre spheres roll away on the support before the fingers arrive. The common force loop closes gently
    in free air and misses them at any setting; the fixed effort of C0 closes at once and catches them. Every force-regulated controller loses the same ten of 270, so their differences
    are smaller by 4 % at most, while **C0 gains up to 3.7 points over all others from it.** The primary results keep all 270 scenarios.
14. **An exploratory study is added** (`study adaptive-limits`), to learn why the oracle is so much better. It takes away its foresight, or gives a tactile controller the true friction and
    a lower floor. It runs on the used-up tuning scenarios, supports no claim of the comparison and changes no controller.
15. **A check of two choices of the analysis is added** (`study adaptive-robustness`): exposure that ends with a drop instead of carrying the set-point forward, and the scenarios without the ten
    balls of point 13. The planned reading stays the result.
