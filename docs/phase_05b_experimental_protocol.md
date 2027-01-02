# Phase 05B protocol: anticipatory grip control

Status: written before any comparison of controllers. Seen before writing: the physics checks
of the moving bench, and single episodes of nine pilot scenarios used to find programming
errors. Later changes are listed under "Amendments", with reasons. Phase 05 and its protocol
stay as they are.

## Question

Phase 05 found that an oracle that knows the coming load keeps 95 % of the objects where the
best reactive controller keeps 74 %, and that most of this comes from knowing the load early.
A real robot cannot know everything early, but it does know **its own planned motion**. How
much of the oracle's advantage does that knowledge recover?

## Words

- **Feed-forward / anticipation**: changing the grip because of what is going to happen.
- **Reactive**: changing the grip because of what the fingertips feel.
- **Predictable load**: caused by the robot's own motion and the object's weight.
- **Unpredictable load**: a pull or twist from outside. The robot is told nothing about it.
- **Exposure**: mean grip force per finger over the whole carry. After a drop the last
  set-point counts to the end, so that dropping early does not look gentle (as in Phase 05).

## Bench

The Phase 05 bench only moved up and down. `simulation/moving.py` adds two real, driven axes to
the same gripper: travel along y, and a turn about the closing axis through a wrist 103 mm above
the pads. Loads from planned motion arise from acceleration of the gripper. They are never
applied as forces. Loads from outside are applied as forces, and are called that.

Fingers, skin, object, contact and solver settings are unchanged. The correction for turning
contacts from Phase 02 is used, in closed form, and a test compares both forms. The old bench
and its results are untouched.

Motion **along** the closing direction is not studied: there the fingers, not friction, carry
the load, which is a different problem (see the Phase 02 report).

**Nest.** In Phase 05 some off-centre balls rolled away before the fingers closed. Here a weld
holds the object until 0.15 s before the lift, then is switched off for good. It is the same for
every controller. Evaluation starts at the lift.

## Scenarios

New random stream 1505. Three independent sets: 54 pilot, 108 tuning, 324 development.
The closed Phase 05 held-out split is not touched and its code is not called.

Cycle of 18: 9 predictable kinds (vertical acceleration, horizontal acceleration, deceleration,
abrupt stop, repeated cycles, orientation change, rotational acceleration, off-centre lift,
translation with rotation), 4 unpredictable (2 pulls, 2 moments), 3 mixed (planned motion with a
pull or moment from outside), 2 undisturbed. Shapes alternate between cycles.

- Object: 0.15-0.5 kg, friction 0.3-0.7, sizes as in Phase 05. Every centre of mass lies up to
  2 mm beside the pads and up to 10 mm above or below (ball 4 mm); in off-centre lifts 4-12 mm
  beside (ball 2-4 mm).
- Motion: within the published limits of a Franka arm (9 m/s^2, 17 rad/s^2, 2.5 rad/s).
- Outside loads: 1.3-3 times the grip needed at rest, as in Phase 05.
- No scenario needs more than 30 N. Ceiling 40 N per finger. Moderate sensor errors, varying
  gripper gain and friction, as in Phase 05.

Planned motion and outside loads begin at least 0.2 s after the lift ends.

## Controllers

All end in the same force loop, rate limit (200 N/s) and ceiling.

| Name | Uses |
|---|---|
| C1 fixed force | nothing |
| C3 aggregate | sensed load (Phase 05, unchanged) |
| C4 feed-forward | planned motion, object identified during the lift |
| C5 hybrid | the larger of C3's and C4's wanted force |
| C6 robust hybrid | C5 with a fixed margin: 10 % mass, 2 mm beside, 10 mm above or below, 20 ms |
| Oracle | true need within the next 0.2 s (privileged, as in Phase 05) |

Event-triggered and distributed-tactile control stay recorded references of Phase 05.

### Equations

In gripper axes y, z (x is the closing axis), with planned acceleration `a` of the pads' centre,
angle `q`, rate `w`, angular acceleration `b`, estimated mass `m`, offset `(cy, cz)`:

    f  = R(-q) (a + g z)                    gravity and translation
    Fy = m (fy - b cz - w^2 cy)             rotation about the off-centre mass
    Fz = m (fz + b cy - w^2 cz)
    M  = m k^2 b + cy Fz - cz Fy            rotational inertia, k = 25 mm, and lever
    D  = 1/2 sqrt(Fy^2 + Fz^2 + (M / l)^2)  per finger, l = 8/15 of the contact radius
    N(t) = D(t) / (0.2 u)                   0.2: assumed lowest friction; u: swept target
    wanted now = max over the preview of  N(t) - 200 N/s * max(t - lead, 0)

The last line starts a rise just early enough for the rate limit and for the loop's lag `lead`.
Falling back is slow (0.5 s) as in C3.

**Identification.** During the first 0.6 s of the lift, least squares between the sensed load and
the planned motion gives `m` and `cy`. Then it stops, because later the sensed load may contain
outside forces. A plain lift does not reveal `cz`; it is taken as zero. So C4 is blind to outside
loads after the lift, as it should be.

### Permitted information

| Item | Used | Source |
|---|---|---|
| Planned acceleration, angle, rate | yes | `MotionPreview`, from the command alone |
| Force and moment now and before | yes | fingertip sensors with errors and delay |
| Mass, sideways offset | estimated online | the two above |
| Mass, offset known beforehand | only in a labelled extra study | data sheet |
| Friction | lower bound 0.2 | assumption |
| True mass, friction, centre, slip, outside loads | **no** | oracle and scoring only |

Tests check: controllers import nothing of the simulator; the preview does not change with
object or outside loads; changing hidden truth does not change any effort until sensors differ.

## Gates before the development set

- B1 Physics: pad forces within 3 % RMS of Newton-Euler for every axis; no creep after motion;
  nest gone before the lift.
- B2 Stability: gates G1-G5 and G7 of Phase 05 with unchanged limits (ripple 2 %, overshoot
  25 %, growth 1 %, rate 200 N/s, ceiling, sensor faults) for C4, C5, C6. G6 concerns the signal
  of C3, which is unchanged.
- B3 Information: the tests above pass.
- B4 Repeatability: repeated episodes are bitwise identical.
- B5 No simulator warnings; all curves cover the exposure used for the primary comparisons.

For cases in which the gripper moves, overshoot is the highest force over the highest set-point,
because a planned peak is not an overshoot.

A design that fails B2 is dropped or changed, not the limit.

## Tuning

On the tuning set only.

1. Common law of C3, C4, C5, C6: the four candidates of Phase 05 (grip at the lift 6 or 10 N; lower
   bound the same or 3 N). Score: mean advantage in success over C1's curve, averaged over C3,
   C4 and C5 (`lead` 0.1 s).
2. `lead` from 0.05, 0.10, 0.15 s. Score: the same, averaged over C4 and C5.

Highest score wins; on a tie the first. C6's margins are not tuned. Everything then goes into
`results/phase_05b/frozen.json`.

## Comparison

Seven settings per controller on all 324 scenarios, run once from a clean checkout. Success:
not dropped, at most 1 mm and 0.05 rad in the hand (0.1 and 0.2 rad are secondary).

Primary, at the exposure where C1 keeps 70 % of the **tuning** set (if a curve does not reach
so low: the lowest exposure that all curves cover in tuning):

- P1: C4 against C1. P2: C5 against C3. P3: C5 against C4.

Curves joined by straight lines, never extrapolated. 10 000 resamples of scenarios keep pairs
together. 95 % intervals; Holm's correction over the three.

**What counts as meaningful, fixed now:**

- Success: 10 percentage points or more at equal exposure.
- Force: **at least 10 % less exposure at equal reliability (80 %), with an interval that
  excludes zero.** Reason: 10 % exceeds the 5 % gain error of the sensor, and 1 N at a 10 N grip
  is the smallest change that could matter for the force on an object.

"Demonstrated" needs p < 0.05 after correction. Demonstrated but under the threshold is reported
as real but not practically meaningful. An interval inside +-10 points is called equivalent.

**Predictable and unpredictable loads are always reported apart.** The overall result of a
controller is not called an improvement if on unpredictable loads it is more than 10 points
worse than its comparison partner.

Share of the oracle's advantage recovered: `(S - S_ref) / (S_oracle - S_ref)` with C1 and with C3
as reference, with an interval from the same resamples.

## Size and cost

Phase 05 had a standard error of 1.5-3 points with 270 scenarios. The tuning set gives the value
for these comparisons; the development size of 324 is kept if it finds 10 points with at least
80 % power at Holm's strictest level, and is otherwise enlarged before it is opened.

About 2.5 s per episode and core, four cores: tuning about 6 500 episodes, 1.2 h; comparison
324 x 6 x 7 = 13 608 episodes, 2.5 h.

## Extra studies (exploratory, tuning set, after freezing)

- Delay: sensor, smoothing, control period, inner loop, rate limit, computing time and missed
  deadlines, each changed alone.
- Wrong knowledge: mass, offset, timing and size of the announced motion, motion not announced
  at all, friction below the assumed bound, sensor noise and delay, low force ceiling, unexpected
  loads.
- Prior knowledge of mass and offset instead of identification.

They cannot change the primary conclusions or the frozen design.

## Stopping

One design round. If anticipation shows no meaningful benefit, that is the result. No controller
is added in search of a better one. No arm experiments and no warehouse work in this phase.

## Amendments

1. **After the pilot, before tuning.** The pilot was complete, repeatable and free of warnings,
   and took 0.52 s per episode on four cores. It showed that most failures of C3 to C6 fall within
   70-90 ms of the start of the lift: nothing is known about the object yet, and the grip at the
   lift (6 N in the pilot) is too small for heavy or off-centre ones. C1 does not have this
   problem at high settings, because its swept force is also its force at the lift. Two
   candidates with 15 N at the lift (lower bound 10 or 3 N) are therefore added to the four common
   laws. They apply to C3, C4, C5 and C6 alike, and pass the same stability gates. Tuning takes
   about 11 700 episodes, 1.7 h.
2. **After tuning, before the development set was opened.** No rule changes. Recorded here:
   - Frozen: 15 N at the lift, lower bound 10 N, `lead` 0.15 s. Scores: 0.038 for this law, 0.034 for
     10/10; 0.041, 0.040 and 0.036 for the leads 0.15, 0.10 and 0.05 s. The leads hardly differ.
   - Primary exposure 11.1 N, where C1 keeps 70 % of the tuning set. Standard errors 0.9, 0.1 and
     1.2 points for P1, P2, P3; power for 10 points above 99 %. The size of 324 is kept.
   - A weakness seen now: with a lower bound of 10 N, C3, C4 and C5 use little more than that bound
     at 11.1 N, so they have little room to differ there. The primary point stays as the rule gave
     it. The planned secondary comparisons at 1.25, 1.5 and 2 times this exposure (13.9, 16.7 and
     22.2 N) are therefore shown next to the primary one, and the report must not rest on the
     primary point alone.
   - Tuning was stopped once by a time limit and continued from its stored parts, at the same commit.
3. **Before the extra studies were run.** They use, for every controller, the setting nearest to
   1.25 times the primary exposure (13.9 N) in tuning. At the primary exposure the controllers rest
   on their lower bound most of the time, and faults of the loop or of the knowledge would not show.
4. **Found when the extra studies were first started.** The steadiness check assumed a control period
   of 2 ms and failed for the variants with 1 and 10 ms; it now uses the real one. Results at 2 ms are
   the same. The low ceiling was 12 N, below the tuned 15 N at the lift, which the law refuses; it is
   18 N instead. The example episodes stay at the settings nearest to the primary exposure.
