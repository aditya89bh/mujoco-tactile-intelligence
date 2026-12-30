# Physics validation on the arm

`tactile-bench study arm-physics` produces every number here (`results/phase_02/`).

## Summary

| Check | Result |
| --- | --- |
| Friction limit, the 27 cases of Phase 01 on the arm | 0.945-0.992 of prediction (bench: 0.947-0.984) |
| Off-centre grasps, up to 14 mm | 0.977 of the limit analysis |
| Unbalanced object, up to 14 mm | 0.961-0.977 |
| Inertial and rotational loads | 0.85-0.99, explained below; one exception at 1.07 |
| Friction limit at 0.5, 1 and 2 ms | Identical within the resolution of 0.016 |
| Motion of a firmly held object in the hand | At most 3.2 µm (**up to 2.0 mm before the correction below**) |
| Force balance on the object | 2e-14 N |
| Load cell against contact force | 0.087 N; 0.002 N after allowing for the pad's weight |
| Normal-force ripple while sticking | At most 0.005 N |
| Peak joint torque | 56 % of the limit |

## A term missing from MuJoCo's contacts

The first runs showed a firmly held object moving 1-2 mm in the hand during transport,
at a quarter of its friction limit. It would have counted as slip.

MuJoCo computes the reference acceleration of a contact without the velocity-product term
`J̇ q̇`. The bench has only sliding joints, for which the term is zero. On rotating joints
the pads' centripetal acceleration is treated as error, and the contact's damping
balances it with a steady sliding speed of about `a / b`.

| Motion | Uncorrected | Corrected |
| --- | --- | --- |
| 0.24 m along the closing axis in 0.8 s | 1911 µm | 1.6 µm |
| 0.12 m across in 0.6 s | 1244 µm | 1.5 µm |
| Pitch by 45° in 0.8 s | 1549 µm | 1.5 µm |
| Roll by 45° in 0.8 s | 1066 µm | 2.3 µm |
| Turn by 50° in 0.8 s | 1041 µm | 1.5 µm |

The error does not vanish with the timestep (2024 µm at 0.5 ms, 1685 µm at 2 ms), which
separates it from a discretisation error. What remains after the correction does: 0.8,
1.6 and 3.2 µm at 0.5, 1 and 2 ms.

`simulation/contact_bias.py` subtracts the term from the reference acceleration of the
object's contacts between `mj_step1` and `mj_step2`. **This is the only change to the
physics since Phase 01.** Contact stiffness, damping, friction and solver settings are
unchanged, and bench traces are bitwise the same as before. It can be switched off with
`correct_contact_bias`.

The integrator artefact that Phase 01 warned about does not appear: with torque control
and the correction, `euler` and `implicitfast` both give 4.6 µm. Euler with explicit
damping stays the default.

## Friction limit under dynamic load

![Friction limits](figures/arm_friction_limit.png)

The smallest sufficient grip force is found by bisection. The prediction uses the motion
of the gripper and the friction coefficient, never a simulated contact force. For loads
beside the pads' centre it comes from limit analysis: four pad corners, each with sliding
and torsional friction, and the pivot that dissipates least.

**Why measured values lie below 1.** An object counts as slipped after 1 mm. A load that
exceeds the limit briefly moves it less than that. A rigid block between two Coulomb pads,
integrated under the same load (ticks in the figure), predicts the measured limit within
0.04 in every case but one.

Under normal gravity the lift dominates and transport adds little. Seven cases therefore
run at 1 m/s² gravity, where the acceleration under test decides the outcome.

**The exception.** A trapezoidal motion along the closing axis needs 7 % more force than
predicted. Its acceleration steps push the coupled fingers, and the sum of both pad
forces drops to 91 % of the command for about 0.1 s. The object slips 0.9 mm in that
time. Friction is as predicted; the grip is not. A smooth motion of similar acceleration
does not do this. Abrupt acceleration is thus a real disturbance for this gripper.

## Rise of the normal force during slip

| Grip, pull | Bench: mean rise | Arm: mean rise |
| --- | --- | --- |
| 6 N, 3.5 N | 3.7 % | 3.6 % |
| 6 N, 8 N | 35 % | 35 % |
| 12 N, 10 N | 7.3 % | 7.1 % |

The artefact **persists on the arm** with the same size. It belongs to the contact model,
not to the bench. It must not serve as a slip signal, in Phase 04 or elsewhere.

## Sensors in motion

The load cell sits behind the pad, so it also weighs it. The tare removes 0.2 N in the
pose where it was taken. After a turn by 45° up to 0.087 N remains. Real fingertip
sensors behave the same way. Controllers see this error; Phase 03 can model a
compensation.

## Actuators

- The arm never saturated. Joint 2 comes closest.
- A gripper drive with a gain of 0.8 asked for 58 N delivers 48 N at full effort, stays
  stable, and does not wind up.

## Limits of this validation

- It shows that the simulation follows its own friction model. It says nothing about a
  real fingertip.
- The Coulomb-block comparison covers loads through the pads' centre only.
- One friction coefficient serves for sticking and sliding.
- Collision impacts of the arm with its surroundings were not validated.
