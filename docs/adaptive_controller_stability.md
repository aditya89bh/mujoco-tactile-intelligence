# Stability of the adaptive controllers

`tactile-bench study adaptive-stability`; tables `results/phase_05/stability_*.csv`. Limits were fixed before the tests, except where noted. Done before any comparison of controllers.

| Gate | Found | Limit | |
|---|---:|---:|---|
| G1 ripple while holding | 0.33 % | 2 % | pass |
| G2 overshoot after a step of load | 15 % | 25 % | pass |
| G3 growth of the ripple | 0.07 % | 1 % | pass |
| G4 no wind-up at the 40 N ceiling | 32 of 32 | all | pass, **test redefined** |
| G5 set-point rate | 200 N/s | 200 N/s | pass |
| G6 more grip lowers the estimated use | 78 of 78 | all | pass |
| G7 missing or invalid sensor data | 48 of 48 | all | pass |

Tested with sensor delays of 0, 5, 10, 20, 30 and 50 ms, on a cuboid, a cylinder and a sphere, with four laws and two targets for each signal.

![Ripple, overshoot and effect of more grip](figures/adaptive_stability.png)

## What failed

- **A lead term.** Adding 50 ms of prediction overshot by up to 35 %. The limit stayed and the design was dropped.
- **The first version of G4 failed in all 16 cases.** It expected the set-point to return towards its floor after an overload. The law follows the reported load, and that stays high: shear remains locked in the skin after a squeeze under load. The test was wrong, not the limit. The new test asks whether the set-point follows its own demand within the time constant. It was written after seeing the failure. 20 of its 32 cases reach the ceiling; the other 12 only test the release.
- **The locked-in shear is real.** After one hard pull the distributed controller with a low target keeps squeezing at nearly 40 N, because the load it sees does not go away.

## Why delay matters so little

Without sliding, the friction force in use is set by the object and the disturbance. Grip changes it only a little, by turning or spreading the contact. Linearised about a steady grasp, the loop gain is 0.12 to 0.87. A gain below 1 at every frequency cannot build up an oscillation at any delay (small-gain theorem). A phase margin is then not defined, because the gain never crosses 1.

**This is a local statement.** It holds for small changes about a grasp that does not slide. It says nothing about a sliding object, a lost contact or the switch between rising and falling. Those cases are covered only by the simulated episodes listed here, which are examples and no proof.

## Faulty sensors

- All frames missing or invalid, or one finger lost: the grip rises once by half after 0.1 s and stays.
- Random or intermittent loss of taxels: the controllers go on with what is left.
- **A sensor stuck at its last value is not noticed.** The grip then stays at the old load. In one case (distributed, load rising) the object was lost. The gate allows this, because it asks for finite and bounded forces, not for a kept object.
- With 30 % of the taxels lost at random, the event-triggered controller raised false alarms up to the 40 N ceiling.

## Alarms when only the grip changes

Neither frozen detector raised an alarm while the grip was held, ramped, stepped or cycled at 2 Hz without a change of load. This is a small test and does not make them ready for operational safety use.
