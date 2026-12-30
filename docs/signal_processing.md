# Causal filters for taxel signals

Command: `tactile-bench study signal-processing`. Tables: `filters.csv`, `detector_trials.csv` in `results/phase_04`. Tuning set only.

**All filters use present and past samples only.** A test feeds each one two signals that differ from sample 50 on and requires
identical output before it. Zero-phase filters, common in offline analysis, are not offered.

![Filters](figures/signal_filters.png)

500 Hz. "Noise left" is for white noise, "lag" behind a steady ramp, "90 %" for a step.

| Filter | Noise left | Lag (ms) | 90 % (ms) | D3 PR-AUC | D1 PR-AUC |
| --- | --- | --- | --- | --- | --- |
| **none** | 1.00 | 0 | 0 | **0.370** | 0.201 |
| Moving average 10 ms | 0.45 | 4 | 8 | 0.362 | 0.191 |
| Moving average 30 ms | 0.26 | 14 | 26 | 0.308 | 0.171 |
| Exponential 5 ms | 0.44 | 4 | 10 | 0.361 | 0.191 |
| Exponential 15 ms | 0.26 | 14 | 34 | 0.315 | 0.172 |
| Median 10 ms | 0.54 | 4 | 4 | 0.347 | 0.191 |
| Median 30 ms | 0.32 | 14 | 14 | 0.293 | 0.172 |
| Low-pass 40 Hz (Butterworth, 2nd order) | 0.42 | 5.5 | 10 | 0.357 | 0.189 |
| Low-pass 15 Hz | 0.26 | 15 | 28 | 0.302 | 0.168 |
| Savitzky-Golay 30 ms | 0.49 | 0 | 8, overshoot 29 % | 0.368 | 0.200 |
| Savitzky-Golay 60 ms | 0.51 | 0 | 8, overshoot 32 % | 0.356 | 0.202 |
| 3 x 3 taxels | | 0 | 0 | 0.326 | 0.196 |
| 3 x 3 taxels and exponential 5 ms | | | | 0.306 | 0.186 |

D3 here with `limit_use`; with `uniformity` the order is similar and all values lie between 0.32 and 0.39.

## What follows

- **Filtering does not improve detection here. Strong filtering harms it.** Removing three quarters of the noise costs 14-15 ms of lag, and that is a bad trade here:
  every feature already pools about twenty taxels, and slip is close when the pattern changes.
- **Differences between no filter and light filters (up to 0.01) are within what another tuning set would change.** The rule picks the highest value,
  so Savitzky-Golay 60 ms was chosen for D3 with moderate errors, by 0.0003 over an exponential. Nothing should be read into that choice.
- Savitzky-Golay follows a ramp without lag and pays with overshoot at a step.
- **Smoothing over neighbours costs 12 %.** It blurs the contrast between edge and centre, the signal itself.
- A filter would matter more where one taxel or a derivative is used. Rates here come from a straight-line fit over 10 samples (20 ms), so they are smoothed already.

**Noise floor:** estimated from the 25 samples before contact, per grasp. A taxel counts as loaded above three times it. Features that divide by the
total shear stay at zero until the shear is six times its noise and 5 % of the normal force.

**Lost and dead taxels** are left out of all sums. That turned out to be a weakness: at 5 % random loss the set of taxels changes every sample, and features built on
rates flicker. See [detector_generalisation.md](detector_generalisation.md#sensors). Holding the last value would be the obvious
remedy. It was not applied, because it was found on the validation set.
