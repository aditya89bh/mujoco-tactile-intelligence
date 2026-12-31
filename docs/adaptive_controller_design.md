# Adaptive grip controllers

Code: `controllers/load.py` (what the skin says about the load) and `controllers/adaptive.py` (what the grip does with it). Rules of the comparison: [protocol](phase_05_experimental_protocol.md).

All forces are **per finger**. The two fingers press against each other, so 40 N per finger is 40 N of squeeze on the object, not 80 N.

## Structure

```
tactile frames -> estimate of load -> set-point law -> rate limit 200 N/s, floor, 40 N ceiling -> C1 force loop -> gripper
```

Only the first two boxes differ between controllers. The C1 loop, its gains, the sampling (2 ms), the sensor delay, the rate limit and the effort limit are shared. C0 is the exception: it is the fixed effort of Phase 01, without a force loop.

| Name | Set-point after the lift | Sees |
|---|---|---|
| C0 | none, fixed effort | nothing |
| C1 | constant | grip force |
| C2 distributed / aggregate | base force plus a step for every alarm of a frozen Phase 04 detector | taxels / their totals |
| Yoked | the steps of a C2 episode from *another* scenario of the same family | nothing about its own object |
| C3 aggregate / distributed | continuous: keeps the used share of friction at a target | taxel totals / taxel pattern |
| Only demand, only friction | C3 with one of the two pattern parts | mixed |
| Oracle | true need times a factor | privileged, a bound and no candidate |

## Used share of friction

`u = D / (mu N)`: friction force in use `D`, normal force `N`, friction coefficient `mu`. It has no unit, and is 1 when the whole contact slides. A target of 0.5 means "use half of what is available". Both versions apply the same smoothing (5 samples) to the same erroneous taxels.

**Aggregate.** `T` is the length of the summed shear force and `M` the moment of the shear forces about the centre of pressure.

```
D  = sqrt(T^2 + (M / (8/15 a))^2),   a = 4.224 mm * (N / 1 N)^0.25
mu = 0.2, assumed: the totals do not reveal it
```

`8/15 a` is the lever at which friction resists turning, for a rounded pressure distribution on a patch of radius `a`.

**Distributed.** Shear of every taxel, after removing the part that comes from the curved surface and the part that noise adds to a length.

```
D  = sum over taxels of |shear|
mu = largest value since the lift of the 0.9 quantile of |shear| / normal; limited to 0.2 ... 1.2
```

Where the edge of the contact already slides, shear over normal force *is* the friction coefficient. Before that it is only a lower bound, so the controller grips more than needed, not less.

## Set-point law of C3

```
wanted = D / (mu * target)
set-point rises to wanted at once (within the rate limit)
set-point falls to wanted with a time constant of 0.5 s
floor <= set-point <= 40 N
```

- **It is feed-forward from the load.** Without sliding, `D` is set by the object's weight and the disturbance, not by the grip. So more grip hardly changes `wanted`, and the feedback loop is weak. That is the reason for the large delay margins in the [stability tests](adaptive_controller_stability.md).
- **No integrator, no wind-up.** `wanted` is limited to 40 N before the slow release.
- **Without a usable sensor** the grip stays as it is. After 0.1 s it rises once by half and then stays.

## Set-point law of C2

An alarm adds a share of the base force. A lasting alarm repeats the step every 0.1 s. Steps may fade; tuning decides. The detectors are those of Phase 04, unchanged and **not ready for operational safety use**.

## What this comparison can and cannot separate

The totals come from the same taxels as the pattern. The comparison therefore asks what *spatial information* is worth, not which sensor to buy. A separate force and torque cell is simulated as a side study, with assumed errors that describe no product.
