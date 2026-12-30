# mujoco-tactile-intelligence

Can tactile and force feedback let a robot detect slip, regulate its grip and hold
objects without dropping or over-squeezing them? This repository studies that question
in [MuJoCo](https://mujoco.org), with strong conventional baselines and negative
results included.

> **Status: Phase 01 of 12, simulation only.** There is a validated gripper bench and
> two baseline controllers. Slip detection, tactile arrays, adaptive control, the
> three industrial stations and ROS 2 are planned, not implemented. Nothing here has
> been compared with hardware.

![Gripper bench holding a cuboid, with contact forces](docs/figures/bench.png)

## Findings so far

1. **The bench reproduces Coulomb friction.** In 27 combinations of shape, mass and
   friction, the smallest force that lifts an object is 0.95-0.98 of the analytical
   requirement at peak acceleration.
2. **Closed-loop force control regulates force much better but does not hold measurably
   more objects.** With an uncalibrated drive, C1 cuts the hold-force error at a 20 N
   target from 1.5 N to 0.0002 N. Across 60 paired scenarios per setting, no difference
   in success was detected. What decides success is whether the setpoint suits the
   object, and neither baseline can adapt it.
3. **Default-looking contact settings can fake slip signals.** With a stiff pad, the
   normal force chatters by up to 127 % of the command while an object slides. A slip
   detector could learn that artefact. The bench uses a compliant pad that avoids it.

Details: [Phase 01 report](docs/phase_01_report.md).

## Quick start

Needs [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the locked
dependencies.

```bash
uv sync
```

```bash
uv run tactile-bench run configs/stable_grasp.toml
```

This prints the outcome and writes the trace and a manifest to `runs/`. To watch an
episode on Linux:

```bash
uv run tactile-bench view configs/disturbed_hold.toml
```

macOS needs MuJoCo's own launcher:

```bash
uv run mjpython -m tactile_intelligence view configs/disturbed_hold.toml
```

Run every check:

```bash
scripts/check.sh
```

## Documentation

| Document | Content |
| --- | --- |
| [Research plan](docs/research_plan.md) | Questions, hypotheses, controllers, 12-phase roadmap |
| [Architecture](docs/architecture.md) | Packages, boundaries, technical decisions |
| [Physics assumptions](docs/physics_assumptions.md) | Conventions, solver settings, known artefacts |
| [Experimental protocol](docs/experimental_protocol.md) | Outcomes, splits, statistics, reproduction |
| [Environment design](docs/environment_design.md) | Proposed stations and asset licences |
| [ROS 2 plan](docs/ros2_integration_plan.md) | Proposed Jazzy integration |
| [Phase 01 report](docs/phase_01_report.md) | Results, limitations, open questions |

## Licence

[MIT](LICENSE). The repository contains no third-party assets.
