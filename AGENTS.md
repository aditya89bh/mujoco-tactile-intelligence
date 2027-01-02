# Project context

Research on tactile slip detection and grip-force control in MuJoCo. Work goes one
phase at a time and stops for review at each phase boundary. The current state is in
`docs/phase_05b_report.md`; the roadmap is in `docs/research_plan.md`.

## Rules

- Controllers see `Observation` only. Ground truth stays in `GroundTruth` and in the
  trace's `truth/` channels. Tests enforce this.
- Never tune on development or held-out scenarios, and never open the held-out split
  before the final evaluation (`experiments/scenarios.py`).
- Fix selection rules before running a study. If nothing qualifies, report it and
  change the design, not the rule.
- Do not change contact or solver parameters to improve a result. Additions since Phase 01:
  `simulation/contact_bias.py`, and the optional fingertip in `simulation/taxels.py`, whose
  gates are in `docs/tactile_physics_validation.md`. Run them again after touching it.
- Slip labels (`label/`, `GroundTruth.patches`) are privileged. The brush model is a
  reference, not a measurement. Never use the grip-force rise during slip as a signal.
- `detection/` runs on observations only and must not import truth; a test checks it. Rules for
  scoring detectors are in `docs/detector_evaluation_protocol.md`. Its validation set has been
  seen, and so has `turn-validate`: develop on train and tune, and record a new set for the next claim.
- Adaptive scenarios (`experiments/adaptive_scenarios.py`): pilot, tuning and development sets are used up.
  So are those of planned motion (`experiments/motion_scenarios.py`). New claims need new scenarios.
  A `MotionPreview` holds commanded motion only, never outside loads. `controllers/` must not import MuJoCo or privileged types.
- Outcome `held` ignores the angle. Off-centre studies must check 0.05 rad as well.
- The compliant fingertip failed arm check A2 and gate T12. Rigid pads stay the arm's default.
- Decoration (`simulation/decoration.py`) must never affect the physics; a test checks it.
- Report negative results. Simulated contact force is not a tactile measurement, and
  excessive force is a damage-risk proxy only.
- One coherent change per commit, no AI attribution, no rewritten history.

## Commands

`uv sync`, then `scripts/check.sh` before every commit. `uv run tactile-bench --help`
lists the experiment commands. `study slip-recording` writes 2.2 GB to the git-ignored
`runs/slip_dataset`, which the other slip studies read.
`study turn-recording` does the same for turning objects (`runs/turn_dataset`).
