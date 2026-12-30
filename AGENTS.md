# Project context

Research on tactile slip detection and grip-force control in MuJoCo. Work goes one
phase at a time and stops for review at each phase boundary. The current state is in
`docs/phase_02_report.md`; the roadmap is in `docs/research_plan.md`.

## Rules

- Controllers see `Observation` only. Ground truth stays in `GroundTruth` and in the
  trace's `truth/` channels. Tests enforce this.
- Never tune on development or held-out scenarios, and never open the held-out split
  before the final evaluation (`experiments/scenarios.py`).
- Fix selection rules before running a study. If nothing qualifies, report it and
  change the design, not the rule.
- Do not change contact or solver parameters to improve a result. The one physics
  addition since Phase 01 is `simulation/contact_bias.py`.
- Decoration (`simulation/decoration.py`) must never affect the physics; a test checks it.
- Report negative results. Simulated contact force is not a tactile measurement, and
  excessive force is a damage-risk proxy only.
- One coherent change per commit, no AI attribution, no rewritten history.

## Commands

`uv sync`, then `scripts/check.sh` before every commit. `uv run tactile-bench --help`
lists the experiment commands.
