# Environment design

Proposals for Phases 02, 06 and 07. **Nothing on this page is implemented.**

## Shared design

- Each station implements `GraspEnvironment` and reuses the sensors, controllers,
  recorder and metrics of the bench.
- Visual meshes and primitive collision geometry are separate. Contacts that decide a
  grasp use primitives, whose behaviour Phase 01 has validated.
- One material set: light grey aluminium extrusion, dark powder-coated steel, neutral
  work surfaces, a single safety accent colour.
- Every station has overview, operator, gripper close-up and top cameras.
- Before use, each arm and gripper must repeat the bench's friction-limit and in-hand
  motion checks.

## Candidate assets

Licences read from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
at commit `0b8773ab` on 2026-12-30.

| Model | Licence | Intended use |
| --- | --- | --- |
| `franka_emika_panda` | Apache-2.0 | Laboratory arm (required) |
| `franka_fr3` | Apache-2.0 | Alternative to the Panda |
| `universal_robots_ur5e` | BSD-3-Clause style, ROS-Industrial | Delicate handling arm |
| `universal_robots_ur10e` | BSD-3-Clause style, ROS-Industrial | Warehouse arm, for reach |
| `kuka_iiwa_14` | BSD-3-Clause (via Drake) | Alternative arm |
| `robotiq_2f85` | BSD-2-Clause, ROS-Industrial | Gripper for the UR arms |

Vendored files keep their licence, upstream commit and checksums, as in the earlier
repositories. Benches, trays, conveyor, bins and packages will be modelled here, which
avoids unclear licences. A model's licence does not grant use of the maker's
trademarks.

The 2F-85 is an underactuated linkage, so its jaw force depends on opening. The bench
does not represent this; the warehouse phase needs its own force calibration.

## Station 01: industrial tactile laboratory (Phase 02)

```
        camera mast
   ┌─────────────────────────────┐   1.8 x 0.9 m bench, extrusion frame
   │ [trays]   [calibration]     │
   │              (Panda base)   │
   │ [disturbance rig]  [scale]  │
   └─────────────────────────────┘
```

Panda with an instrumented parallel jaw, interchangeable objects, a calibration
fixture with a known reference load, and a linear actuator that pushes or pulls the
held object. The actuator replaces the bench's ideal external wrench with a contact.

## Station 02: warehouse sorting (Phase 06)

```
   infeed conveyor ═══════►  [pick zone]  ──►  bins A | B | C
                              (UR10e)
```

Cartons, tubs and bottles with varied mass distribution and friction. The main new
physics is inertial load during transport. The conveyor is a velocity-controlled
surface; its contact behaviour needs its own validation.

## Station 03: delicate handling (Phase 07)

```
   [presentation tray]  ──►  (UR5e)  ──►  [packaging cell]
```

Fruit-like compliant objects, glass containers, thin-walled packs. Each object
carries a force limit that serves as a **damage-risk proxy**. Compliant objects need a
deformable or lumped model, which must be validated separately before any result about
compliance is reported.
