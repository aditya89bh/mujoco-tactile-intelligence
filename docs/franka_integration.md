# Franka Panda integration

## Model

`franka_emika_panda` from MuJoCo Menagerie, vendored byte for byte with its licence and
checksums ([source](../src/tactile_intelligence/assets/README.md)). Geometry, inertia,
joint limits, joint damping and torque limits are Menagerie's. All changes are made in
`robot/panda.py`:

| Change | Reason |
| --- | --- |
| Stock fingers replaced by the bench's instrumented fingers | Same pads, load cells and drive as the validated bench |
| Position servos replaced by torque motors with the same limits (87 and 12 N m) | A Panda is commanded in torque at 1 kHz. The servos lag a moving reference by a tenth of its speed |
| Fingers 37 mm longer than Franka's | Tall objects must clear the palm. At 27 mm the bottle's cap touched it |
| Finger armature set to zero | The arm's defaults would have added 0.1 kg to each finger |

The object is a free body. Nothing attaches it to the gripper; friction alone holds it.

The gripper is not the stock Franka Hand. Its drive delivers up to 60 N per finger with a
configurable gain error, against the Franka Hand's rated 70 N continuous, and its fingers
are custom.

## Frames

| Frame | Definition |
| --- | --- |
| World | Origin at the robot base, x across the bench, z up, bench top at z = 0 |
| `panda_link0` ... `panda_link7`, `panda_hand` | As in Franka's URDF |
| Gripper | Midway between the pads. x closing axis, z opposite to the approach. 140 mm ahead of `panda_hand` |
| Pad | x along the inward normal, as on the bench |

Forward kinematics agrees with the joint origins of Franka's URDF, and the rotations of
the gripper and pad frames are tested against load-cell readings in tilted poses.

## Control

- **Joint level**: computed torque with a natural frequency of 60 rad/s and critical
  damping. The controller knows the arm but not the payload. Tracking stays within
  1.6 mrad during a pick and place; torque peaks at about 60 % of the limit.
- **Joint-space moves**: synchronised minimum-jerk paths.
- **Cartesian moves**: straight lines and rotations with minimum-jerk or trapezoidal
  speed, solved by inverse kinematics along the path.
- **Inverse kinematics**: damped least squares to 1 µm and 1 µrad. The redundant joint
  settles near the home posture for single poses and follows continuity along paths.
- **Limits**: position (with 0.02 rad margin), velocity and acceleration limits of the
  Panda are checked on the complete plan before the arm moves. A violation ends the task
  as `unreachable`, without motion.

## Task sequence

Approach, grasp, lift, then any sequence of hold, transport, rotate and place, then
release, retreat and home. `experiments/manipulation.py` executes it.

| Failure | Detected by | Reaction |
| --- | --- | --- |
| Unreachable pose or limit violation | Planner | No motion |
| Failed grasp | Load cells after closing | Open, back off, try again; at most `max_attempts` |
| Drop | Load cells while carrying, 50 ms | Stop, open, rise, return home |
| Tracking error, saturation, non-finite state | Encoders and commanded torque | Stop and **keep the grip** |

The monitor uses only signals that a real cell has. Recovery is tried once; if it fails
the arm stands still.

## Preparation for ROS 2

Documentation only. No ROS 2 code exists.

| Topic | State and proposal |
| --- | --- |
| Joint names | `panda_joint1` ... `panda_joint7`, identical to the URDF |
| Finger names | MJCF uses `left_finger` and `right_finger`. The description package should name its joints `panda_finger_joint1` and `panda_finger_joint2`, as Franka does, and map them |
| URDF and MJCF consistency | Arm: compare joint origins, axes, limits and link inertias numerically in a test. Today's test covers the origins. Inertias of Menagerie and Franka's URDF have **not** been compared. The custom fingers need a new Xacro |
| Command interfaces | `effort` per arm joint, `effort` for the gripper drive |
| State interfaces | `position`, `velocity`, `effort` per joint; `force.x/y/z` per fingertip |
| Gripper controller | C0 and C1 as controller plugins at 500 Hz. The standard gripper action controller commands a position and cannot regulate force |
| Sensor messages | `geometry_msgs/WrenchStamped` per fingertip, in the pad frame, stamped with simulation time. A taxel array needs a custom message |
| Simulation clock | The hardware component publishes `/clock` once per physics step or decimated. Controllers use `use_sim_time` |
| `ros2_control` | One `SystemInterface` that owns the MuJoCo model, steps it in `write()` and applies the contact correction between `mj_step1` and `mj_step2` |
| Arm trajectories | `joint_trajectory_controller` in effort mode replaces the computed-torque loop, or a port of it. Its tracking must be measured again |

Order of work and risks are in the [ROS 2 plan](ros2_integration_plan.md).

## Not verified

- Dynamics have not been compared with a real Panda or with Franka's dynamic model.
- Joint friction, elasticity and torque noise are absent.
- Self-collision and collision with the cell are detected during execution but are not
  part of the planner. The planned paths were checked by running them.
