# Third-party assets

| Directory | Source | Commit | Licence | Changes |
| --- | --- | --- | --- | --- |
| `franka_emika_panda` | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/franka_emika_panda) | `0b8773ab17a2472e819ac366cd9f73d4df352435` | Apache-2.0 | none |

Menagerie derived the model from Franka Emika's `franka_description`, also Apache-2.0.
The MJX variants, example scenes and preview image were left out. Every file kept is
byte-identical to upstream; `CHECKSUMS.sha256` lists them and a test verifies it. Changes
to the robot are made in code (`robot/panda.py`), never in these files.

A licence for the model does not grant use of the maker's trademarks.
