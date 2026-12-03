# RoboCasa: dedicated environment

RoboCasa (kitchen mobile-manipulation simulation, used by the
`swm/RoboCasaNavigateKitchen*` environments) needs its own Python 3.11
environment, separate from the main one.

## Why a separate environment

robocasa v1.x pins exact versions and asserts them at import time
(`numpy==2.2.5`, `mujoco==3.3.1`, `numba==0.61.2`, `scipy==1.15.3`), and it
requires `robosuite>=1.5.2` from the `master` branch. These pins conflict
with the stack used by the other environments. This package never imports
robocasa at module load time (the environment is registered as a lazy
Gymnasium entry point), so isolating it costs nothing.

Do not install robocasa or robosuite into the main environment, and do not
load RoboCasa environments and other MuJoCo-based environments in one Python
process: MuJoCo is a process-level native module and two pinned versions
cannot coexist.

## Install

```bash
uv venv robocasa311 --python 3.11
VENV_PY=$PWD/robocasa311/bin/python

git clone https://github.com/ARISE-Initiative/robosuite.git   # master
git clone https://github.com/robocasa/robocasa.git            # main

(cd robosuite && uv pip install --python "$VENV_PY" -e .)
(cd robocasa  && uv pip install --python "$VENV_PY" -e .)

# This repository, so the eval and collection scripts run in this environment.
uv pip install --python "$VENV_PY" -e '<path-to-this-repo>[format,train]'

# Post-install macro setup
(cd robocasa  && "$VENV_PY" -m robocasa.scripts.setup_macros)
(cd robosuite && "$VENV_PY" robosuite/scripts/setup_macros.py)
```

We used `robosuite` at `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` (v1.5.2)
and `robocasa` at `b4684e6ee37d377cc392e98302a6b916d588b415` (v1.0.1).

Installing robocasa after robosuite downgrades several packages to
robocasa's exact pins; this is expected. Check them afterwards:

```bash
"$VENV_PY" -c "import numpy, mujoco; print(numpy.__version__, mujoco.__version__)"
# 2.2.5 3.3.1
```

`transformers` must match the version used to train the checkpoint being
evaluated. The ViT attention module layout changed after 5.7, so loading a
checkpoint saved under 5.7.0 with a newer version fails with
`Missing key(s) in state_dict`.

## Kitchen assets

```bash
cd robocasa
echo y | "$VENV_PY" -m robocasa.scripts.download_kitchen_assets
```

This downloads about 23 GB.

## Runtime requirements

- `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl` for offscreen rendering.
- A GPU node is recommended; RoboCasa simulations are heavy and use one EGL
  context per environment.
- `ROBOCASA_DATA_ROOT` must point to the folder that holds the
  `NavigateKitchen/{pretrain,target}/navigate_kitchen.hdf5` demonstration
  files.
- The `*_dino3` presets use a frozen DINOv3-ViT-S/16 encoder, loaded from
  the official
  [`facebook/dinov3-vits16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)
  repository on Hugging Face. That repository is gated: accept the DINOv3
  licence on its model page and run `hf auth login` once before training or
  evaluating. On nodes without internet access, set `DINOV3_WEIGHTS_PATH` to
  a local copy instead (a `save_pretrained` directory or Meta's original
  `.pth`). The frozen backbone is never written into checkpoints: they hold
  only the trained modules, and the backbone is restored from the pretrained
  weights when a checkpoint is loaded.

## Running

Run from the repository root with the RoboCasa environment activated:

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python scripts/plan/eval_wm.py \
    --config-name robocasa_nav_kitchen policy=random

MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python \
    scripts/data/collect_robocasa_nav.py \
    num_traj=4 num_shards=2 world.num_envs=1
```

`load_pretrained` rejects a folder that holds more than one `.pt`, so name
the checkpoint file explicitly (`policy=<name>/weights_epoch_<N>.pt`).

To evaluate the released DINOv3 checkpoints with exploration-driven
planning, use the base-only config `robocasa_nav_kitchen_nav` (these models
were trained on the 3-D mobile-base action) with the matching preset, and
choose the start pose on the command line:

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python scripts/plan/eval_wm.py \
    --config-name robocasa_nav_kitchen_nav \
    +experiment=robocasa_nav_kitchen_imf_dino3_explore \
    policy=epic-world-model/robocasa_nav_kitchen_imf_dino3 \
    world.start_distance=1.0 world.start_yaw_offset=90 \
    eval.eval_budget=125
```

`robocasa_nav_kitchen_fm_dino3_explore` is the preset for the flow-matching
checkpoint. To plan without the exploration bonus, leave the preset out and
pass `world.num_envs=1 plan_config.horizon=20 plan_config.receding_horizon=20`
instead; the config then uses its default goal-distance objective.

## Splits

`create_env(..., split=...)` controls the kitchen scene pool and the object
instances:

| `split` | scenes | object instances |
|---|---|---|
| `"target"` | 10 fixed layout/style pairs (held out) | last 5 instances per category |
| `"pretrain"` | 50 layouts x 50 styles | the remaining instances |

## Action and proprioception layout

The default `PandaOmron` robot has a 12-D action:

```
[eef_pos(3), eef_rot(3), gripper(1), base_motion(3), torso(1), mode(1)]
 [0:3)        [3:6)       [6:7)       [7:10)          [10:11)  [11:12)
```

`RoboCasaNavigateKitchenEnv` accepts `action_dims=[7, 8, 9]` (base
forward/side/yaw) for a 3-D navigation-only action space; `step()` scatters
the reduced action back onto the 12-D layout. The same `action_dims` value
is used by `RoboCasaHDF5Dataset`, so it appears in both the training data
yaml and the eval yaml.

Proprioception is 16-D:

```
[base_pos(3), base_quat(4), base_to_eef_pos(3), base_to_eef_quat(4), gripper_qpos(2)]
```
