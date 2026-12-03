"""OGBench visual scene environment for goal-conditioned eval.

Subclasses :class:`SceneEnv` with ``ob_type='pixels'`` and exposes the
``proprio -> state`` / ``proprio -> goal`` helpers consumed by
:meth:`stable_worldmodel.World.evaluate_from_dataset` through its ``callables``
mechanism.

The ``visual_scene/visual-scene-noisy-v0`` dataset stores ``qpos || qvel`` per
step in its ``proprio`` column (see ``scripts/data/convert_ogbench_visual.py``
for the convention), so ``set_state_from_proprio`` simply splits the vector
back into qpos / qvel and forwards to :meth:`SceneEnv.set_state`.

Success bar mirrors OGBench's own task-mode tolerances
(:meth:`SceneEnv._compute_successes`):

- cube xyz within 0.04 m of the goal cube position
- drawer / window joint position within 0.04 of the goal value

The button-state subgoal is intentionally dropped here because the dataset
``proprio`` (qpos || qvel only) does not carry button on/off state, so we
cannot recover the goal button state from a 49-d vector.
"""

import mujoco
import numpy as np

from stable_worldmodel.envs.ogbench.scene_env import SceneEnv


# OGBench scene tolerances for the cube / drawer / window subgoals — match
# `_compute_successes` in scene_env.py.
_CUBE_TOL = 0.04
_DRAWER_TOL = 0.04
_WINDOW_TOL = 0.04


class VisualSceneEnv(SceneEnv):
    """SceneEnv variant for goal-conditioned visual eval.

    Differences from the bare :class:`SceneEnv`:

    - Pinned to ``ob_type='pixels'``, 224x224, ``render_mode='rgb_array'``.
    - ``mode='data_collection'`` so :meth:`initialize_episode` does not try to
      read an unset ``cur_task_info`` (task mode would require a preselected
      ``reward_task_id`` plus a prior ``set_tasks`` call). Eval overrides the
      reset state via ``set_state_from_proprio`` anyway, so the random
      data-collection initialization is irrelevant.
    - ``terminate_at_goal=False`` so the eval ``eval_budget`` controls rollout
      length rather than the env's own per-step success check (mirrors every
      other goal-conditioned eval in the repo).
    - Adds ``set_state_from_proprio`` and ``set_goal_from_proprio`` and a
      ``step`` override that flags ``terminated`` once the cube xyz / drawer
      pos / window pos are within OGBench's per-object tolerances of the goal.
    """

    def __init__(
        self,
        ob_type='pixels',
        render_mode='rgb_array',
        width=224,
        height=224,
        mode='data_collection',
        terminate_at_goal=False,
        **kwargs,
    ):
        super().__init__(
            ob_type=ob_type,
            render_mode=render_mode,
            width=width,
            height=height,
            mode=mode,
            terminate_at_goal=terminate_at_goal,
            **kwargs,
        )
        self.env_name = 'VisualScene'
        self._goal_proprio = None
        self._goal_cube_xyz = None
        self._goal_drawer_pos = None
        self._goal_window_pos = None

    def reset(self, *args, **kwargs):
        # Clear stale goal so a previous episode's goal doesn't trigger a
        # premature termination before the eval callables re-plant it.
        self._goal_proprio = None
        self._goal_cube_xyz = None
        self._goal_drawer_pos = None
        self._goal_window_pos = None
        return super().reset(*args, **kwargs)

    def step(self, action):
        ob, reward, terminated, truncated, info = super().step(action)
        if self._goal_cube_xyz is not None:
            cube_xyz = self._data.joint('object_joint_0').qpos[:3]
            cube_ok = (
                float(np.linalg.norm(cube_xyz - self._goal_cube_xyz))
                <= _CUBE_TOL
            )
            drawer_ok = (
                abs(
                    float(self._data.joint('drawer_slide').qpos[0])
                    - self._goal_drawer_pos
                )
                <= _DRAWER_TOL
            )
            window_ok = (
                abs(
                    float(self._data.joint('window_slide').qpos[0])
                    - self._goal_window_pos
                )
                <= _WINDOW_TOL
            )
            if cube_ok and drawer_ok and window_ok:
                terminated = True
                self._success = True
                info['success'] = True
        return ob, reward, terminated, truncated, info

    def set_state_from_proprio(self, proprio):
        proprio = np.asarray(proprio, dtype=np.float64).reshape(-1)
        nq, nv = self._model.nq, self._model.nv
        assert proprio.shape == (nq + nv,), (
            f'proprio shape {proprio.shape} != (nq+nv,)=({nq + nv},)'
        )
        # SceneEnv.set_state requires `button_state_<i>` kwargs (it
        # rebuilds the discrete button state from them). Our `proprio`
        # column is qpos||qvel only, so forward whatever button state the
        # current episode happens to be in — randomly assigned by reset.
        button_kwargs = {
            f'button_state_{i}': int(self._cur_button_states[i])
            for i in range(self._num_buttons)
        }
        self.set_state(proprio[:nq], proprio[nq : nq + nv], **button_kwargs)

    def set_goal_from_proprio(self, goal_proprio):
        self._goal_proprio = np.asarray(
            goal_proprio, dtype=np.float32
        ).reshape(-1)
        nq, nv = self._model.nq, self._model.nv

        # Briefly apply the goal qpos/qvel to the simulation just to read
        # back the per-object joint positions through mujoco's joint-name
        # API. This avoids hard-coding qpos slice indices, which depend on
        # the compiled mujoco model layout.
        saved_qpos = self._data.qpos.copy()
        saved_qvel = self._data.qvel.copy()
        self._data.qpos[:] = self._goal_proprio[:nq]
        self._data.qvel[:] = self._goal_proprio[nq : nq + nv]
        mujoco.mj_forward(self._model, self._data)

        self._goal_cube_xyz = (
            self._data.joint('object_joint_0').qpos[:3].copy()
        )
        self._goal_drawer_pos = float(self._data.joint('drawer_slide').qpos[0])
        self._goal_window_pos = float(self._data.joint('window_slide').qpos[0])

        # Restore the live state — set_state_from_proprio is invoked
        # before us in the callables list, so we must not leave the goal
        # state in qpos/qvel.
        self._data.qpos[:] = saved_qpos
        self._data.qvel[:] = saved_qvel
        mujoco.mj_forward(self._model, self._data)
