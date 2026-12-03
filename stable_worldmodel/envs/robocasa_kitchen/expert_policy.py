"""Greedy base-navigation expert for swm/RoboCasaNavigateKitchen*-v0.

Drives the mobile base straight toward the goal xy, then finishes by
aligning yaw to the goal orientation. No obstacle avoidance (accepted
limitation — RoboCasa kitchens have counters/islands the controller does
not perceive; this only lowers dataset-collection success rate, it does
not affect correctness of the geometry below).

The policy implements the :class:`stable_worldmodel.policy.Policy`
protocol so it can be passed straight to ``World.set_policy``.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from stable_worldmodel.policy import Policy


# Dataset-layout (12-D) action indices, mirrors
# `stable_worldmodel.envs.robocasa_kitchen.env`.
_GRIPPER_IDX = 6
_BASE_FWD_IDX = 7
_BASE_LAT_IDX = 8
_BASE_ROT_IDX = 9
_MODE_IDX = 11

# Radius (meters) at which the pre-dock waypoint counts as captured and
# the policy switches to the final straight-to-goal approach.
_DOCK_CAPTURE = 0.15

# Hysteresis exit radius (meters) for the sticky terminal-alignment
# mode. Must stay inside the task's 0.20 m success radius.
_EXIT_TOL = 0.18


def _quat_xyzw_to_yaw(quat: np.ndarray) -> float:
    """Extract yaw (rotation about +z) from a scalar-last quaternion.

    robosuite represents quaternions scalar-last ``(x, y, z, w)``
    (departs from MuJoCo's native scalar-first ``(w, x, y, z)`` —
    documented ``robosuite.utils.transform_utils`` behavior). ``proprio``
    / ``goal_proprio``'s ``[3:7]`` slot follows that same convention (see
    ``stable_worldmodel/envs/robocasa_kitchen/env.py``'s module
    docstring). Kept as an independent local helper (rather than
    importing from ``env.py``) so this module has no dependency on the
    env's internals — mirrors ``miniworld_rooms/expert_policy.py``'s own
    local ``_wrap_pi``.

    Live-verified: the yaw recovered from ``robot0_base_quat`` via this
    helper matches the yaw of the ``mobilebase0_base`` body's rotation
    matrix to numerical precision (xyzw confirmed).
    """
    x, y, z, w = (
        float(v) for v in np.asarray(quat, dtype=np.float64).reshape(4)
    )
    return float(
        np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    )


def _wrap_pi(angle: float) -> float:
    """Wrap to ``(-pi, pi]``."""
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class NavigateKitchenExpertPolicy(Policy):
    """Greedy drive-then-align policy for the NavigateKitchen base task.

    Per env, in the robot's *current* heading frame (robosuite base
    actions are local: ``+base_fwd`` drives forward along the robot's
    current facing, not along a world axis):

    1. While farther than ``dock_offset`` from the goal, drive toward a
       *pre-dock* waypoint ``dock_offset`` meters behind the goal along
       the goal yaw (the fixture faces the goal pose, so the pre-dock
       point sits in open floor). Rotate in place while the heading
       error to the waypoint exceeds ``align_tol``; otherwise drive
       forward with a proportional heading correction mixed into
       rotation.
    2. Inside ``dock_offset``: final approach straight to the goal
       point — the docking leg leaves the heading roughly at the goal
       yaw already, so arrival needs little terminal rotation (a large
       terminal rotation physically drifts the base and can oscillate
       it back out of the success radius; verified live).
    3. Once within ``pos_tol``: rotate in place until the yaw error to
       the goal orientation drops below ``yaw_tol``, then emit zeros.

    Output is a ``(12,)`` dataset-layout action per env: dims ``0:6``
    (arm) and dim ``10`` (torso) are always ``0`` (this expert never
    moves the arm), dim ``6`` (gripper) is ``-1.0``, dims ``7:10`` are
    the base command ``[forward, lateral, rotation]`` (``lateral`` is
    always ``0`` — this expert never strafes), and dim ``11`` (base
    mode) is ``+1.0`` (navigation mode).

    Args:
        pos_tol: Base xy distance (meters) below which the policy
            switches from "drive toward goal" to "align final yaw".
            Keep inside the task's 0.20 m success radius.
        align_tol: Heading misalignment (radians) above which the
            policy rotates in place instead of driving.
        yaw_tol: Terminal yaw tolerance (radians). Must sit inside the
            task's success band (``cos(err) >= 0.98`` -> ~0.20 rad).
        dock_offset: Distance (meters) of the pre-dock waypoint behind
            the goal along the goal yaw.
        fwd_gain: Proportional gain mapping remaining distance (clamped
            to ``[0, 1]`` meters) to the forward action component.
        turn_gain: Proportional gain mapping heading/yaw error (as a
            fraction of pi) to the rotation action component.
        min_fwd: Magnitude floor on the forward command while driving —
            without it the proportional law decays asymptotically and
            stalls just outside the success radius.
        min_turn: Magnitude floor on the rotation command while turning.
        action_noise_p: Probability of adding small Gaussian noise to
            the base command on a given env — diversifies collected
            datasets. ``0.0`` (default) disables noise.
        seed: Seed for the noise RNG.
    """

    def __init__(
        self,
        pos_tol: float = 0.12,
        align_tol: float = 0.25,
        yaw_tol: float = 0.12,
        dock_offset: float = 0.35,
        fwd_gain: float = 1.0,
        turn_gain: float = 1.0,
        min_fwd: float = 0.5,
        min_turn: float = 0.3,
        action_noise_p: float = 0.0,
        seed: int | None = None,
    ) -> None:
        # `pos_tol` sits inside the task's 0.20 m success radius with
        # margin for the small positional drift terminal rotation causes.
        self.pos_tol = float(pos_tol)
        self.align_tol = float(align_tol)
        self.dock_offset = float(dock_offset)
        # Terminal alignment is sticky (per-env flag): entered at
        # `pos_tol`, only exited beyond `_EXIT_TOL`. Without hysteresis
        # the rotation's positional drift flips the mode at the
        # `pos_tol` boundary every few steps and alignment never
        # completes (verified live: the base parks at dist ~0.12 and
        # oscillates rot +/- forever).
        self._aligning: np.ndarray | None = None
        # Final-heading tolerance. Must sit inside the task's success
        # band (`cos(yaw_err) >= 0.98` -> |err| <= ~0.20 rad), unlike
        # `align_tol` which only gates *driving* while far away.
        self.yaw_tol = float(yaw_tol)
        self.fwd_gain = float(fwd_gain)
        self.turn_gain = float(turn_gain)
        # Command floors: the base controller integrates velocity
        # commands (~0.01 m per step at full forward command), so a
        # purely proportional law decays asymptotically and stalls just
        # outside the success radius. Verified live: without the floor
        # the base creeps from 0.28 m to 0.20 m over 300 steps and
        # never converges.
        self.min_fwd = float(min_fwd)
        self.min_turn = float(min_turn)
        self.action_noise_p = float(action_noise_p)
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.env: gym.Env | None = None

    def set_env(self, env: gym.Env) -> None:
        self.env = env
        spec = getattr(env, 'spec', None)
        if spec is None:
            sub_envs = getattr(env, 'envs', None)
            assert sub_envs, 'expected vectorized env with .envs attribute'
            spec = sub_envs[0].spec
        assert spec is not None, 'env must have a spec'
        assert 'RoboCasaNavigateKitchen' in spec.id, (
            'NavigateKitchenExpertPolicy expects '
            f'swm/RoboCasaNavigateKitchen*, got {spec.id}'
        )

    def set_seed(self, seed: int) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def _floored(value: float, floor: float) -> float:
        """Sign-preserving magnitude floor, clipped to ``[-1, 1]``."""
        if value == 0.0:
            return 0.0
        magnitude = min(1.0, max(abs(float(value)), floor))
        return magnitude if value > 0 else -magnitude

    def get_action(self, infos: dict) -> np.ndarray:
        proprio = np.asarray(infos['proprio'])
        goal_proprio = np.asarray(infos['goal_proprio'])
        if proprio.ndim == 3:  # (n_envs, history, D) -> take last frame
            proprio = proprio[:, -1]
        if goal_proprio.ndim == 3:
            goal_proprio = goal_proprio[:, -1]
        n_envs = proprio.shape[0]

        actions = np.zeros((n_envs, 12), dtype=np.float32)
        actions[:, _GRIPPER_IDX] = -1.0
        actions[:, _MODE_IDX] = 1.0

        if self._aligning is None or self._aligning.shape[0] != n_envs:
            self._aligning = np.zeros(n_envs, dtype=bool)

        for i in range(n_envs):
            cx, cy = float(proprio[i, 0]), float(proprio[i, 1])
            cyaw = _quat_xyzw_to_yaw(proprio[i, 3:7])
            gx, gy = float(goal_proprio[i, 0]), float(goal_proprio[i, 1])
            gyaw = _quat_xyzw_to_yaw(goal_proprio[i, 3:7])

            dx, dy = gx - cx, gy - cy
            dist = float(np.hypot(dx, dy))

            fwd = 0.0
            rot = 0.0

            # sticky terminal-alignment mode with hysteresis; an env
            # auto-reset naturally clears the flag (dist jumps >> exit
            # radius on the new episode's first step).
            if self._aligning[i] and dist > _EXIT_TOL:
                self._aligning[i] = False
            elif dist <= self.pos_tol:
                self._aligning[i] = True

            if not self._aligning[i]:
                # docking leg: head for the pre-dock waypoint
                # `dock_offset` behind the goal along the goal yaw —
                # until either the waypoint is captured (within
                # `_DOCK_CAPTURE`) or we are already inside the dock
                # radius. Both conditions are needed: gating on
                # `dist > dock_offset` alone jitters at the boundary
                # when the robot reaches the dock point from a
                # non-collinear direction (verified live).
                dock_x = gx - self.dock_offset * float(np.cos(gyaw))
                dock_y = gy - self.dock_offset * float(np.sin(gyaw))
                dock_dist = float(np.hypot(dock_x - cx, dock_y - cy))
                if dock_dist > _DOCK_CAPTURE and dist > self.dock_offset:
                    wx, wy = dock_x, dock_y
                else:
                    # final approach: straight to the goal point.
                    wx, wy = gx, gy
                wdx, wdy = wx - cx, wy - cy
                wp_dist = float(np.hypot(wdx, wdy))
                heading_ref = (
                    float(np.arctan2(wdy, wdx))
                    if wp_dist > 1e-3
                    else gyaw  # standing on the waypoint: face goal yaw
                )
                heading_err = _wrap_pi(heading_ref - cyaw)
                if abs(heading_err) > self.align_tol:
                    rot = self._floored(
                        self.turn_gain * heading_err / np.pi, self.min_turn
                    )
                else:
                    # The base controller's speed is strongly sub-linear
                    # in the command (~33 mm/step at 1.0 but ~1.5 mm/step
                    # at 0.3, measured live), so scale the proportional
                    # term up and keep a high floor — a timid final
                    # approach burns hundreds of steps.
                    fwd = float(
                        np.clip(
                            self.fwd_gain * max(2.0 * dist, self.min_fwd),
                            0.0,
                            1.0,
                        )
                    )
                    rot = (
                        0.5
                        * self.turn_gain
                        * float(
                            np.clip(heading_err / self.align_tol, -1.0, 1.0)
                        )
                    )
            else:
                yaw_err = _wrap_pi(gyaw - cyaw)
                if abs(yaw_err) > self.yaw_tol:
                    rot = self._floored(
                        self.turn_gain * yaw_err / np.pi, self.min_turn
                    )
                # else: aligned within tolerance -> zeros (episode done).

            if self.action_noise_p > 0.0 and (
                self._rng.random() < self.action_noise_p
            ):
                fwd += float(self._rng.normal(0.0, 0.1))
                rot += float(self._rng.normal(0.0, 0.1))

            actions[i, _BASE_FWD_IDX] = np.clip(fwd, -1.0, 1.0)
            actions[i, _BASE_ROT_IDX] = np.clip(rot, -1.0, 1.0)
            # actions[i, _BASE_LAT_IDX] stays 0 — this expert never strafes.

        return actions
