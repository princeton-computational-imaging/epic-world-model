"""Heuristic policy for ``swm/CarRacing-v0`` dataset collection.

CarRacing has no scripted expert in the upstream codebase — the standard
recipe in the literature is to bootstrap behavior from short PPO checkpoints
or from human play. For dataset bootstrapping in :mod:`stable_worldmodel`
we ship a deterministic visual heuristic that:

1. Looks at the rendered patch ahead of the car (the green/grey pixels of
   the track in front).
2. Computes the centroid of road pixels in a rectangular region above the
   car position.
3. Sets ``steer`` proportional to the lateral deviation of that centroid
   from the camera center, ``gas`` based on a constant base throttle (with
   a mild brake when steering hard).

This matches the "random/heuristic teacher" pattern used by other simple
policies in this repo (e.g. :class:`stable_worldmodel.envs.pusht.WeakPolicy`)
and produces datasets that are good enough for world-model pretraining,
even if not optimal for return.

The policy implements the :class:`stable_worldmodel.policy.Policy` protocol
so it can be passed straight to ``World.set_policy``.
"""

from __future__ import annotations


import gymnasium as gym
import numpy as np

from stable_worldmodel.policy import Policy


class HeuristicCarRacingPolicy(Policy):
    """Vision-based heuristic policy for CarRacing dataset collection.

    Args:
        gas: Base throttle in ``[0, 1]`` applied at every step.
        brake: Brake intensity applied when ``|steer| > brake_steer_thresh``.
        brake_steer_thresh: Steering magnitude above which braking kicks in.
        steer_gain: Multiplier applied to the road centroid offset.
        action_noise: Stddev of zero-mean Gaussian noise added to actions
            before clipping (helps to diversify the dataset distribution).
        seed: Seed for the noise generator.
    """

    def __init__(
        self,
        gas: float = 0.3,
        brake: float = 0.1,
        brake_steer_thresh: float = 0.6,
        steer_gain: float = 0.05,
        action_noise: float = 0.05,
        seed: int | None = None,
    ) -> None:
        assert 0.0 <= gas <= 1.0
        assert 0.0 <= brake <= 1.0
        self.gas = float(gas)
        self.brake = float(brake)
        self.brake_steer_thresh = float(brake_steer_thresh)
        self.steer_gain = float(steer_gain)
        self.action_noise = float(action_noise)
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.discrete = False
        self.env: gym.Env | None = None

    def set_env(self, env: gym.Env) -> None:
        self.env = env
        # Vectorized envs don't expose .spec at the top level — walk one level
        # in to find the inner spec, like WeakPolicy does.
        spec = getattr(env, 'spec', None)
        if spec is None:
            sub_envs = getattr(env, 'envs', None)
            assert sub_envs, 'expected a vectorized env with .envs attribute'
            spec = sub_envs[0].spec
        assert spec is not None, 'env must have a spec'
        assert 'CarRacing' in spec.id, (
            f'HeuristicCarRacingPolicy expects swm/CarRacing-v*, got {spec.id}'
        )
        self.discrete = isinstance(env.action_space, gym.spaces.Discrete) or (
            hasattr(env.action_space, 'nvec')
        )

    def set_seed(self, seed: int) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def get_action(self, infos: dict) -> np.ndarray:
        """Compute one action per env from the rendered camera patch.

        The wrapper stack stores the rendered patch under ``pixels`` (after
        resizing to ``image_shape``). Even at 96x96, the road is roughly the
        darkest cluster of pixels — we compute the centroid of pixels darker
        than a simple threshold in a band ahead of the car (rows
        [H/4 : H*3/4], cols [W/4 : 3*W/4]) and steer toward it.
        """
        pixels = infos['pixels']
        # Drop history dim if present (history_size > 1). Wrapper stacks as
        # leading dim; we want the most recent frame.
        if pixels.ndim == 5:
            frames = pixels[:, -1]
        else:
            frames = pixels
        n_envs = frames.shape[0]

        actions = np.zeros((n_envs, 3), dtype=np.float32)
        for i in range(n_envs):
            steer = self._steer_from_pixels(frames[i])
            gas = self.gas
            brake = self.brake if abs(steer) > self.brake_steer_thresh else 0.0
            actions[i, 0] = steer
            actions[i, 1] = gas
            actions[i, 2] = brake

        if self.action_noise > 0:
            noise = self._rng.normal(
                0.0, self.action_noise, size=actions.shape
            ).astype(np.float32)
            actions = actions + noise

        actions[:, 0] = np.clip(actions[:, 0], -1.0, 1.0)
        actions[:, 1:] = np.clip(actions[:, 1:], 0.0, 1.0)

        if self.discrete:
            return self._continuous_to_discrete(actions)
        return actions

    @staticmethod
    def _steer_from_pixels(frame: np.ndarray) -> float:
        """Estimate lateral road offset from a 96x96 RGB frame.

        Returns a value in roughly ``[-1, 1]``. Negative = road is to the
        left, positive = road is to the right.
        """
        h, w = frame.shape[:2]
        # ROI: a horizontal strip slightly ahead of the car (which sits near
        # row ~3/4 of the frame).
        top = h // 4
        bottom = (3 * h) // 4
        left = w // 4
        right = (3 * w) // 4
        roi = frame[top:bottom, left:right].astype(np.int32)
        # Road pixels are the darkest in the frame — a luma threshold works.
        luma = 0.299 * roi[..., 0] + 0.587 * roi[..., 1] + 0.114 * roi[..., 2]
        mask = luma < 120  # heuristic threshold for the gray road
        if not mask.any():
            return 0.0
        cols = np.arange(roi.shape[1])
        centroid_col = (cols[None, :] * mask).sum() / mask.sum()
        center = (roi.shape[1] - 1) / 2.0
        offset = (centroid_col - center) / center  # ~[-1, 1]
        return float(np.clip(offset * 2.0, -1.0, 1.0))

    @staticmethod
    def _continuous_to_discrete(actions: np.ndarray) -> np.ndarray:
        """Map continuous (steer, gas, brake) → CarRacing's 5-action discrete.

        Discrete encoding (CarRacing source):
            0=noop, 1=left, 2=right, 3=gas, 4=brake.
        """
        out = np.zeros(actions.shape[0], dtype=np.int64)
        for i, (steer, gas, brake) in enumerate(actions):
            if brake > 0.5:
                out[i] = 4
            elif steer < -0.3:
                out[i] = 1
            elif steer > 0.3:
                out[i] = 2
            elif gas > 0.1:
                out[i] = 3
            else:
                out[i] = 0
        return out


class HeuristicCarRacingPolicyV1(HeuristicCarRacingPolicy):
    """Improved vision-based heuristic for CarRacing dataset collection.

    Compared to :class:`HeuristicCarRacingPolicy` (v0), this version:

    - Replaces the brittle absolute ``luma < 120`` threshold with a
      *relative* road reference sampled from a small patch at the bottom
      center of the frame (where the road usually is). This adapts to the
      env's randomized ``road_color``.
    - Splits the field of view into a *near* band (steering) and a *far*
      band (lookahead for slowdown / preemptive braking).
    - Row-weights the near-band centroid so closer rows dominate steering,
      fixing the "centroid-pulled-toward-distant-curve" corner-cutting bug.
    - Throttle decays smoothly with the upcoming road offset and brakes
      preemptively when the far-band offset exceeds a threshold, instead of
      reacting only after steer is already saturated.
    - Actually uses ``steer_gain`` (it was dead code in v0).
    """

    def __init__(
        self,
        gas: float = 0.5,
        brake: float = 0.3,
        steer_gain: float = 1.5,
        lookahead_weight: float = 0.3,
        gas_falloff: float = 0.4,
        min_gas: float = 0.15,
        brake_far_thresh: float = 0.6,
        road_luma_tolerance: float = 30.0,
        action_noise: float = 0.03,
        seed: int | None = None,
    ) -> None:
        # Bypass v0 init's brake_steer_thresh assertion path; configure
        # everything ourselves.
        Policy.__init__(self)
        assert 0.0 <= gas <= 1.0
        assert 0.0 <= brake <= 1.0
        self.gas = float(gas)
        self.brake = float(brake)
        self.steer_gain = float(steer_gain)
        self.lookahead_weight = float(lookahead_weight)
        self.gas_falloff = float(gas_falloff)
        self.min_gas = float(min_gas)
        self.brake_far_thresh = float(brake_far_thresh)
        self.road_luma_tolerance = float(road_luma_tolerance)
        self.action_noise = float(action_noise)
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.discrete = False
        self.env: gym.Env | None = None
        # v0-compat attribute (so logs/repr don't break if anything peeks)
        self.brake_steer_thresh = 1.0

    def get_action(self, infos: dict) -> np.ndarray:
        pixels = infos['pixels']
        if pixels.ndim == 5:
            frames = pixels[:, -1]
        else:
            frames = pixels
        n_envs = frames.shape[0]

        actions = np.zeros((n_envs, 3), dtype=np.float32)
        for i in range(n_envs):
            steer, gas, brake = self._control_from_pixels(frames[i])
            actions[i, 0] = steer
            actions[i, 1] = gas
            actions[i, 2] = brake

        if self.action_noise > 0:
            noise = self._rng.normal(
                0.0, self.action_noise, size=actions.shape
            ).astype(np.float32)
            actions = actions + noise

        actions[:, 0] = np.clip(actions[:, 0], -1.0, 1.0)
        actions[:, 1:] = np.clip(actions[:, 1:], 0.0, 1.0)

        if self.discrete:
            return self._continuous_to_discrete(actions)
        return actions

    def _control_from_pixels(
        self, frame: np.ndarray
    ) -> tuple[float, float, float]:
        h, w = frame.shape[:2]

        # --- Reference road luma sampled from a patch just above the dashboard
        # (the strip of pixels right in front of the car). This adapts to the
        # env's randomized road color so the threshold below works regardless
        # of whether road is dark grey or near-white.
        ref_top = (3 * h) // 4 - 4  # ~row 68 at h=96
        ref_bot = (3 * h) // 4 + 4  # ~row 76
        ref_left = w // 2 - w // 12  # ~col 40
        ref_right = w // 2 + w // 12  # ~col 56
        ref = frame[ref_top:ref_bot, ref_left:ref_right].astype(np.int32)
        ref_luma = float(self._luma(ref).mean())

        # --- Near band: steering. Rows just above the car, with the bottom
        # weighted more heavily so the immediate path dominates the centroid.
        near_top = h // 2  # ~row 48
        near_bot = (3 * h) // 4  # ~row 72
        near_off = self._road_offset(
            frame,
            near_top,
            near_bot,
            w // 6,
            (5 * w) // 6,
            ref_luma,
            row_weighted=True,
        )

        # --- Far band: lookahead. Rows further up the frame; uniform centroid.
        far_top = h // 4  # ~row 24
        far_bot = h // 2  # ~row 48
        far_off = self._road_offset(
            frame,
            far_top,
            far_bot,
            w // 6,
            (5 * w) // 6,
            ref_luma,
            row_weighted=False,
        )

        steer = self.steer_gain * (near_off + self.lookahead_weight * far_off)
        steer = float(np.clip(steer, -1.0, 1.0))

        # Throttle decays as |far_off| grows; brake kicks in past threshold
        slowdown = min(1.0, abs(far_off))
        gas = max(self.min_gas, self.gas * (1.0 - self.gas_falloff * slowdown))
        brake = self.brake if abs(far_off) > self.brake_far_thresh else 0.0
        return steer, float(gas), float(brake)

    def _road_offset(
        self,
        frame: np.ndarray,
        top: int,
        bot: int,
        left: int,
        right: int,
        ref_luma: float,
        row_weighted: bool,
    ) -> float:
        roi = frame[top:bot, left:right].astype(np.int32)
        luma = self._luma(roi)
        mask = (np.abs(luma - ref_luma) < self.road_luma_tolerance).astype(
            np.float32
        )
        if mask.sum() < 4:
            return 0.0
        rh, rw = mask.shape
        if row_weighted:
            row_w = np.arange(1, rh + 1, dtype=np.float32)[:, None]
            weighted = mask * row_w
        else:
            weighted = mask
        cols = np.arange(rw, dtype=np.float32)
        centroid = (cols[None, :] * weighted).sum() / weighted.sum()
        center = (rw - 1) / 2.0
        return float(np.clip((centroid - center) / center, -1.0, 1.0))

    @staticmethod
    def _luma(rgb_int32: np.ndarray) -> np.ndarray:
        return (
            0.299 * rgb_int32[..., 0]
            + 0.587 * rgb_int32[..., 1]
            + 0.114 * rgb_int32[..., 2]
        )
