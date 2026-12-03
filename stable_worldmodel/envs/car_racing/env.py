"""Gymnasium CarRacing environment with `swm` variation_space support.

This module wraps :class:`gymnasium.envs.box2d.car_racing.CarRacing` so it can
be plugged into :class:`stable_worldmodel.World`. ``CarRacing`` is a partially
observable continuous-control task: the agent only sees a top-down patch
around the car (96x96 RGB) — neither the full track shape nor the upcoming
turns are visible — which makes it a natural POMDP benchmark for goal-
conditioned world-model planning.

The wrapper:

- Surfaces the rendered camera view as the standard gymnasium observation
  (``Box(0, 255, (96, 96, 3), uint8)``) and exposes proprioceptive state
  (position / heading / linear-angular velocity / wheel speeds) through the
  ``proprio`` info column so it can be saved to HDF5 datasets and consumed by
  ``World.evaluate_from_dataset`` (see ``set_state_from_proprio``).
- Adds a ``variation_space`` for visual / dynamics randomization (background,
  grass and road colors plus a discrete ``track_seed`` "factor" so that
  recordings with different layouts can be replayed deterministically).
- Disables the underlying ``domain_randomize`` flag from the upstream env in
  favour of explicit color overrides controlled by the variation_space — this
  keeps reset-time behaviour deterministic when the user supplies fixed
  ``variation_values`` (matching the convention used by
  ``OGBPointMazeEnv`` / ``CheetahDMControlWrapper``).

Example::

    import stable_worldmodel as swm

    world = swm.World('swm/CarRacing-v0', num_envs=4, image_shape=(96, 96))
    world.reset(seed=0, options={'variation': ['all']})

The ``goal`` info key is left empty by default — CarRacing has no scalar
"goal state". Goal-conditioned protocols typically use a future image from
the same expert trajectory (handled by ``World.evaluate_from_dataset``).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.car_racing import CarRacing

from stable_worldmodel import spaces as swm_spaces


_DEFAULT_BG_COLOR = np.array([102, 230, 102], dtype=np.float64)
_DEFAULT_GRASS_COLOR = np.array([102, 230, 122], dtype=np.float64)
_DEFAULT_ROAD_COLOR = np.array([102, 102, 102], dtype=np.float64)
# CarRacing uses uniform(0, 210) when domain_randomize=True; we widen the
# upper bound to 250 so the hard-coded init values above (which include
# the 230 grass component) sit inside the box. We *cannot* go to 255:
# CarRacing._render_road shifts each road tile color by up to ~5.1
# (`c = 0.01 * (i % 3) * 255` in `_create_track`), and pygame.gfxdraw
# rejects tile colors > 255 with `invalid color (... range [0, 255])`.

DEFAULT_VARIATIONS: tuple[str, ...] = ()
"""Variations resampled on every reset when the caller passes nothing.

Empty by default to keep recorded datasets deterministic w.r.t. seed; the
caller must opt-in via ``options={'variation': [...]}``.
"""


class CarRacingEnv(gym.Wrapper):
    """Wrapper around :class:`CarRacing` exposing a `variation_space`.

    The wrapped env keeps its native ``Box(0, 255, (96, 96, 3), uint8)``
    observation. We surface extra info keys in :meth:`reset` / :meth:`step`:

    - ``proprio``: ``(13,)`` float32 vector ``[pos_x, pos_y, hull_angle,
      lin_vel_x, lin_vel_y, ang_vel, wheel_omega_0, ..., wheel_omega_3,
      tile_visited_count, last_reward, t]``. Sufficient to call
      :meth:`set_state_from_proprio` and replay a state from a dataset for
      goal-conditioned eval.
    - ``state``: alias of ``proprio`` for compatibility with
      ``World.evaluate_from_dataset`` callables that look for ``state``.
    - ``track_id``: integer track seed that generated the current layout.
      Useful for episode bookkeeping when the variation is fixed but tracks
      still vary.

    Variation space:

    - ``visual.bg_color`` — RGB Box ``(3,)``.
    - ``visual.grass_color`` — RGB Box ``(3,)``.
    - ``visual.road_color`` — RGB Box ``(3,)``.
    - ``track.seed`` — Discrete(2**16) factor that swaps the track layout at
      reset time (overrides the env reset seed for track generation only).
    """

    metadata = {'render_modes': ['rgb_array']}

    def __init__(
        self,
        lap_complete_percent: float = 0.95,
        continuous: bool = True,
        render_mode: str = 'rgb_array',
        verbose: bool = False,
        skip_zoom_intro: bool = True,
        goal_radius: float = 5.0,
        **kwargs: Any,
    ) -> None:
        env = CarRacing(
            render_mode=render_mode,
            verbose=verbose,
            lap_complete_percent=lap_complete_percent,
            domain_randomize=False,
            continuous=continuous,
            **kwargs,
        )
        super().__init__(env)
        self.env_name = 'CarRacing'
        # Upstream CarRacing animates the camera from a very wide view to
        # the normal ZOOM*SCALE level during the first second
        # (`zoom = 0.1 * SCALE * (1 - t) + ZOOM * SCALE * min(t, 1)` in
        # `_render`). The animation makes the early frames look very
        # different from the rest of the episode and confuses world-model
        # training. When `skip_zoom_intro=True` (default), we bump
        # `self.env.unwrapped.t` past 1.0 immediately after each reset so
        # every recorded frame already sits at full zoom.
        self._skip_zoom_intro = bool(skip_zoom_intro)
        # Goal-proximity termination state (used by
        # `World.evaluate_from_dataset` callable `set_goal_from_proprio`).
        # When ``self._goal_xy`` is set, ``step()`` flags ``terminated`` as
        # soon as the car gets within ``goal_radius`` track units of the
        # stored goal xy. Cleared on every reset.
        self._goal_xy: np.ndarray | None = None
        self._goal_radius: float = float(goal_radius)

        self.variation_space = swm_spaces.Dict(
            {
                'visual': swm_spaces.Dict(
                    {
                        'bg_color': swm_spaces.Box(
                            low=0.0,
                            high=250.0,
                            shape=(3,),
                            dtype=np.float64,
                            init_value=_DEFAULT_BG_COLOR,
                        ),
                        'grass_color': swm_spaces.Box(
                            low=0.0,
                            high=250.0,
                            shape=(3,),
                            dtype=np.float64,
                            init_value=_DEFAULT_GRASS_COLOR,
                        ),
                        'road_color': swm_spaces.Box(
                            low=0.0,
                            high=250.0,
                            shape=(3,),
                            dtype=np.float64,
                            init_value=_DEFAULT_ROAD_COLOR,
                        ),
                    }
                ),
                'track': swm_spaces.Dict(
                    {
                        'seed': swm_spaces.Discrete(n=65536, init_value=0),
                    }
                ),
            },
            sampling_order=['track', 'visual'],
        )

        # Mirror the variation_space onto the unwrapped CarRacing instance so
        # `EverythingToInfoWrapper` finds it via `env.unwrapped`.
        self.env.unwrapped.variation_space = self.variation_space
        # Same trick for set_state_from_proprio:
        # `World.evaluate_from_dataset` resolves callables via
        # `getattr(env.unwrapped, name)`, which walks past gym.Wrapper to
        # the upstream CarRacing — which doesn't define this method.
        # Mirror it onto unwrapped so the eval `callables` block can call
        # it. (Same pattern as `OGBVisualLocoMazeEnv` in
        # `envs/ogbench/visual_locomaze_env.py`.)
        self.env.unwrapped.set_state_from_proprio = self.set_state_from_proprio
        self.env.unwrapped.set_goal_from_proprio = self.set_goal_from_proprio

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[Any, dict]:
        options = options or {}
        swm_spaces.reset_variation_space(
            self.variation_space,
            seed=None,
            options=options,
            default_variations=DEFAULT_VARIATIONS,
        )

        # If 'track.seed' is part of the active variation, force the env reset
        # to use that seed for track generation. Otherwise honor the seed
        # supplied by the caller.
        var_keys = options.get('variation') or ()
        track_seed_active = (
            'all' in var_keys
            or 'track' in var_keys
            or 'track.seed' in var_keys
        )
        if track_seed_active:
            track_seed = int(self.variation_space['track']['seed'].value)
        else:
            track_seed = seed

        # Strip swm-specific options before forwarding to CarRacing.
        upstream_options = {
            k: v
            for k, v in options.items()
            if k not in ('variation', 'variation_values')
        }

        # Apply visual variations BEFORE upstream reset. ``bg_color`` and
        # ``grass_color`` are read live by ``_render_road``, so timing
        # doesn't matter for those. ``road_color`` however is baked into
        # ``road_poly`` tile colors at ``_create_track`` time
        # (``t.color = self.road_color + small_delta``), so if we override
        # it after ``self.env.reset()`` the tiles get the *previous*
        # episode's color — the very first episode renders the default
        # gray, episode N renders episode N-1's value. Setting all three
        # before reset keeps recording and eval consistent.
        unwrapped = self.env.unwrapped
        unwrapped.bg_color = np.asarray(
            self.variation_space['visual']['bg_color'].value, dtype=np.float64
        )
        unwrapped.grass_color = np.asarray(
            self.variation_space['visual']['grass_color'].value,
            dtype=np.float64,
        )
        unwrapped.road_color = np.asarray(
            self.variation_space['visual']['road_color'].value,
            dtype=np.float64,
        )

        obs, info = self.env.reset(seed=track_seed, options=upstream_options)

        # Clear any goal carry-over from the previous episode so a forgotten
        # goal can't trigger spurious early termination after reset.
        self._goal_xy = None

        if self._skip_zoom_intro:
            # `t` only feeds the zoom-interpolation in `_render`; bumping
            # it past 1.0 freezes zoom at full ZOOM*SCALE without
            # affecting physics. Use a small buffer above 1 so any
            # subsequent step (which adds 1/FPS) stays clamped.
            unwrapped.t = 1.0

        # Re-render so `obs` reflects the recolored frame (and full-zoom
        # camera if `skip_zoom_intro` is set) from the very first step
        # (CarRacing.reset rendered with the previous palette).
        obs = unwrapped._render('state_pixels')

        info = dict(info)
        # Upstream CarRacing only sets `lap_finished` on the terminating
        # step. Without a default, gymnasium's SyncVectorEnv adds the key
        # to the batched info only after some env terminates, which leaves
        # buffers in `World.record_dataset` with inconsistent column
        # lengths and triggers an h5py broadcast error on write.
        info.setdefault('lap_finished', False)
        info['env_name'] = self.env_name
        self._track_id = int(track_seed) if track_seed is not None else -1
        info['track_id'] = self._track_id
        proprio = self._get_proprio()
        info['proprio'] = proprio
        info['state'] = proprio
        return obs, info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info.setdefault('lap_finished', False)
        info['env_name'] = self.env_name
        info['track_id'] = self._track_id
        proprio = self._get_proprio()
        info['proprio'] = proprio
        info['state'] = proprio
        # Goal-proximity termination for goal-conditioned eval. Native
        # CarRacing only terminates on lap completion (~95% of the track),
        # which is unreachable inside a 50-step `eval_budget`. When a goal
        # xy has been planted via `set_goal_from_proprio`, flag
        # ``terminated`` once the car gets within `_goal_radius` track
        # units of it so `World.evaluate_from_dataset` records a success.
        if self._goal_xy is not None:
            dx = float(proprio[0]) - float(self._goal_xy[0])
            dy = float(proprio[1]) - float(self._goal_xy[1])
            if (dx * dx + dy * dy) ** 0.5 <= self._goal_radius:
                terminated = True
        return obs, reward, terminated, truncated, info

    def _get_proprio(self) -> np.ndarray:
        """Pack car state into a flat float32 vector.

        Returns:
            Shape ``(13,)`` array
            ``[pos_x, pos_y, angle, lin_vx, lin_vy, ang_v, w0, w1, w2, w3,
            tile_visited_count, last_reward, t]``.
        """
        car = self.env.unwrapped.car
        if car is None:
            return np.zeros(13, dtype=np.float32)
        pos_x, pos_y = float(car.hull.position[0]), float(car.hull.position[1])
        angle = float(car.hull.angle)
        lvx, lvy = (
            float(car.hull.linearVelocity[0]),
            float(car.hull.linearVelocity[1]),
        )
        avz = float(car.hull.angularVelocity)
        wheels = [float(w.omega) for w in car.wheels]
        return np.array(
            [
                pos_x,
                pos_y,
                angle,
                lvx,
                lvy,
                avz,
                *wheels,
                float(self.env.unwrapped.tile_visited_count),
                float(self.env.unwrapped.reward),
                float(self.env.unwrapped.t),
            ],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # Helpers used by World.evaluate_from_dataset callables
    # ------------------------------------------------------------------

    def set_state_from_proprio(self, proprio: np.ndarray) -> None:
        """Restore the car body to a state captured with :meth:`_get_proprio`.

        The car is assembled from a hull body plus 4 wheel bodies linked by
        revolute joints (see :class:`gymnasium.envs.box2d.car_dynamics.Car`).
        Teleporting only the hull leaves the wheels at their original world
        position; on the next physics step Box2D resolves the joint
        constraints by yanking the hull back. We therefore relocate each
        wheel to the hull-local anchor (``WHEELPOS[i] * SIZE``) rotated into
        the new world frame, and zero its linear velocity so the joint is
        in equilibrium when the simulation resumes.

        Limitations: only the rigid-body car state is restored. The track
        layout itself is not regenerated — the caller must already have
        reset the env with the matching ``track.seed`` variation so that the
        recorded position lies on the same track.
        """
        from gymnasium.envs.box2d.car_dynamics import SIZE, WHEELPOS

        proprio = np.asarray(proprio, dtype=np.float32).reshape(-1)
        assert proprio.shape[0] >= 10, (
            f'proprio must contain at least 10 entries, got {proprio.shape[0]}'
        )
        car = self.env.unwrapped.car
        if car is None:
            return

        new_x = float(proprio[0])
        new_y = float(proprio[1])
        new_angle = float(proprio[2])
        new_lvx = float(proprio[3])
        new_lvy = float(proprio[4])
        new_avz = float(proprio[5])

        car.hull.position = (new_x, new_y)
        car.hull.angle = new_angle
        car.hull.linearVelocity = (new_lvx, new_lvy)
        car.hull.angularVelocity = new_avz

        cos_a = float(np.cos(new_angle))
        sin_a = float(np.sin(new_angle))
        for i, w in enumerate(car.wheels):
            wx, wy = WHEELPOS[i]
            offset_x = (cos_a * wx - sin_a * wy) * SIZE
            offset_y = (sin_a * wx + cos_a * wy) * SIZE
            w.position = (new_x + offset_x, new_y + offset_y)
            w.angle = new_angle
            w.linearVelocity = (new_lvx, new_lvy)
            w.angularVelocity = new_avz
            w.omega = float(proprio[6 + i])

    def set_goal_from_proprio(self, goal_proprio: np.ndarray) -> None:
        """Plant a goal xy so :meth:`step` can flag a success.

        The goal-conditioned CarRacing eval doesn't have a maze cell to
        match; native CarRacing only terminates on lap completion. We
        instead store the goal xy from the dataset and let :meth:`step`
        signal ``terminated=True`` once the car gets within
        ``self._goal_radius`` units (default 5.0). Tune via the env
        constructor's ``goal_radius`` kwarg.
        """
        goal_proprio = np.asarray(goal_proprio, dtype=np.float32).reshape(-1)
        assert goal_proprio.shape[0] >= 2, (
            f'goal_proprio must contain at least 2 entries (xy), '
            f'got {goal_proprio.shape[0]}'
        )
        self._goal_xy = np.array(
            [float(goal_proprio[0]), float(goal_proprio[1])],
            dtype=np.float64,
        )
