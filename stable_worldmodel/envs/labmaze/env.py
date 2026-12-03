"""First-person navigation in a procedurally generated LabMaze.

`labmaze <https://github.com/google-deepmind/labmaze>`_ is the maze-generation
library used by DeepMind Lab. It produces ASCII maps with rooms ('* ' wall /
free), spawn points ('P') and goal/object cells ('G'). It does **not** ship
any Gymnasium environment by itself, so this module provides one that
matches DeepMind Lab's interaction pattern:

- The agent is a point in continuous (y, x) space inside the maze with a
  discrete heading ``theta in {0, pi/2, pi, 3pi/2}`` (N / E / S / W).
- Discrete action space ``{0: noop, 1: forward, 2: turn_left, 3: turn_right,
  4: backward}`` — exactly the locomotion primitives of DM Lab's
  ``LASERTAG_*`` / ``NAV_MAZE_*`` tasks (minus laser).
- Observation: a first-person RGB camera frame rendered with a simple
  Wolfenstein-style raycaster — vertical strips are scaled by ``1 /
  perpendicular_distance`` to a wall, with a goal beacon overlaid when the
  goal cell is in the field of view. This is a true POMDP: the agent only
  sees what is in front of it.
- ``goal`` info key contains a first-person render with the agent placed
  on top of the goal cell, which is what :class:`stable_worldmodel.World`
  consumes for goal-conditioned planning.
- ``proprio`` and ``state`` info keys carry ``[agent_y, agent_x,
  heading_idx, goal_y, goal_x]`` so :meth:`set_state_from_proprio` /
  :meth:`set_goal_from_proprio` can replay arbitrary configurations from a
  recorded dataset (used by ``World.evaluate_from_dataset``).

Variation space:

- ``maze.seed`` — Discrete factor selecting the labmaze layout.
- ``visual.bg_color`` (sky / ceiling), ``visual.floor_color``,
  ``visual.wall_color``, ``visual.goal_color`` — RGB Boxes for visual
  domain randomization.

Note on partial observability: DeepMind Lab agents only see a first-person
RGB camera frame and never the full map. We preserve that property here.
The world state (``goal_proprio``, ``state``) is still exposed via the info
dict so goal-conditioned trainers and evaluators can set up the right
trajectories — the same information-flow pattern used by the
``OGBVisualPointMaze`` envs.
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np


try:
    import labmaze
except ImportError as e:
    raise ImportError(
        'LabMazeEnv requires the `labmaze` package. '
        'Install it with `pip install labmaze`.'
    ) from e

from stable_worldmodel import spaces as swm_spaces


_DEFAULT_BG_COLOR = np.array([60, 90, 140], dtype=np.uint8)  # sky/ceiling
_DEFAULT_FLOOR_COLOR = np.array([55, 55, 55], dtype=np.uint8)  # dark grey
_DEFAULT_WALL_COLOR = np.array([200, 200, 200], dtype=np.uint8)  # light grey
_DEFAULT_GOAL_COLOR = np.array([80, 220, 80], dtype=np.uint8)  # bright green

# Action index → (forward_step, sideways_step, turn_index_delta)
# heading is discrete: 0=N (-y), 1=E (+x), 2=S (+y), 3=W (-x)
_ACTIONS: dict[int, str] = {
    0: 'noop',
    1: 'forward',
    2: 'turn_left',
    3: 'turn_right',
    4: 'backward',
}

# Cardinal direction unit vectors keyed by heading index.
_HEADING_DY = (-1, 0, 1, 0)
_HEADING_DX = (0, 1, 0, -1)
_HEADING_ANGLE = (-np.pi / 2, 0.0, np.pi / 2, np.pi)

DEFAULT_VARIATIONS: tuple[str, ...] = ('maze.seed',)
"""Resampling the maze layout on every reset is the natural default."""


class LabMazeEnv(gym.Env):
    """First-person discrete-action LabMaze navigation environment.

    Args:
        height: Maze height in cells. Must be odd and >= 5.
        width: Maze width in cells. Must be odd and >= 5.
        max_rooms: Upper bound on the number of rooms generated.
        room_min_size: Minimum room edge length (cells).
        room_max_size: Maximum room edge length (cells).
        render_size: Final ``(H, W)`` size of the returned RGB observation.
        fov_deg: Horizontal field-of-view of the egocentric camera, in
            degrees.
        max_depth: Maximum raycast distance (in cells). Walls beyond this
            are clipped to the background color.
        max_variations: Forwarded to :class:`labmaze.RandomMaze`.
        spawns_per_room: Forwarded to :class:`labmaze.RandomMaze`. Must be
            ``>= 1`` so a spawn cell is always available.
        objects_per_room: Forwarded to :class:`labmaze.RandomMaze`. Must be
            ``>= 1`` so a goal cell is always available.
        wall_coloring: How wall faces are colored.

            - ``'uniform'`` (default): every wall face uses the single
              ``visual.wall_color`` from the variation_space — the
              original behavior.
            - ``'per_wall'``: every wall *cell* gets a unique color
              (both faces of a given cell share it). Useful as a
              localization cue for POMDP world-model research — the
              agent can read its global position from the wall colors
              it sees ahead.
            - ``'per_face'``: every (cell, face) pair gets a unique
              color (so the N/E/S/W faces of one wall block can be
              distinguished). Maximally informative palette.

            Palettes are generated deterministically from the active
            ``maze.seed`` variation, so the same seed always produces
            the same wall colors — datasets stay reproducible.
    """

    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(
        self,
        height: int = 11,
        width: int = 11,
        max_rooms: int = 4,
        room_min_size: int = 3,
        room_max_size: int = 5,
        render_size: tuple[int, int] = (96, 96),
        fov_deg: float = 75.0,
        max_depth: float = 12.0,
        max_variations: int = 26,
        spawns_per_room: int = 1,
        objects_per_room: int = 1,
        wall_coloring: str = 'uniform',
        spawn_goal_strategy: str = 'first',
        render_mode: str = 'rgb_array',
    ) -> None:
        super().__init__()
        if height < 5 or height % 2 == 0:
            raise ValueError(
                f'height must be odd and >= 5 (labmaze constraint), got {height}'
            )
        if width < 5 or width % 2 == 0:
            raise ValueError(
                f'width must be odd and >= 5 (labmaze constraint), got {width}'
            )
        self._cfg = dict(
            height=height,
            width=width,
            max_rooms=max_rooms,
            room_min_size=room_min_size,
            room_max_size=room_max_size,
            max_variations=max_variations,
            spawns_per_room=max(int(spawns_per_room), 1),
            objects_per_room=max(int(objects_per_room), 1),
        )
        if wall_coloring not in (
            'uniform',
            'per_wall',
            'per_face',
            'gradient',
        ):
            raise ValueError(
                f"wall_coloring must be 'uniform' / 'per_wall' / 'per_face' / "
                f"'gradient', got {wall_coloring!r}"
            )
        if spawn_goal_strategy not in ('first', 'farthest'):
            raise ValueError(
                f"spawn_goal_strategy must be 'first' / 'farthest', "
                f'got {spawn_goal_strategy!r}'
            )
        self._render_size = (int(render_size[0]), int(render_size[1]))
        self._fov = float(np.deg2rad(fov_deg))
        self._max_depth = float(max_depth)
        self._wall_coloring = wall_coloring
        self._spawn_goal_strategy = spawn_goal_strategy
        self.render_mode = render_mode
        self.env_name = 'LabMaze'

        self._maze: labmaze.RandomMaze | None = None
        # Optional per-wall palette: shape (H, W, 2, 3), uint8
        # last-but-one axis is the face (0=vertical/EW, 1=horizontal/NS).
        self._wall_palette: np.ndarray | None = None
        self._grid: np.ndarray | None = None  # bool, True = wall
        self._agent_pos: np.ndarray | None = None  # (y, x) float
        self._heading_idx: int = 0  # 0=N, 1=E, 2=S, 3=W
        self._goal_pos: np.ndarray | None = None  # (y, x) int
        self._goal_image: np.ndarray | None = None
        self._steps: int = 0

        self.action_space = gym.spaces.Discrete(len(_ACTIONS))
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(self._render_size[0], self._render_size[1], 3),
            dtype=np.uint8,
        )

        self.variation_space = swm_spaces.Dict(
            {
                'maze': swm_spaces.Dict(
                    {
                        'seed': swm_spaces.Discrete(n=65536, init_value=0),
                    }
                ),
                'visual': swm_spaces.Dict(
                    {
                        'bg_color': swm_spaces.Box(
                            low=0,
                            high=255,
                            shape=(3,),
                            dtype=np.int64,
                            init_value=_DEFAULT_BG_COLOR.astype(np.int64),
                        ),
                        'floor_color': swm_spaces.Box(
                            low=0,
                            high=255,
                            shape=(3,),
                            dtype=np.int64,
                            init_value=_DEFAULT_FLOOR_COLOR.astype(np.int64),
                        ),
                        'wall_color': swm_spaces.Box(
                            low=0,
                            high=255,
                            shape=(3,),
                            dtype=np.int64,
                            init_value=_DEFAULT_WALL_COLOR.astype(np.int64),
                        ),
                        'goal_color': swm_spaces.Box(
                            low=0,
                            high=255,
                            shape=(3,),
                            dtype=np.int64,
                            init_value=_DEFAULT_GOAL_COLOR.astype(np.int64),
                        ),
                    }
                ),
            },
            sampling_order=['maze', 'visual'],
        )

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        options = options or {}

        var_keys = options.get('variation') or ()
        if (
            seed is not None
            and 'maze.seed' not in var_keys
            and 'maze' not in var_keys
            and 'all' not in var_keys
        ):
            self.variation_space['maze']['seed'].set_init_value(
                int(seed) % 65536
            )

        # Only fall back to resampling ``maze.seed`` (with an unseeded
        # RNG) when the caller did not pass a seed — otherwise the
        # resample would overwrite the seed-derived init value above and
        # make ``reset(seed=N)`` nondeterministic. Explicit
        # ``options={'variation': [...]}`` requests are unaffected: they
        # bypass ``default_variations`` entirely.
        swm_spaces.reset_variation_space(
            self.variation_space,
            seed=None,
            options=options,
            default_variations=DEFAULT_VARIATIONS if seed is None else (),
        )
        maze_seed = int(self.variation_space['maze']['seed'].value)

        self._maze = labmaze.RandomMaze(random_seed=maze_seed, **self._cfg)
        self._grid = self._entity_to_wall_grid(self._maze.entity_layer)
        self._wall_palette = self._build_wall_palette(maze_seed)
        spawn_cells, goal_cells = self._extract_marks(self._maze.entity_layer)
        if not spawn_cells:
            spawn_cells = self._fallback_free_cells()
        if not goal_cells:
            goal_cells = self._fallback_free_cells(exclude=spawn_cells)
        # Pick (spawn, goal) per ``spawn_goal_strategy``. Both choices
        # are deterministic in ``maze.seed``: ``'first'`` mirrors
        # labmaze's ASCII scan order; ``'farthest'`` maximizes the BFS
        # path length (with lexicographic tiebreaking).
        spawn, goal = self._select_spawn_goal(spawn_cells, goal_cells)
        self._agent_pos = np.array(
            [spawn[0] + 0.5, spawn[1] + 0.5],
            dtype=np.float64,
        )
        self._heading_idx = self._facing_open_dir(self._agent_pos)
        self._goal_pos = np.array(goal, dtype=np.int32)
        self._steps = 0

        # Pre-render the goal image (agent placed on the goal cell, looking
        # toward the first open neighbor).
        original_pos = self._agent_pos.copy()
        original_heading = self._heading_idx
        self._agent_pos = np.array(
            [self._goal_pos[0] + 0.5, self._goal_pos[1] + 0.5],
            dtype=np.float64,
        )
        self._heading_idx = self._facing_open_dir(self._agent_pos)
        self._goal_image = self._render_obs()
        self._agent_pos = original_pos
        self._heading_idx = original_heading

        obs = self._render_obs()
        info = self._build_info()
        return obs, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = int(action)
        if action not in _ACTIONS:
            raise gym.error.InvalidAction(
                f'action {action} not in {sorted(_ACTIONS)}'
            )

        if action == 1:  # forward
            self._try_translate(forward=+1)
        elif action == 4:  # backward
            self._try_translate(forward=-1)
        elif action == 2:  # turn left
            self._heading_idx = (self._heading_idx - 1) % 4
        elif action == 3:  # turn right
            self._heading_idx = (self._heading_idx + 1) % 4
        # noop -> nothing

        self._steps += 1
        agent_cell = self._agent_pos.astype(np.int32)
        terminated = bool(np.array_equal(agent_cell, self._goal_pos))
        truncated = False
        reward = 1.0 if terminated else 0.0
        obs = self._render_obs()
        info = self._build_info()
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray:
        return self._render_obs()

    # ------------------------------------------------------------------
    # World.evaluate_from_dataset hooks
    # ------------------------------------------------------------------

    def set_state_from_proprio(self, proprio: np.ndarray) -> None:
        """Restore (agent_y, agent_x, heading_idx) from a dataset row.

        The maze layout is *not* regenerated — the caller is expected to
        have reset with the matching ``maze.seed`` variation first.
        """
        proprio = np.asarray(proprio).reshape(-1)
        ay = float(proprio[0])
        ax = float(proprio[1])
        hd = int(proprio[2]) % 4
        gy_int = int(np.floor(ay))
        gx_int = int(np.floor(ax))
        assert 0 <= gy_int < self._grid.shape[0]
        assert 0 <= gx_int < self._grid.shape[1]
        assert not self._grid[gy_int, gx_int], (
            'cannot place the agent inside a wall'
        )
        self._agent_pos = np.array([ay, ax], dtype=np.float64)
        self._heading_idx = hd

    def set_goal_from_proprio(self, goal_proprio: np.ndarray) -> None:
        """Set (goal_y, goal_x) from a dataset row and re-render the goal."""
        goal_proprio = np.asarray(goal_proprio).reshape(-1)
        gy = int(goal_proprio[0])
        gx = int(goal_proprio[1])
        assert 0 <= gy < self._grid.shape[0]
        assert 0 <= gx < self._grid.shape[1]
        assert not self._grid[gy, gx], 'cannot place the goal inside a wall'
        self._goal_pos = np.array([gy, gx], dtype=np.int32)
        original_pos = self._agent_pos.copy()
        original_heading = self._heading_idx
        self._agent_pos = np.array([gy + 0.5, gx + 0.5], dtype=np.float64)
        self._heading_idx = self._facing_open_dir(self._agent_pos)
        self._goal_image = self._render_obs()
        self._agent_pos = original_pos
        self._heading_idx = original_heading

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_info(self) -> dict:
        proprio = np.array(
            [
                float(self._agent_pos[0]),
                float(self._agent_pos[1]),
                float(self._heading_idx),
                float(self._goal_pos[0]),
                float(self._goal_pos[1]),
            ],
            dtype=np.float32,
        )
        goal_proprio = np.array(
            [float(self._goal_pos[0]), float(self._goal_pos[1])],
            dtype=np.float32,
        )
        return {
            'env_name': self.env_name,
            'proprio': proprio,
            'state': proprio,
            'goal_proprio': goal_proprio,
            'goal': self._goal_image.copy(),
        }

    @staticmethod
    def _grid_chars(entity_layer: labmaze.TextGrid) -> np.ndarray:
        rows = str(entity_layer).rstrip('\n').split('\n')
        return np.array([list(r) for r in rows], dtype='<U1')

    def _entity_to_wall_grid(
        self, entity_layer: labmaze.TextGrid
    ) -> np.ndarray:
        return self._grid_chars(entity_layer) == '*'

    def _extract_marks(self, entity_layer: labmaze.TextGrid):
        chars = self._grid_chars(entity_layer)
        spawn = list(map(tuple, np.argwhere(chars == 'P').tolist()))
        goal = list(map(tuple, np.argwhere(chars == 'G').tolist()))
        return spawn, goal

    def _fallback_free_cells(
        self, exclude: list[tuple[int, int]] | None = None
    ) -> list[tuple[int, int]]:
        exclude_set = set(exclude or [])
        free = np.argwhere(~self._grid)
        return [
            (int(y), int(x))
            for y, x in free
            if (int(y), int(x)) not in exclude_set
        ]

    def _select_spawn_goal(
        self,
        spawn_cells: list[tuple[int, int]],
        goal_cells: list[tuple[int, int]],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return one ``(spawn, goal)`` pair from the candidate lists."""
        if self._spawn_goal_strategy == 'first':
            return spawn_cells[0], goal_cells[0]
        # 'farthest': BFS from each spawn, pick the (spawn, goal) pair
        # with maximum reachable distance. Ties broken lexicographically.
        best_dist = -1
        best_pair: tuple[tuple[int, int], tuple[int, int]] = (
            spawn_cells[0],
            goal_cells[0],
        )
        for sy, sx in spawn_cells:
            dist = self._bfs_distances(sy, sx)
            for gy, gx in goal_cells:
                d = int(dist[gy, gx])
                if d <= 0:
                    continue
                cand = ((sy, sx), (gy, gx))
                if d > best_dist or (d == best_dist and cand < best_pair):
                    best_dist = d
                    best_pair = cand
        return best_pair

    def _bfs_distances(self, sy: int, sx: int) -> np.ndarray:
        """BFS from ``(sy, sx)``; returns ``dist[y, x]`` (-1 if unreachable)."""
        h, w = self._grid.shape
        dist = np.full((h, w), -1, dtype=np.int32)
        if self._grid[sy, sx]:
            return dist
        dist[sy, sx] = 0
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        while q:
            cy, cx = q.popleft()
            d = int(dist[cy, cx])
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if (
                    0 <= ny < h
                    and 0 <= nx < w
                    and not self._grid[ny, nx]
                    and dist[ny, nx] < 0
                ):
                    dist[ny, nx] = d + 1
                    q.append((ny, nx))
        return dist

    def _facing_open_dir(self, pos: np.ndarray) -> int:
        """Choose a heading whose forward neighbor is not a wall."""
        cy = int(np.floor(pos[0]))
        cx = int(np.floor(pos[1]))
        for h in range(4):
            ny = cy + _HEADING_DY[h]
            nx = cx + _HEADING_DX[h]
            if (
                0 <= ny < self._grid.shape[0]
                and 0 <= nx < self._grid.shape[1]
                and not self._grid[ny, nx]
            ):
                return h
        return 1  # default east

    def _try_translate(self, forward: int) -> None:
        """Move one cell along ``forward * heading``; clamp on wall hit."""
        dy = forward * _HEADING_DY[self._heading_idx]
        dx = forward * _HEADING_DX[self._heading_idx]
        cy = int(np.floor(self._agent_pos[0]))
        cx = int(np.floor(self._agent_pos[1]))
        ny = cy + dy
        nx = cx + dx
        if (
            0 <= ny < self._grid.shape[0]
            and 0 <= nx < self._grid.shape[1]
            and not self._grid[ny, nx]
        ):
            self._agent_pos = np.array([ny + 0.5, nx + 0.5], dtype=np.float64)

    # ------------------------------------------------------------------
    # Raycasting renderer
    # ------------------------------------------------------------------

    def _render_obs(self) -> np.ndarray:
        """Render a first-person view via a vertical-strip raycaster."""
        h_out, w_out = self._render_size
        bg = np.asarray(
            self.variation_space['visual']['bg_color'].value, dtype=np.uint8
        )
        floor = np.asarray(
            self.variation_space['visual']['floor_color'].value,
            dtype=np.uint8,
        )
        wall = np.asarray(
            self.variation_space['visual']['wall_color'].value, dtype=np.uint8
        )
        goal_color = np.asarray(
            self.variation_space['visual']['goal_color'].value,
            dtype=np.uint8,
        )

        img = np.empty((h_out, w_out, 3), dtype=np.uint8)
        img[: h_out // 2, :, :] = bg
        img[h_out // 2 :, :, :] = floor

        py, px = float(self._agent_pos[0]), float(self._agent_pos[1])
        heading_angle = _HEADING_ANGLE[self._heading_idx]

        # Cast one ray per output column.
        cols = np.arange(w_out)
        ray_angles = (
            heading_angle + ((cols / max(w_out - 1, 1)) - 0.5) * self._fov
        )
        ray_dx = np.cos(ray_angles)
        ray_dy = np.sin(ray_angles)
        # Use grid-friendly DDA: one ray at a time (w_out is small, ~96).
        for col in range(w_out):
            dist, hit_kind, hit_y, hit_x, hit_side = self._cast_ray(
                py, px, ray_dy[col], ray_dx[col]
            )
            if dist <= 0 or dist >= self._max_depth:
                continue
            # Correct fish-eye and project to screen-space wall height.
            corrected = dist * np.cos(ray_angles[col] - heading_angle)
            if corrected <= 1e-3:
                corrected = 1e-3
            wall_h = int(min(h_out, h_out / corrected))
            top = (h_out - wall_h) // 2
            shade = max(
                0.25, 1.0 - corrected / self._max_depth
            )  # darker with distance
            if hit_kind == 'goal':
                base = goal_color
            elif self._wall_coloring == 'uniform':
                base = wall
            else:
                # `per_wall` collapses both faces (use side=0 only);
                # `per_face` uses (cell, side).
                pal_side = hit_side if self._wall_coloring == 'per_face' else 0
                base = self._wall_palette[hit_y, hit_x, pal_side]
            color = (base.astype(np.float32) * shade).astype(np.uint8)
            img[top : top + wall_h, col] = color

        return img

    def _cast_ray(
        self,
        py: float,
        px: float,
        ray_dy: float,
        ray_dx: float,
    ) -> tuple[float, str, int, int, int]:
        """DDA raycast.

        Returns ``(perp_distance, hit_kind, hit_y, hit_x, hit_side)``
        where ``hit_kind`` is one of ``'wall'`` / ``'goal'`` and
        ``hit_side`` is 0 for a vertical (E/W) face hit, 1 for a
        horizontal (N/S) face hit.
        """
        if abs(ray_dx) < 1e-9:
            ray_dx = 1e-9 * (1 if ray_dx >= 0 else -1)
        if abs(ray_dy) < 1e-9:
            ray_dy = 1e-9 * (1 if ray_dy >= 0 else -1)

        map_y = int(np.floor(py))
        map_x = int(np.floor(px))
        delta_dist_x = abs(1.0 / ray_dx)
        delta_dist_y = abs(1.0 / ray_dy)

        if ray_dx < 0:
            step_x = -1
            side_dist_x = (px - map_x) * delta_dist_x
        else:
            step_x = 1
            side_dist_x = (map_x + 1.0 - px) * delta_dist_x

        if ray_dy < 0:
            step_y = -1
            side_dist_y = (py - map_y) * delta_dist_y
        else:
            step_y = 1
            side_dist_y = (map_y + 1.0 - py) * delta_dist_y

        max_steps = int(self._max_depth * 4)
        side = 0
        for _ in range(max_steps):
            if side_dist_x < side_dist_y:
                side_dist_x += delta_dist_x
                map_x += step_x
                side = 0
            else:
                side_dist_y += delta_dist_y
                map_y += step_y
                side = 1

            if (
                map_y < 0
                or map_y >= self._grid.shape[0]
                or map_x < 0
                or map_x >= self._grid.shape[1]
            ):
                return self._max_depth, 'wall', -1, -1, side

            if self._grid[map_y, map_x]:
                if side == 0:
                    perp = side_dist_x - delta_dist_x
                else:
                    perp = side_dist_y - delta_dist_y
                return float(perp), 'wall', map_y, map_x, side

            if map_y == int(self._goal_pos[0]) and map_x == int(
                self._goal_pos[1]
            ):
                if side == 0:
                    perp = side_dist_x - delta_dist_x
                else:
                    perp = side_dist_y - delta_dist_y
                return float(perp), 'goal', map_y, map_x, side

        return self._max_depth, 'wall', -1, -1, side

    def free_cells(self) -> list[tuple[int, int]]:
        """Return ``(y, x)`` positions of every non-wall cell.

        Useful for dataset collection scripts that want to enumerate
        possible agent / goal placements.
        """
        return self._fallback_free_cells()

    def _build_wall_palette(self, maze_seed: int) -> np.ndarray:
        """Generate a per-(cell, face) RGB palette deterministic in
        ``maze_seed``.

        Returns a ``(H, W, 2, 3) uint8`` array. For ``wall_coloring``
        ``'uniform'`` we still fill it (cheap) but the renderer ignores
        it. For ``'per_wall'`` both faces of a cell share a color; for
        ``'per_face'`` they differ.

        Color generation depends on ``wall_coloring``:

        - ``'per_wall'`` / ``'per_face'``: golden-ratio HSV trick
          ``hue_i = (offset + i * phi) mod 1`` — spreads N hues
          maximally around the wheel so adjacent cells look maximally
          different.
        - ``'gradient'``: hue is a linear function of cell position
          along a per-maze direction, so neighboring walls get *close*
          hues — useful as a smooth global-position cue. The gradient
          direction and phase are seeded from ``maze_seed`` so each
          maze has its own gradient but the within-maze palette is
          internally smooth.
        """
        h, w = self._grid.shape
        # Wall cells only need a color, but allocating the full grid
        # keeps indexing simple in the renderer.
        palette = np.zeros((h, w, 2, 3), dtype=np.uint8)
        wall_coords = np.argwhere(self._grid)
        n_walls = wall_coords.shape[0]
        if n_walls == 0:
            return palette

        rng = np.random.default_rng(int(maze_seed) & 0xFFFFFFFF)

        if self._wall_coloring == 'gradient':
            # Random gradient direction in (y, x) plane; project each
            # wall onto it and normalize so hue covers exactly one
            # rotation across the maze diagonal.
            angle = 2.0 * np.pi * float(rng.random())
            hue_offset = float(rng.random())
            cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
            ys = wall_coords[:, 0].astype(np.float64) / max(h - 1, 1)
            xs = wall_coords[:, 1].astype(np.float64) / max(w - 1, 1)
            proj = cos_a * ys + sin_a * xs
            proj_min, proj_max = float(proj.min()), float(proj.max())
            span = max(proj_max - proj_min, 1e-9)
            hues = (hue_offset + (proj - proj_min) / span) % 1.0
            sats = np.full_like(hues, 0.75)
            vals = np.full_like(hues, 0.85)
            rgb = self._hsv_to_rgb(hues, sats, vals)
            rgb_u8 = (rgb * 255.0).clip(0, 255).astype(np.uint8)
            for i, (y, x) in enumerate(wall_coords):
                palette[y, x, 0] = rgb_u8[i]
                palette[y, x, 1] = rgb_u8[i]
            return palette

        phi = 0.61803398875
        offset = float(rng.random())

        if self._wall_coloring == 'per_face':
            n_colors = 2 * n_walls
        else:
            n_colors = n_walls

        idx = np.arange(n_colors, dtype=np.float64)
        hues = (offset + idx * phi) % 1.0
        # High but slightly varied saturation/value to avoid eye fatigue.
        sats = 0.65 + 0.25 * ((idx * 0.3) % 1.0)
        vals = 0.75 + 0.20 * ((idx * 0.7) % 1.0)
        rgb = self._hsv_to_rgb(hues, sats, vals)  # (n, 3) in [0, 1]
        rgb_u8 = (rgb * 255.0).clip(0, 255).astype(np.uint8)

        if self._wall_coloring == 'per_face':
            for i, (y, x) in enumerate(wall_coords):
                palette[y, x, 0] = rgb_u8[2 * i]
                palette[y, x, 1] = rgb_u8[2 * i + 1]
        else:
            # 'uniform' or 'per_wall': both faces share the cell color.
            for i, (y, x) in enumerate(wall_coords):
                palette[y, x, 0] = rgb_u8[i]
                palette[y, x, 1] = rgb_u8[i]
        return palette

    @staticmethod
    def _hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Vectorized HSV → RGB. Inputs / output in [0, 1]."""
        i = np.floor(h * 6.0).astype(np.int64)
        f = h * 6.0 - i
        p = v * (1.0 - s)
        q = v * (1.0 - f * s)
        t = v * (1.0 - (1.0 - f) * s)
        i_mod = i % 6
        out = np.zeros((h.shape[0], 3), dtype=np.float64)
        for j, (rr, gg, bb) in enumerate(
            [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
        ):
            mask = i_mod == j
            out[mask, 0] = rr[mask]
            out[mask, 1] = gg[mask]
            out[mask, 2] = bb[mask]
        return out

    @property
    def grid(self) -> np.ndarray:
        """Boolean wall grid of the current maze (True = wall)."""
        return self._grid

    @property
    def agent_pos(self) -> np.ndarray:
        return self._agent_pos.copy()

    @property
    def heading_idx(self) -> int:
        return self._heading_idx

    @property
    def goal_pos(self) -> np.ndarray:
        return self._goal_pos.copy()
