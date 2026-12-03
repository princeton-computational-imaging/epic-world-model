"""Shortest-path expert policy for ``swm/LabMaze-*``.

Computes a BFS shortest path from the current agent cell to the goal cell
(read from the env's ``proprio`` info), then emits the action sequence
(forward / turn-left / turn-right) needed to follow it. This is a discrete
analog of the visual point-maze expert: it relies on the environment
exposing the ground-truth ``(y, x, heading)`` and the wall grid through
:meth:`LabMazeEnv.grid` so it can plan in cell space.

The class implements the :class:`stable_worldmodel.policy.BasePolicy`
protocol and so can be passed straight to ``World.set_policy``.
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np

from stable_worldmodel.policy import BasePolicy


_HEADING_DY = (-1, 0, 1, 0)
_HEADING_DX = (0, 1, 0, -1)


class BFSLabMazePolicy(BasePolicy):
    """Greedy BFS-following policy for LabMazeEnv.

    Args:
        action_noise_p: With this probability the policy emits a uniformly
            random action instead of the BFS action — useful to inject
            exploration into the dataset.
        seed: Seed for the noise RNG.
    """

    def __init__(
        self,
        action_noise_p: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.action_noise_p = float(action_noise_p)
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.env: gym.Env | None = None
        self._n_actions = 5
        # caches: per-env BFS policy table, keyed by goal/grid id
        self._cache: list[dict | None] = []

    def set_env(self, env: gym.Env) -> None:
        self.env = env
        spec = getattr(env, 'spec', None)
        if spec is None:
            sub_envs = getattr(env, 'envs', None)
            assert sub_envs, 'expected vectorized env with .envs attribute'
            spec = sub_envs[0].spec
        assert spec is not None, 'env must have a spec'
        assert 'LabMaze' in spec.id, (
            f'BFSLabMazePolicy expects swm/LabMaze-*, got {spec.id}'
        )
        n_envs = getattr(env, 'num_envs', 1) or 1
        self._cache = [None for _ in range(n_envs)]

    def set_seed(self, seed: int) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def get_action(self, infos: dict) -> np.ndarray:
        proprio = infos['proprio']
        # Drop history dim (history_size > 1) — keep most recent step.
        if proprio.ndim == 3:
            proprio = proprio[:, -1]
        n_envs = proprio.shape[0]

        actions = np.zeros(n_envs, dtype=np.int64)
        sub_envs = getattr(self.env, 'envs', None)
        for i in range(n_envs):
            if self._rng.random() < self.action_noise_p:
                actions[i] = int(self._rng.integers(0, self._n_actions))
                continue

            sub_env = (
                sub_envs[i].unwrapped if sub_envs is not None else self.env
            )
            grid = sub_env.grid
            ay = int(np.floor(float(proprio[i, 0])))
            ax = int(np.floor(float(proprio[i, 1])))
            heading = int(round(float(proprio[i, 2]))) % 4
            gy = int(round(float(proprio[i, 3])))
            gx = int(round(float(proprio[i, 4])))

            cache = self._cache[i] if i < len(self._cache) else None
            if (
                cache is None
                or cache.get('goal') != (gy, gx)
                or cache.get('grid_id') != id(grid)
            ):
                cache = {
                    'goal': (gy, gx),
                    'grid_id': id(grid),
                    'parent': self._bfs(grid, gy, gx),
                }
                if i < len(self._cache):
                    self._cache[i] = cache

            actions[i] = self._action_from_bfs(
                grid, cache['parent'], ay, ax, heading
            )
        return actions

    @staticmethod
    def _bfs(grid: np.ndarray, gy: int, gx: int) -> np.ndarray:
        """Return ``parent[y, x] = neighbor_index_to_step_to`` (-1 = stop).

        Encodes the optimal cardinal step from each cell to reach (gy, gx):
        ``0=N, 1=E, 2=S, 3=W, -1=goal/blocked``.
        """
        h, w = grid.shape
        parent = np.full((h, w), -1, dtype=np.int8)
        if grid[gy, gx]:
            return parent
        # BFS from goal outward; for each neighbor we record the heading
        # that takes you back toward the goal.
        visited = np.zeros((h, w), dtype=bool)
        visited[gy, gx] = True
        q = deque([(gy, gx)])
        while q:
            cy, cx = q.popleft()
            for h_idx in range(4):
                ny = cy - _HEADING_DY[h_idx]  # neighbor on opposite side
                nx = cx - _HEADING_DX[h_idx]
                if (
                    0 <= ny < h
                    and 0 <= nx < w
                    and not visited[ny, nx]
                    and not grid[ny, nx]
                ):
                    visited[ny, nx] = True
                    # From (ny, nx), stepping with heading h_idx leads to
                    # (cy, cx) — the cell closer to the goal.
                    parent[ny, nx] = h_idx
                    q.append((ny, nx))
        return parent

    @staticmethod
    def _action_from_bfs(
        grid: np.ndarray,
        parent: np.ndarray,
        ay: int,
        ax: int,
        heading: int,
    ) -> int:
        """Map BFS direction → discrete action sequence (one step at a time).

        Action codes match :mod:`labmaze.env`::

            0: noop, 1: forward, 2: turn_left, 3: turn_right, 4: backward
        """
        if not (0 <= ay < grid.shape[0] and 0 <= ax < grid.shape[1]):
            return 0
        target_heading = int(parent[ay, ax])
        if target_heading < 0:
            return 0  # already at goal or unreachable
        delta = (target_heading - heading) % 4
        if delta == 0:
            return 1  # forward
        if delta == 1:
            return 3  # turn right
        if delta == 3:
            return 2  # turn left
        # delta == 2 -> facing backward; spin first
        return 3
