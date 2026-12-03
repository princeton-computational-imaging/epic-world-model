---
title: LabMaze
summary: First-person navigation in procedurally generated DeepMind-Lab style mazes
external_links:
    labmaze: https://github.com/google-deepmind/labmaze
    deepmind-lab: https://github.com/google-deepmind/lab
---

![labmaze](../assets/labmaze.gif)

*Left: agent first-person view. Right: rendered goal image (what the agent would see standing on the goal cell).*

## Description

`labmaze` is the maze-generation library used by DeepMind Lab. It produces
ASCII layouts (rooms + corridors) but ships **no Gymnasium environment**.
This wrapper plugs the layouts into a custom 2-D Wolfenstein-style
raycaster so the agent only sees a first-person RGB view. The world state
(`proprio`, `goal_proprio`) is still surfaced via the info dict so
goal-conditioned trainers and evaluators can replay arbitrary states.

```python
import stable_worldmodel as swm

# 11x11 cell maze, 96x96 first-person camera, single wall color
world = swm.World('swm/LabMaze-v0', num_envs=4, image_shape=(96, 96))

# 17x17 cell maze (longer-horizon variant)
world = swm.World('swm/LabMaze-Large-v0', num_envs=4, image_shape=(96, 96))

# Per-wall coloring: every wall cell gets a unique color so the agent
# can read its position from the visible wall colors. Useful as a rich,
# fully-observed visual cue for POMDP world-model research.
world = swm.World('swm/LabMaze-Colored-v0', num_envs=4, image_shape=(96, 96))
world = swm.World('swm/LabMaze-Large-Colored-v0', num_envs=4, image_shape=(96, 96))

# Spawn / goal placed at the BFS-farthest pair (instead of labmaze's
# first spawn / goal markers). Mean BFS path ≈ 25 cells instead of ≈ 6,
# giving much longer expert trajectories — useful for goal-conditioned
# world-model training.
world = swm.World('swm/LabMaze-Large-Far-v0', num_envs=4, image_shape=(96, 96))

# Same Large-Far layout, but the per-wall palette is a smooth 2D
# gradient (random direction per maze) instead of arbitrary jumps —
# encodes a global-position cue without aliasing nearby cells.
world = swm.World('swm/LabMaze-Large-Far-Gradient-v0',
                  num_envs=4, image_shape=(96, 96))
```

### `wall_coloring` modes

![labmaze_coloring](../assets/labmaze_coloring_modes.png)

*Same maze, three coloring modes (left → right): `uniform`, `per_wall`, `per_face`.*

| Mode | Description |
|---|---|
| `uniform` *(default)* | Every wall face uses the single `visual.wall_color` from the variation_space — the original behavior. |
| `per_wall` | Every wall *cell* gets a unique color (both faces share it). The agent can localize itself from the colors it sees ahead. Used by `swm/LabMaze-Colored-v0`. |
| `per_face` | Every (cell, face) pair gets a unique color, so the N/E/S/W faces of one wall block can be distinguished. Maximally informative palette — but indistinguishable from `per_wall` in first-person nav, since you almost never see two faces of the same cell at once. |
| `gradient` | Hue is a smooth function of cell position along a per-maze direction (gradient angle + phase seeded from `maze.seed`). Neighboring walls get *close* hues — encodes a global-position cue without arbitrary cell-to-cell jumps. Used by `swm/LabMaze-Large-Far-Gradient-v0`. |

Palettes are generated deterministically from the active `maze.seed`
variation. `per_wall` / `per_face` use a golden-ratio HSV trick that
maximally separates adjacent hues; `gradient` projects each wall cell
onto a random (y, x) direction and maps the projection to hue. Either
way, same seed → same palette and datasets stay reproducible. When
`wall_coloring != 'uniform'`, the `visual.wall_color` variation has no
effect.

### `spawn_goal_strategy` modes

`LabMazeEnv.__init__(spawn_goal_strategy=...)` controls which cells
labmaze's ASCII spawn/goal markers get used as the actual agent / goal
positions. Both modes are fully deterministic in `maze.seed`.

| Mode | Description |
|---|---|
| `first` *(default)* | Returns `spawn_cells[0]` and `goal_cells[0]` — labmaze's ASCII scan order. Spawn / goal often land in the same room → mean BFS path ≈ 6 cells on `Large`, mean episode ≈ 10 expert actions. |
| `farthest` | BFS from each spawn candidate; picks the (spawn, goal) pair with maximum path length. Mean BFS path ≈ 25 cells on `Large` (the maze's actual diameter), mean expert episode ≈ 40 steps. Lexicographic tiebreak. Used by `swm/LabMaze-Large-Far-v0` and `swm/LabMaze-Large-Far-Gradient-v0`. |

## Environment Specs

| Property | Value |
|----------|-------|
| Action Space | `Discrete(5)` — 0=noop, 1=forward, 2=turn_left, 3=turn_right, 4=backward |
| Observation Space | `Box(0, 255, (H, W, 3), uint8)` — first-person RGB raycast |
| Reward | +1 on goal-cell entry, 0 otherwise |
| Episode Length | 400 steps (`-v0`, `-Colored-v0`) / 600 (`-Large-v0`, `-Large-Colored-v0`, `-Large-Far-v0`, `-Large-Far-Gradient-v0`) |
| Renderer | Pure-NumPy DDA raycaster |

> **Renderer throughput** (single CPU core, no batching):
>
> | Setup | fps | ms / frame |
> |---|---:|---:|
> | 11×11 grid → 64×64 obs | ~2800 | 0.36 |
> | 11×11 grid → 96×96 obs *(default)* | ~1960 | 0.51 |
> | 11×11 grid → 128×128 obs | ~1430 | 0.70 |
> | 17×17 grid → 96×96 obs *(`-Large-v0`)* | ~1830 | 0.55 |
>
> Cost scales roughly linearly with output width (one ray per output
> column, sequential Python loop). For high-throughput dataset
> collection, batch episodes across `swm.World(num_envs=N)` rather than
> trying to vectorize a single ray pass.

## Info Dictionary

| Key | Description |
|-----|-------------|
| `proprio` | `(5,)` float32 — `[agent_y, agent_x, heading_idx, goal_y, goal_x]` |
| `state` | Alias of `proprio` |
| `goal_proprio` | `(2,)` float32 — `[goal_y, goal_x]` |
| `goal` | RGB image rendered from the goal cell (for goal-conditioned planning) |

## Variation Space

![labmaze_var](../assets/labmaze_var.png)

*Each tile shows a different `maze.seed` plus randomized wall / floor / sky / goal-beacon colors.*

| Factor | Type | Description |
|--------|------|-------------|
| `maze.seed` | `Discrete(2**16)` | Selects the maze layout |
| `visual.bg_color` | `Box(0, 255, shape=(3,))` | Sky / ceiling color |
| `visual.floor_color` | `Box(0, 255, shape=(3,))` | Floor color |
| `visual.wall_color` | `Box(0, 255, shape=(3,))` | Wall color (depth-shaded) |
| `visual.goal_color` | `Box(0, 255, shape=(3,))` | Goal beacon color |

## Evaluator-side hooks

`World.evaluate` (with a `dataset=`) can replay arbitrary trajectories via:

- `set_state_from_proprio(proprio)` — restores `(agent_y, agent_x, heading_idx)`.
- `set_goal_from_proprio(goal_proprio)` — relocates the goal cell and
  re-renders the goal image.

The maze layout is *not* rebuilt by these helpers — pass the same
`maze.seed` variation when resetting.

## Eval-time variant: `swm/LabMaze-Continuous-v0`

A paired registration wraps the discrete env with `SimplexRelaxedDiscrete`,
exposing `action_space = Box(0, 1, shape=(5,))` so the existing
continuous planners (CEM, MPPI, iCEM, GD) work without a discrete-aware
solver. The wrapper argmaxes the Box vector back to an int inside
`env.step`. Use it at planning time:

```python
import stable_worldmodel as swm

# Eval-time: continuous Box(5) action space, planner-friendly.
world = swm.World('swm/LabMaze-Continuous-v0', num_envs=4, image_shape=(96, 96))
```

Dataset collection and training stay on the bare `swm/LabMaze-v0` id
(the dataset stores discrete `int64` actions; the trainer one-hots them
in the dataloader).

## Expert Policy

BFS shortest-path policy in cell space:

```python
from stable_worldmodel.envs.labmaze import BFSLabMazePolicy

world.set_policy(BFSLabMazePolicy(action_noise_p=0.1, seed=0))
```

`action_noise_p` injects exploration noise — useful for dataset diversity.
