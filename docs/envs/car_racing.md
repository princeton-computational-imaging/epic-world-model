---
title: CarRacing
summary: Top-down racing POMDP from Gymnasium Box2D
external_links:
    docs: https://gymnasium.farama.org/environments/box2d/car_racing/
    source: https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/car_racing.py
---

![car_racing](../assets/car_racing.gif)

## Description

Wraps Gymnasium's Box2D [`CarRacing`](https://gymnasium.farama.org/environments/box2d/car_racing/).
The agent drives a 2-D car around a randomly generated closed-loop track,
with only a top-down 96×96 RGB patch around the car visible — neither the
full track shape nor the upcoming turns are observable, making it a
natural POMDP for goal-conditioned world-model planning.

```python
import stable_worldmodel as swm

# Continuous actions [steer, gas, brake] in [-1, 1] x [0, 1] x [0, 1]
world = swm.World('swm/CarRacing-v0', num_envs=4, image_shape=(96, 96))

# 5-action discrete variant: 0=noop, 1=left, 2=right, 3=gas, 4=brake
world = swm.World('swm/CarRacing-Discrete-v0', num_envs=4, image_shape=(96, 96))
```

## Environment Specs

| Property | Value |
|----------|-------|
| Action Space (continuous) | `Box(low=[-1, 0, 0], high=1, shape=(3,))` — [steer, gas, brake] |
| Action Space (discrete) | `Discrete(5)` |
| Observation Space | `Box(0, 255, (96, 96, 3), uint8)` — top-down RGB camera |
| Reward | Per-tile reward minus 0.1/step; lap completion → terminated |
| Episode Length | 1000 steps (default) |
| Physics | Box2D |

> **`skip_zoom_intro` (default `True`)**: Upstream CarRacing animates
> the camera from a very wide view to the normal `ZOOM*SCALE` level
> during the first second of every episode. Because the zoom is
> driven solely by `self.t in [0, 1]` inside `_render` (no physics
> dependence), we bump `t` past `1.0` immediately after each reset so
> every recorded frame already sits at full zoom. Pass
> `skip_zoom_intro=False` to recover the upstream behavior.

## Info Dictionary

| Key | Description |
|-----|-------------|
| `proprio` | `(13,)` float32 — `[pos_x, pos_y, hull_angle, lin_vx, lin_vy, ang_v, w0..w3, tile_visited_count, last_reward, t]` |
| `state` | Alias of `proprio` |
| `track_id` | Integer track seed for the current layout |
| `lap_finished` | Set to `True` only on terminal lap-completion step |

## Variation Space

![car_racing_var](../assets/car_racing_var.png)

*Each tile shows the same track under randomized background / grass / road colors.*

| Factor | Type | Description |
|--------|------|-------------|
| `visual.bg_color` | `Box(0, 250, shape=(3,))` | Sky / outside-track color |
| `visual.grass_color` | `Box(0, 250, shape=(3,))` | Grass field color |
| `visual.road_color` | `Box(0, 250, shape=(3,))` | Road tile color |
| `track.seed` | `Discrete(2**16)` | When active, determines the track layout deterministically |

> **Note**: the upper bound is 250 rather than 255 because CarRacing
> shifts each road tile color by up to ~5 in `_render_road`; a road color
> exactly at 255 would overflow and `pygame.gfxdraw` would reject the
> tile.

## Expert Policies

Two vision-based heuristics live in
`stable_worldmodel/envs/car_racing/expert_policy.py`. Both compute a
road centroid in a region ahead of the car and steer toward it; they
differ in how robust the road detector is and how aggressively the
throttle / brake adapts to upcoming curvature.

### `HeuristicCarRacingPolicy` (v0)

Single-band road detection with a fixed luma threshold (`luma < 120`).
Brakes only when the (pre-steer-gain) lateral offset is larger than
`brake_steer_thresh`. The `steer_gain` kwarg is currently dead code in
this variant — the centroid offset is fed straight to the steering
output. Cheap and fast, but the absolute luma threshold is brittle
under randomized `visual.road_color` (datasets in this repo *do* sample
that variation): when the road is rendered bright the threshold rejects
all road pixels and the car steers into grass on the first turn.

```python
from stable_worldmodel.envs.car_racing import HeuristicCarRacingPolicy

world.set_policy(HeuristicCarRacingPolicy(gas=0.3, action_noise=0.05))
```

### `HeuristicCarRacingPolicyV1` (v1)

Improvements over v0:

- **Adaptive road reference**: samples a small patch right above the
  dashboard to read the current road luma at runtime, then accepts
  pixels within `road_luma_tolerance` of it. Stops crashing when the
  env randomizes road color brighter than 120.
- **Near + far bands**: separate centroids for steering (lower band,
  row-weighted so closer rows dominate) and lookahead (upper band,
  uniform). The row weighting fixes a v0 corner-cutting bug where the
  centroid was pulled toward the distant curve.
- **Smooth throttle decay**: gas linearly decays toward `min_gas` with
  far-band offset (controlled by `gas_falloff`); brake fires
  preemptively past `brake_far_thresh` instead of reacting only after
  steer saturates.
- `steer_gain` is actually applied (multiplies the combined near + far
  offset).

```python
from stable_worldmodel.envs.car_racing import HeuristicCarRacingPolicyV1

world.set_policy(HeuristicCarRacingPolicyV1(
    gas=0.5, brake=0.3, steer_gain=1.5,
    lookahead_weight=0.3, gas_falloff=0.4, min_gas=0.15,
    brake_far_thresh=0.6, road_luma_tolerance=30.0,
    action_noise=0.03,
))
```

> **Note**: `terminated=True` in this env almost always means the
> upstream Box2D failsafe killed the episode after sustained off-grass
> driving — *not* lap completion. Real lap completion shows up as
> `tile_visited_count` reaching the track length (~150–300 depending on
> seed). The `lap_finished` info key flips to `True` only on the
> terminal lap-completion step, which is the cleaner signal to filter
> on.
