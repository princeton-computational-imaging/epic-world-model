"""Quantitative goal-fixture occlusion metric for ``NavigateKitchen``.

The base-navigation task asks the robot to drive to a *target fixture*
(fridge / stove / sink / ...). How hard an episode is depends not only on
the start-to-goal *distance* but on how *observable* the goal fixture is
from the robot's camera at the start: a fridge in open line-of-sight is
easy, one hidden behind a kitchen island is a partial-observability
(POMDP) problem. This module makes that observability **quantitative and
per-episode**, so it can be correlated with distance and success (and,
via :func:`sample_ring_poses`, *controlled* at a fixed distance).

Two observability factors, reported separately (per the design in the
task brief):

- ``occlusion`` — of the goal-fixture points that fall inside the camera
  frustum, the fraction whose straight line-of-sight from the camera is
  blocked by some *other* (non-fixture, non-robot) geom — a wall, an
  island, a counter. Purely an occlusion-of-the-in-FOV-portion number.
- ``in_fov_frac`` — the fraction of goal-fixture sample points whose
  direction from the camera lies inside the camera frustum at all
  (out-of-frame is a *separate* observability failure from occlusion).
- ``visibility`` = ``in_fov_frac * (1 - occlusion)`` — a single
  0..1 summary: the fraction of the goal fixture that is both in-frame
  *and* unoccluded.

Primary metric: **raycasting** (:func:`compute_occlusion`). We sample
points across the fixture's per-geom bounding spheres, cast a MuJoCo ray
(:func:`mujoco.mj_ray`) from the camera toward each in-frustum point, and
classify the first hit (fixture geom = visible; robot geom = self-
occlusion, excluded; anything else = blocked). Raycasting is independent
of render resolution and robust to texture/lighting.

Optional cross-check: **segmentation** (:func:`segmentation_fixture_frac`)
renders the camera with MuJoCo per-geom segmentation and counts the
fraction of pixels belonging to the fixture — a render-based visibility
proxy used to validate the raycast metric on a handful of episodes.

The heavy ``mujoco`` import is deferred into the functions that touch the
sim so the pure-geometry helpers (and the module import) stay usable in
the repo's main environment, mirroring
``stable_worldmodel/envs/robocasa_kitchen/env.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Geom-name prefixes that mark a geom as the robot's own (arm / gripper /
# mobile base). A ray whose first hit is a robot geom is *self-occlusion*
# — excluded from the occlusion denominator (a separate factor), matching
# ``RoboCasaNavigateKitchenEnv._is_robot_geom``.
_ROBOT_GEOM_PREFIXES = ('robot0', 'gripper0', 'mobilebase0')

# Default number of fixture sample points cast per occlusion evaluation.
DEFAULT_N_POINTS = 200

# Default resolution of the segmentation cross-check render.
DEFAULT_SEG_RES = 512


# ----------------------------------------------------------------------
# Pure geometry (no sim state — unit-testable in the main env)
# ----------------------------------------------------------------------


def project_world_to_pixel(
    points: np.ndarray,
    world_to_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points to pixel ``(u, v)`` + camera-frame depth.

    ``world_to_cam`` is robosuite's 4x4 world->pixel transform
    (``camera_utils.get_camera_transform_matrix`` = ``K_exp @
    pose_inv(R)``). The homogeneous product ``[x, y, z, 1]`` has ``z`` =
    the camera-frame depth along the viewing axis; ``u = x / z`` is the
    horizontal (width) pixel and ``v = y / z`` the vertical (height)
    pixel. Points behind the camera have ``z <= 0``.

    Args:
        points: ``(N, 3)`` world-frame points.
        world_to_cam: ``(4, 4)`` world->pixel transform.

    Returns:
        ``(u, v, depth)`` each ``(N,)`` float arrays. Pixel coords are
        **not** rounded or clipped (so :func:`in_fov_mask` can test the
        raw frustum membership).
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    ones = np.ones((points.shape[0], 1), dtype=np.float64)
    homog = np.concatenate([points, ones], axis=1)  # (N, 4)
    proj = homog @ np.asarray(world_to_cam, dtype=np.float64).T  # (N, 4)
    depth = proj[:, 2]
    safe = np.where(np.abs(depth) < 1e-12, 1e-12, depth)
    u = proj[:, 0] / safe
    v = proj[:, 1] / safe
    return u, v, depth


def in_fov_mask(
    u: np.ndarray,
    v: np.ndarray,
    depth: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Boolean mask of points inside the camera frustum.

    A point is in-frustum iff it is in front of the camera
    (``depth > 0``) and projects onto the image plane
    (``0 <= u < width`` and ``0 <= v < height``).
    """
    u = np.asarray(u)
    v = np.asarray(v)
    depth = np.asarray(depth)
    return (
        (depth > 0.0)
        & (u >= 0.0)
        & (u < float(width))
        & (v >= 0.0)
        & (v < float(height))
    )


def allocate_points_per_geom(
    rbounds: np.ndarray,
    total: int,
) -> np.ndarray:
    """Split a point budget across geoms proportional to their size.

    Each fixture geom gets at least one point; the remainder is handed
    out in proportion to the geom's bounding-sphere radius (bigger geoms
    — the fridge body vs. a handle — get denser coverage). Pure integer
    arithmetic so it is unit-testable.

    Args:
        rbounds: ``(G,)`` per-geom bounding-sphere radii (>= 0).
        total: Target total number of points (>= ``G``; if smaller, each
            geom still gets one point and the total is ``G``).

    Returns:
        ``(G,)`` int array of per-geom point counts, summing to
        ``max(total, G)``.
    """
    rbounds = np.asarray(rbounds, dtype=np.float64).reshape(-1)
    g = rbounds.shape[0]
    if g == 0:
        return np.zeros(0, dtype=int)
    counts = np.ones(g, dtype=int)  # floor of one each
    extra = int(total) - g
    if extra <= 0:
        return counts
    w = np.clip(rbounds, 1e-9, None)
    w = w / w.sum()
    alloc = np.floor(w * extra).astype(int)
    counts += alloc
    # hand out any rounding remainder to the largest geoms
    remainder = extra - int(alloc.sum())
    if remainder > 0:
        order = np.argsort(-w)
        for i in range(remainder):
            counts[order[i % g]] += 1
    return counts


def sample_ring_poses(
    goal_xy,
    target_yaw: float,
    radius: float,
    n_angles: int,
    angle_offset: float = 0.0,
) -> list[tuple[float, float, float]]:
    """Candidate start poses on the radius-``d`` ring around the goal.

    Places ``n_angles`` candidates evenly around the circle of radius
    ``radius`` centred on ``goal_xy``; **every** candidate is given
    ``yaw == target_yaw`` (the fixture docking heading) regardless of its
    position on the ring.

    Why fix the yaw to the docking heading rather than face the goal
    centre? ``NavigateKitchen._check_success`` requires
    ``cos(target_yaw - base_yaw) >= 0.98`` — a *fixed fixture-relative*
    heading, not "facing the goal point". A ring pose that faced the goal
    centre would carry a heading unrelated to ``target_yaw`` and could
    never satisfy ``ori_check`` (this is exactly the teleport-start bug
    resolved for the on-ray sweep in ``env.py`` /
    ``diagnostics/TELEPORT_SUCCESS_DIAGNOSIS.md``). Fixing yaw to
    ``target_yaw`` keeps success **reachable** (the policy must translate
    laterally / reposition to the dock, but never has to re-orient), while
    letting the *angle on the ring* vary the goal fixture's occlusion —
    the whole point of a controlled-occlusion start. The angle 0 pose
    coincides with the on-ray docking start (behind the dock).

    Pure numpy — no sim — so the geometry is unit-testable.

    Args:
        goal_xy: ``(2,)`` goal base position ``(x, y)``.
        target_yaw: Fixture docking heading (radians); every candidate's yaw.
        radius: Ring radius from the goal, metres (clamped to >= 0).
        n_angles: Number of evenly spaced candidates (>= 1).
        angle_offset: Rotates the whole ring; angle 0 (default) puts the
            first candidate on the docking ray behind the dock.

    Returns:
        List of ``(x, y, yaw)`` candidate poses.
    """
    gx, gy = (
        float(v) for v in np.asarray(goal_xy, dtype=np.float64).reshape(2)
    )
    tyaw = float(target_yaw)
    radius = float(max(0.0, radius))
    n = int(max(1, n_angles))
    poses: list[tuple[float, float, float]] = []
    for k in range(n):
        # angle 0 -> behind the dock along -target_yaw (== docking ray)
        theta = tyaw + np.pi + angle_offset + 2.0 * np.pi * k / n
        x = gx + radius * np.cos(theta)
        y = gy + radius * np.sin(theta)
        poses.append((float(x), float(y), tyaw))
    return poses


# ----------------------------------------------------------------------
# Sim-touching (require a live robosuite ``sim``; import mujoco lazily)
# ----------------------------------------------------------------------


def fixture_geom_ids(sim, fixture) -> set[int]:
    """Collect the MuJoCo geom ids belonging to a robocasa fixture.

    Uses the fixture's own (already-prefixed) contact + visual geom name
    lists (``MujocoObject.contact_geoms`` / ``.visual_geoms``), the safest
    complete set, and maps each to an id via ``sim.model.geom_name2id``.
    Names that are not present in the compiled model are skipped.

    Args:
        sim: robosuite ``MjSim``.
        fixture: a robocasa ``Fixture`` (e.g. ``env.target_fixture``).

    Returns:
        Set of integer geom ids.
    """
    names = list(fixture.contact_geoms) + list(fixture.visual_geoms)
    ids: set[int] = set()
    for name in names:
        try:
            ids.add(int(sim.model.geom_name2id(name)))
        except Exception:  # noqa: BLE001, S112 — name absent from model
            continue
    return ids


def sample_fixture_points(
    sim,
    geom_ids,
    n_points: int = DEFAULT_N_POINTS,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample ~``n_points`` world points across the fixture's geoms.

    For each fixture geom we take its current world centre
    (``sim.data.geom_xpos``) and scatter points inside its bounding
    sphere (``sim.model.geom_rbound``): a uniform-in-ball cloud that
    covers the geom's spatial extent. The per-geom budget is proportional
    to the geom radius (:func:`allocate_points_per_geom`) so large parts
    (the fridge body) get denser coverage than small ones (a handle).

    Args:
        sim: robosuite ``MjSim``.
        geom_ids: iterable of fixture geom ids.
        n_points: target number of sample points.
        rng: optional numpy Generator (seeded for determinism).

    Returns:
        ``(M, 3)`` world-frame points (``M ~= n_points``).
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    ids = sorted(int(g) for g in geom_ids)
    if not ids:
        return np.zeros((0, 3), dtype=np.float64)
    centers = np.asarray(
        [sim.data.geom_xpos[g] for g in ids], dtype=np.float64
    )  # (G, 3)
    rbounds = np.asarray(
        [float(sim.model.geom_rbound[g]) for g in ids], dtype=np.float64
    )
    counts = allocate_points_per_geom(rbounds, n_points)

    pts: list[np.ndarray] = []
    for center, rb, cnt in zip(centers, rbounds, counts):
        if cnt <= 0:
            continue
        # one point exactly at the centre, the rest uniform in the ball
        pts.append(center[None, :])
        extra = int(cnt) - 1
        if extra > 0:
            dirs = rng.normal(size=(extra, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
            radii = rb * rng.random(size=(extra, 1)) ** (1.0 / 3.0)
            pts.append(center[None, :] + dirs * radii)
    return np.concatenate(pts, axis=0) if pts else np.zeros((0, 3))


def _is_robot_geom(name: str | None) -> bool:
    if not name:
        return False
    return any(prefix in name for prefix in _ROBOT_GEOM_PREFIXES)


def compute_occlusion(
    env,
    geom_ids=None,
    n_points: int = DEFAULT_N_POINTS,
    render_res: int = DEFAULT_SEG_RES,
    rng: np.random.Generator | None = None,
    camera: str | None = None,
    return_points: bool = False,
) -> dict[str, Any]:
    """Per-episode raycast occlusion / visibility of the goal fixture.

    Samples points across the goal fixture, projects them through the
    robot camera to test frustum membership, and casts a MuJoCo ray from
    the camera toward each in-frustum point. The first geom each ray hits
    classifies it:

    - hit is a **fixture** geom (or the ray reaches the point unobstructed)
      -> *visible*;
    - hit is a **robot** geom -> *self-occlusion*, excluded from the
      occlusion ratio (a separate observability factor);
    - hit is **anything else** (wall / island / counter) -> *blocked*.

    Returns (all floats unless noted):

    - ``occlusion`` = ``blocked / (visible + blocked)`` over in-FOV rays;
      ``nan`` if no fixture point is in the frustum.
    - ``in_fov_frac`` = in-frustum points / total sampled points.
    - ``visibility`` = ``in_fov_frac * (1 - occlusion)`` (0 if occlusion
      is ``nan``): fraction of the fixture both in-frame and unoccluded.
    - counts: ``n_points``, ``n_in_fov``, ``n_visible``, ``n_blocked``,
      ``n_robot`` (self-occluded, excluded), ``n_geoms``.

    The metric is render-resolution independent (rays, not pixels);
    ``render_res`` only sizes the frustum test's image plane (any value
    reproduces the same in/out-of-frame classification up to rounding).

    Args:
        env: a live ``RoboCasaNavigateKitchenEnv``.
        geom_ids: fixture geom ids; defaults to ``env.target_fixture``'s.
        n_points: fixture sample-point budget.
        render_res: image-plane size for the frustum test.
        rng: optional seeded Generator (determinism).
        camera: camera name; defaults to ``env.camera``.

    Returns:
        Metric dict as described above.
    """
    import mujoco
    from robosuite.utils import camera_utils

    sim = env.env.sim
    cam_name = camera or env.camera
    if geom_ids is None:
        geom_ids = fixture_geom_ids(sim, env.env.target_fixture)
    geom_ids = {int(g) for g in geom_ids}

    # Kinematics must be current for camera + geom world poses.
    sim.forward()

    cam_id = sim.model.camera_name2id(cam_name)
    cam_pos = np.asarray(sim.data.cam_xpos[cam_id], dtype=np.float64).reshape(
        3
    )
    world_to_cam = camera_utils.get_camera_transform_matrix(
        sim, cam_name, render_res, render_res
    )

    points = sample_fixture_points(sim, geom_ids, n_points=n_points, rng=rng)
    n_total = int(points.shape[0])
    if n_total == 0:
        return {
            'occlusion': float('nan'),
            'in_fov_frac': 0.0,
            'visibility': 0.0,
            'n_points': 0,
            'n_in_fov': 0,
            'n_visible': 0,
            'n_blocked': 0,
            'n_robot': 0,
            'n_geoms': 0,
        }

    u, v, depth = project_world_to_pixel(points, world_to_cam)
    fov = in_fov_mask(u, v, depth, render_res, render_res)
    n_in_fov = int(fov.sum())

    m = sim.model._model
    d = sim.data._data
    geomid = np.zeros(1, dtype=np.int32)

    # Per-point classification code for optional diagnostics:
    #   0 = out of FOV, 1 = visible, 2 = blocked, 3 = robot self-occlusion.
    cls = np.zeros(n_total, dtype=np.int8)

    n_visible = n_blocked = n_robot = 0
    for i in np.nonzero(fov)[0]:
        target = points[i]
        vec = target - cam_pos
        dist_to_pt = float(np.linalg.norm(vec))
        if dist_to_pt < 1e-9:
            n_visible += 1
            cls[i] = 1
            continue
        vec = (vec / dist_to_pt).astype(np.float64)
        pnt = cam_pos.astype(np.float64)
        geomid[0] = -1
        hit_dist = mujoco.mj_ray(m, d, pnt, vec, None, 1, -1, geomid)
        hid = int(geomid[0])
        if hit_dist < 0.0 or hid < 0:
            # nothing blocked the ray before the fixture point
            n_visible += 1
            cls[i] = 1
            continue
        if hid in geom_ids:
            n_visible += 1
            cls[i] = 1
            continue
        # a hit that is *past* the sampled point (numerical) also means the
        # fixture surface was reached first -> visible.
        if hit_dist >= dist_to_pt - 1e-3:
            n_visible += 1
            cls[i] = 1
            continue
        name = sim.model.geom_id2name(hid)
        if _is_robot_geom(name):
            n_robot += 1  # self-occlusion — excluded from occlusion ratio
            cls[i] = 3
        else:
            n_blocked += 1
            cls[i] = 2

    denom = n_visible + n_blocked
    occlusion = float(n_blocked) / denom if denom > 0 else float('nan')
    in_fov_frac = float(n_in_fov) / float(n_total)
    visibility = (
        0.0 if not np.isfinite(occlusion) else in_fov_frac * (1.0 - occlusion)
    )
    out = {
        'occlusion': occlusion,
        'in_fov_frac': in_fov_frac,
        'visibility': float(visibility),
        'n_points': n_total,
        'n_in_fov': n_in_fov,
        'n_visible': n_visible,
        'n_blocked': n_blocked,
        'n_robot': n_robot,
        'n_geoms': len(geom_ids),
    }
    if return_points:
        out['points'] = points
        out['pixels_uv'] = np.stack([u, v], axis=1)
        out['point_class'] = cls  # 0 oof / 1 vis / 2 blocked / 3 robot
    return out


def segmentation_fixture_frac(
    env,
    geom_ids=None,
    render_res: int = DEFAULT_SEG_RES,
    camera: str | None = None,
) -> dict[str, Any]:
    """Segmentation-render cross-check of goal-fixture visibility.

    Renders the robot camera with MuJoCo per-geom (``element``-level)
    segmentation and counts the fraction of pixels whose geom id belongs
    to the goal fixture — a render-based visibility proxy used to
    validate :func:`compute_occlusion` on a few episodes. Unlike the
    raycast metric this is *not* normalised by an unoccluded reference
    (an unoccluded near fridge fills more pixels than an unoccluded far
    one), so it is used for **rank** agreement, not as an absolute
    occlusion value.

    Returns ``{'seg_fixture_frac', 'seg_fixture_pixels', 'seg_total_pixels'}``.
    """
    from robosuite.utils import camera_utils

    sim = env.env.sim
    cam_name = camera or env.camera
    if geom_ids is None:
        geom_ids = fixture_geom_ids(sim, env.env.target_fixture)
    geom_ids = np.asarray(sorted(int(g) for g in geom_ids), dtype=np.int64)

    sim.forward()
    seg = camera_utils.get_camera_segmentation(
        sim, cam_name, render_res, render_res
    )
    geom_id_channel = seg[..., 1]  # channel 1 = geom ids
    fixture_mask = np.isin(geom_id_channel, geom_ids)
    n_fix = int(fixture_mask.sum())
    n_tot = int(geom_id_channel.size)
    return {
        'seg_fixture_frac': float(n_fix) / float(n_tot),
        'seg_fixture_pixels': n_fix,
        'seg_total_pixels': n_tot,
    }
