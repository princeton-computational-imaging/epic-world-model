"""RoboCasa ``NavigateKitchen`` task wrapped for `swm`.

`RoboCasa <https://robocasa.ai/>`_ is a MuJoCo/robosuite-based simulation
framework for everyday household tasks in procedurally generated kitchens.
``NavigateKitchen`` (part of RoboCasa365) spawns a mobile-manipulator robot
(``PandaOmron``: a Panda arm on an Omron mobile base) at a random *source*
fixture in a kitchen scene and asks it to drive to a randomly chosen
*target* fixture — a pure base-navigation task with the arm held still.

This module exposes the task as a `swm`-conventional ``gym.Env``:

- ``proprio`` / ``state``: ``(16,)`` float32 ``[base_pos(3), base_quat(4),
  base_to_eef_pos(3), base_to_eef_quat(4), gripper_qpos(2)]`` — this is
  *exactly* the ``robot_states`` layout of the external NavigateKitchen
  HDF5 dataset (see ``docs/guides/robocasa.md``), so a world model trained on
  that dataset consumes matching proprio at eval time.
- ``goal``: an RGB image rendered with the robot's base teleported to
  ``env.target_pos`` / ``env.target_ori`` (current arm pose kept as-is —
  the arm does not move during navigation, so this is a faithful goal
  frame for the base-placement objective).
- ``goal_proprio``: ``(16,)`` float32, same layout as ``proprio``, with
  ``[0:7]`` set to the target base pose and ``[7:16]`` copied from the
  *current* proprio (arm/gripper suffix — the goal only constrains base
  placement).
- ``variation_space``: a single ``rng_seed`` discrete factor that seeds
  RoboCasa's own scene/fixture-sampling RNG (kitchen layout, source/target
  fixture pair, ...).

Quaternion convention: robosuite departs from MuJoCo's native scalar-first
``(w, x, y, z)`` layout and represents quaternions scalar-last, ``(x, y, z,
w)`` (this is documented robosuite behavior — see
``robosuite.utils.transform_utils``, and mirrors the manual wxyz<->xyzw
conversions already present in the legacy
``stable_worldmodel/envs/robocasa.py`` wrapper). Every quaternion produced
or consumed by this module (``proprio[3:7]``, ``goal_proprio[3:7]``, the
``_yaw_to_quat_xyzw`` / ``_quat_xyzw_to_yaw`` helpers) uses that same
scalar-last convention (live-verified against a running env — see
:func:`_yaw_to_quat_xyzw`).

Action space: ``Box(-1, 1, (12,), float32)`` in the **dataset** layout
``[eef_pos(3), eef_rot(3), gripper(1), base(3), torso(1), mode(1)]`` — the
same 12-D layout as the external NavigateKitchen HDF5 dataset's ``actions``
column, so a world model trained on that dataset can drive this env
directly without an action-space adapter. :func:`dataset_action_to_env`
remaps that layout onto robosuite's flat composite-controller action
before calling ``env.step``. With ``nav_only=True`` (the default) the arm
dims are always zeroed and ``base_mode`` is forced to navigation — this
task never needs to move the arm, and a planner should not be able to
"cheat" by flailing it. Passing ``action_dims`` (e.g. ``[7, 8, 9]`` for
base-only navigation) instead exposes a reduced ``Box(-1, 1,
(len(action_dims),), float32)`` action space: :meth:`step` scatters the
incoming reduced-width action into a zeroed 12-D dataset-layout action at
those indices (see :func:`scatter_reduced_action`) before the rest of the
pipeline (clip, ``nav_only`` sanitization, :func:`dataset_action_to_env`)
runs unchanged. The kwarg name and semantics deliberately mirror
``RoboCasaHDF5Dataset(action_dims=...)``
(``stable_worldmodel/data/formats/robocasa_hdf5.py``), so the exact same
``action_dims`` literal can be shared between the training data yaml and
this env's eval config. ``compact_base_action=True`` is shorthand for
``action_dims=[7, 8, 9]``.

System dependencies: this module imports ``robocasa`` / ``robosuite``
**lazily**, inside :func:`_import_robocasa`, called from
``RoboCasaNavigateKitchenEnv.__init__``. Both packages hard-assert exact
``mujoco==3.3.1`` / ``numpy==2.2.5`` pins at import time, which are *not*
the versions pinned in this repo's main environment — importing them
eagerly at module load time would break every other env's tests. See
``docs/guides/robocasa.md`` for the dedicated venv setup used to actually run
this env.
"""

from __future__ import annotations

import os
from typing import Any

import gymnasium as gym
import numpy as np
from loguru import logger as logging

from stable_worldmodel import spaces as swm_spaces


DEFAULT_VARIATIONS: tuple[str, ...] = ('rng_seed',)
"""Resampling RoboCasa's scene RNG seed on every reset is the natural
default (mirrors ``miniworld_rooms`` / ``labmaze``)."""

_VALID_CAMERAS = (
    'robot0_agentview_left',
    'robot0_agentview_right',
    'robot0_eye_in_hand',
)
_VALID_SPLITS = ('target', 'pretrain')

# Dataset-layout (12-D) action segments, used by both `step()` (via
# `dataset_action_to_env`) and the expert policy.
_EEF_SLICE = slice(0, 6)
_GRIPPER_IDX = 6
_BASE_SLICE = slice(7, 10)
# Dataset-layout indices of the 3-D base command [x, y, yaw]; the
# ``action_dims`` value that ``compact_base_action=True`` is shorthand for.
BASE_ACTION_DIMS = (7, 8, 9)
_TORSO_IDX = 10
_MODE_IDX = 11

# Number of MuJoCo settle steps taken after a controlled-start teleport,
# before re-reading the observation (see `RoboCasaNavigateKitchenEnv.reset`).
_SETTLE_STEPS = 5

# Geom-name substrings that mark a geom as belonging to the robot (arm,
# gripper, or mobile base). Used by the controlled-start collision check to
# classify a MuJoCo contact as robot-vs-fixture.
_ROBOT_GEOM_PREFIXES = ('robot0', 'gripper0', 'mobilebase0')

# Non-robot geoms whose contact with the robot is *not* a real collision
# (the base always rests on the floor). Matched case-insensitively as a
# substring of the geom name; unnamed geoms are also ignored (biasing the
# check toward "free" so a mis-named floor never blocks every teleport).
_COLLISION_IGNORE_SUBSTRINGS = ('floor', 'ground')

_DATASET_SEGMENTS = {
    'right': (0, 6),
    'right_gripper': (6, 7),
    'base': (7, 10),
    'torso': (10, 11),
}
"""Maps composite-controller part names -> dataset-layout (start, end).

``base_mode`` (dataset dim 11) is intentionally absent here: it does not
live in ``_action_split_indexes`` at all — robosuite's ``HybridMobileBase``
reads it from the *last* index of the flat action array, set separately
(see :func:`dataset_action_to_env`).
"""


def _import_robocasa():
    """Defer the heavy robocasa/robosuite/MuJoCo import to instantiation
    time.

    robocasa and robosuite hard-assert exact ``mujoco==3.3.1`` /
    ``numpy==2.2.5`` pins at import time (they raise as soon as the
    package is imported, not lazily) — versions that are *not* what this
    repo's main `uv` environment resolves to. Hiding the import behind a
    function lets the rest of `swm` (and every other env's tests) import
    and run cleanly on hosts that only have the main environment.

    Also sets ``MUJOCO_GL`` / ``PYOPENGL_PLATFORM`` to ``egl`` (only if
    unset) so offscreen rendering works on headless SLURM compute nodes,
    mirroring the legacy ``stable_worldmodel/envs/robocasa.py`` wrapper.
    """
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    try:
        from robocasa.utils.env_utils import create_env
    except Exception as e:  # noqa: BLE001 — also catches the version asserts
        raise RuntimeError(
            'RoboCasaNavigateKitchenEnv requires the `robocasa` and '
            '`robosuite` packages plus their pinned MuJoCo/numpy stack, '
            "which is NOT part of this repo's main environment (they "
            'hard-assert exact `mujoco==3.3.1` / `numpy==2.2.5` versions '
            'at import time). Set up the dedicated venv described in '
            '`docs/guides/robocasa.md` and run this env from there.'
        ) from e
    return create_env


def dataset_action_to_env(
    action: np.ndarray,
    split_indexes: dict[str, tuple[int, int]],
    total_dim: int,
) -> np.ndarray:
    """Remap a 12-D dataset-layout action onto robosuite's flat action.

    The NavigateKitchen HDF5 dataset (and this env's ``action_space``) use
    the fixed 12-D layout ``[eef_pos(3), eef_rot(3), gripper(1),
    base(3), torso(1), mode(1)]``. robosuite's composite controller
    (``PandaOmron``) instead expects a flat vector whose per-part slices
    are given by ``robot.composite_controller._action_split_indexes`` (an
    ordered ``{part_name: (start, end)}`` mapping) plus a trailing
    ``base_mode`` scalar that ``HybridMobileBase`` always reads from the
    *last* index of the flat action, independent of
    ``_action_split_indexes`` (this mirrors what robocasa's own gym
    wrapper does in ``robocasa/wrappers/gym_wrapper.py::step`` — it
    reassembles the flat action via ``_action_split_indexes`` and sets
    ``action[-1]`` for the mode separately).

    This function is pure numpy so it can be unit-tested without a live
    robosuite env — see ``tests/envs/test_robocasa_kitchen_env.py``.

    Verified against a live PandaOmron env (robosuite 1.5.2 / robocasa
    1.0.1): ``_action_split_indexes`` is
    ``OrderedDict([('right', (0, 6)), ('right_gripper', (6, 7)),
    ('base', (7, 10)), ('torso', (10, 11))])`` with ``action_dim == 12``
    and the mode flag on ``action[-1]`` — i.e. the identity map for the
    dataset layout; the generic remap below also covers any future
    reordering.

    Args:
        action: ``(12,)`` dataset-layout action.
        split_indexes: ``{part_name: (start, end)}`` as exposed by
            ``robot.composite_controller._action_split_indexes``. Parts
            not present in ``_DATASET_SEGMENTS`` (e.g. a second arm) are
            left untouched (zero).
        total_dim: Length of the flat robosuite action (``env.action_dim``).

    Returns:
        ``(total_dim,)`` float32 flat action ready for ``env.step``.

    Raises:
        ValueError: If a mapped segment's width does not match the width
            implied by ``split_indexes``.
    """
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    assert action.shape[0] == 12, (
        f'expected a 12-D dataset-layout action, got shape {action.shape}'
    )

    out = np.zeros(int(total_dim), dtype=np.float32)

    for part, (d_start, d_end) in _DATASET_SEGMENTS.items():
        if part not in split_indexes:
            continue
        e_start, e_end = split_indexes[part]
        seg = action[d_start:d_end]
        expected_len = int(e_end) - int(e_start)
        if seg.shape[0] != expected_len:
            raise ValueError(
                f"segment '{part}' has dataset width {seg.shape[0]} but "
                f'env split_indexes width {expected_len} '
                f'(split_indexes[{part!r}] = {split_indexes[part]!r})'
            )
        out[int(e_start) : int(e_end)] = seg

    # base_mode (dataset dim 11) always lands on the last flat index —
    # HybridMobileBase peels it off there regardless of
    # `_action_split_indexes` contents.
    out[-1] = action[_MODE_IDX]

    return out


def _validate_action_dims(action_dims: list[int]) -> None:
    """Validate a reduced-action-space ``action_dims`` index list.

    Pure python (no robocasa/numpy dependency beyond builtins) so it can
    be unit-tested without a live robocasa/MuJoCo install — see
    ``tests/envs/test_robocasa_kitchen_env.py``.

    Args:
        action_dims: Candidate list of dataset-layout (0..11) indices.

    Raises:
        ValueError: If ``action_dims`` is empty, contains an index
            outside ``range(12)``, or contains duplicates.
    """
    if len(action_dims) == 0:
        raise ValueError(
            'action_dims must be a non-empty list of indices, got []'
        )
    for i in action_dims:
        if i not in range(12):
            raise ValueError(
                f'action_dims indices must be in range(12), got '
                f'{i!r} in {action_dims!r}'
            )
    if len(set(action_dims)) != len(action_dims):
        raise ValueError(
            f'action_dims must not contain duplicates, got {action_dims!r}'
        )


def scatter_reduced_action(
    action: np.ndarray, action_dims: list[int]
) -> np.ndarray:
    """Scatter a reduced-width action into a zeroed 12-D dataset action.

    Inverse of the column-selection ``RoboCasaHDF5Dataset(action_dims=
    ...)`` performs when loading a dataset (``actions[:, action_dims]``
    in ``stable_worldmodel/data/formats/robocasa_hdf5.py``): given the
    same ``action_dims`` list, this places a reduced-width action back
    onto the full 12-D dataset layout so it can flow through the
    existing clip / ``nav_only`` / :func:`dataset_action_to_env`
    pipeline unchanged.

    Pure numpy so it can be unit-tested without a live robosuite env —
    see ``tests/envs/test_robocasa_kitchen_env.py``.

    Args:
        action: ``(len(action_dims),)`` reduced-width action.
        action_dims: Target indices (each in ``range(12)``) in the 12-D
            dataset layout, e.g. ``[7, 8, 9]`` for base-only actions.

    Returns:
        ``(12,)`` float32 dataset-layout action with ``action`` placed
        at ``action_dims`` and every other dim left at ``0.0``.

    Raises:
        ValueError: If ``action``'s width does not match
            ``len(action_dims)``.
    """
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.shape[0] != len(action_dims):
        raise ValueError(
            f'action width {action.shape[0]} does not match '
            f'len(action_dims) == {len(action_dims)} '
            f'(action_dims={action_dims!r})'
        )
    out = np.zeros(12, dtype=np.float32)
    out[list(action_dims)] = action
    return out


def compact_base_action_to_dataset(action: np.ndarray) -> np.ndarray:
    """Scatter a 3-D base command into the 12-D dataset-layout action.

    The compact action is ``[base_x, base_y, base_yaw]`` (the mobile-base
    velocity command); it lands on dataset dims ``[7, 8, 9]`` (the
    ``base`` segment, :data:`_BASE_SLICE`) of an otherwise-zero 12-D
    vector. The arm/gripper/torso dims stay zero and ``base_mode`` (dim
    11) is left at ``0.0`` here — :meth:`RoboCasaNavigateKitchenEnv.step`
    force-sets it to ``+1.0`` via the ``nav_only`` masking path that runs
    right after this scatter.

    Equivalent to ``scatter_reduced_action(action, BASE_ACTION_DIMS)``;
    ``compact_base_action=True`` on the env is shorthand for
    ``action_dims=[7, 8, 9]``.

    Pure numpy so it can be unit-tested without a live robosuite env —
    see ``tests/envs/test_robocasa_kitchen_env.py``.

    Args:
        action: ``(3,)`` compact base command ``[x, y, yaw]``.

    Returns:
        ``(12,)`` float32 dataset-layout action with dims ``[7, 8, 9]``
        populated and every other dim zero.

    Raises:
        ValueError: If ``action`` does not have exactly 3 elements.
    """
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.shape[0] != 3:
        raise ValueError(
            f'expected a 3-D compact base action [x, y, yaw], got shape '
            f'{action.shape}'
        )
    return scatter_reduced_action(action, BASE_ACTION_DIMS)


def _yaw_to_quat_xyzw(yaw: float) -> np.ndarray:
    """Pure z-axis rotation quaternion, scalar-last ``(x, y, z, w)``.

    robosuite's convention departs from MuJoCo's native scalar-first
    ``(w, x, y, z)`` quaternion layout: its observables
    (``robot0_base_quat``, ``robot0_eef_quat``, ...) and
    ``transform_utils.mat2quat`` are documented to return scalar-last
    ``(x, y, z, w)`` quaternions. We build ``goal_proprio``'s orientation
    slot in that same convention so it lines up dimension-for-dimension
    with ``proprio[3:7]`` (``robot0_base_quat``).

    Live-verified: the yaw recovered from ``robot0_base_quat`` via
    :func:`_quat_xyzw_to_yaw` matches the yaw of the
    ``mobilebase0_base`` body's rotation matrix to numerical precision
    (xyzw confirmed against a running env).

    Args:
        yaw: Rotation about +z, in radians.

    Returns:
        ``(4,)`` float32 quaternion ``[x, y, z, w]``.
    """
    half = 0.5 * float(yaw)
    return np.array([0.0, 0.0, np.sin(half), np.cos(half)], dtype=np.float32)


def _quat_xyzw_to_yaw(quat: np.ndarray) -> float:
    """Extract yaw (rotation about +z) from a scalar-last quaternion.

    See :func:`_yaw_to_quat_xyzw` for the convention note. Off-axis
    (roll/pitch) components are ignored, matching this task's planar base.
    """
    x, y, z, w = (
        float(v) for v in np.asarray(quat, dtype=np.float64).reshape(4)
    )
    return float(
        np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    )


def interpolate_start_pose(
    start_xy,
    goal_xy,
    d: float,
) -> tuple[float, float, float]:
    """Point on the segment ``[start -> goal]`` at distance ``d`` from goal.

    Returns ``(x, y, yaw)`` where ``(x, y)`` is the planar point lying on
    the straight segment from ``start_xy`` to ``goal_xy`` at Euclidean
    distance ``d`` from ``goal_xy`` (``d`` is clamped to ``[0, native]``,
    where ``native = ||start - goal||``), and ``yaw`` is the heading that
    faces the goal from that point (``atan2(goal_y - y, goal_x - x)``).

    Pure numpy — no sim state — so the geometry can be unit-tested without
    a live robosuite env (see ``tests/envs/test_robocasa_kitchen_env.py``).
    Used by :func:`solve_start_distance` and by
    ``RoboCasaNavigateKitchenEnv.reset`` to place a controlled start pose.

    Args:
        start_xy: ``(2,)`` native start base position ``(x, y)``.
        goal_xy: ``(2,)`` goal base position ``(x, y)``.
        d: Desired distance from the goal along the segment, in metres.

    Returns:
        ``(x, y, yaw)`` floats.
    """
    start = np.asarray(start_xy, dtype=np.float64).reshape(2)
    goal = np.asarray(goal_xy, dtype=np.float64).reshape(2)
    delta = start - goal
    native = float(np.linalg.norm(delta))
    if native < 1e-9:
        # start coincides with goal — degenerate; keep at goal, yaw 0.
        return float(goal[0]), float(goal[1]), 0.0
    d = float(min(max(0.0, d), native))
    unit = delta / native  # unit vector pointing from goal toward start
    point = goal + unit * d
    yaw = float(np.arctan2(goal[1] - point[1], goal[0] - point[0]))
    return float(point[0]), float(point[1]), yaw


def solve_start_distance(
    start_xy,
    goal_xy,
    requested_d: float,
    is_free,
    max_tries: int = 5,
) -> tuple[float, float, float, float, bool]:
    """Resolve a collision-free controlled start pose at distance ``d``.

    Places the base on the segment ``[start -> goal]`` at ``requested_d``
    from the goal. If that point is in collision (``is_free`` returns
    ``False``), bisects *back toward the native start* (increasing the
    distance from the goal) up to ``max_tries`` times and accepts the
    nearest collision-free point found. If the native start is already
    inside ``requested_d``, the native start is kept unchanged.

    The collision predicate ``is_free(x, y, yaw) -> bool`` is injected so
    this function stays pure w.r.t. the sim and can be unit-tested with a
    synthetic predicate (see the tests). In the live env it teleports the
    base and inspects MuJoCo contacts.

    Args:
        start_xy: ``(2,)`` native start base position ``(x, y)``.
        goal_xy: ``(2,)`` goal base position ``(x, y)``.
        requested_d: Requested start distance from the goal, in metres.
        is_free: Callable ``(x, y, yaw) -> bool``, ``True`` iff the pose is
            collision-free.
        max_tries: Maximum bisection iterations.

    Returns:
        ``(x, y, yaw, achieved_d, teleported)`` — the resolved pose, its
        achieved distance from the goal, and whether the base should be
        teleported (``False`` means keep the native start untouched).
    """
    start = np.asarray(start_xy, dtype=np.float64).reshape(2)
    goal = np.asarray(goal_xy, dtype=np.float64).reshape(2)
    native = float(np.linalg.norm(start - goal))

    # Native start already inside the requested radius — keep it as-is.
    if native <= requested_d:
        x, y, yaw = interpolate_start_pose(start, goal, native)
        return x, y, yaw, native, False

    # Candidate exactly at the requested distance from the goal.
    x, y, yaw = interpolate_start_pose(start, goal, requested_d)
    if is_free(x, y, yaw):
        return x, y, yaw, requested_d, True

    # Colliding at requested_d: bisect toward the native start (further
    # from the goal) to find the nearest collision-free point.
    lo = float(requested_d)  # colliding end (closest to goal)
    hi = native  # assumed-free end (native start)
    best: tuple[float, float, float, float, bool] | None = None
    for _ in range(int(max_tries)):
        mid = 0.5 * (lo + hi)
        x, y, yaw = interpolate_start_pose(start, goal, mid)
        if is_free(x, y, yaw):
            best = (x, y, yaw, mid, True)
            hi = mid  # push back toward the goal
        else:
            lo = mid  # still colliding — move further toward native
    if best is not None:
        return best

    # No free point found in the bracket — fall back to the native start
    # (the sim's own reset pose, assumed collision-free); do not teleport.
    x, y, yaw = interpolate_start_pose(start, goal, native)
    return x, y, yaw, native, False


def docking_ray_start_pose(
    target_xy,
    target_yaw: float,
    d: float,
) -> tuple[float, float, float]:
    """Point on the *docking ray* behind the target at distance ``d``.

    The docking ray is the half-line running out of the target (goal)
    position ``target_xy`` opposite the docking heading ``target_yaw``.
    Returns ``(x, y, yaw)`` where::

        x, y = target_xy - d * (cos(target_yaw), sin(target_yaw))
        yaw  = target_yaw

    i.e. a pose ``d`` metres *behind* the dock, already **facing along the
    docking heading** so that driving straight forward (``+body_x``, along
    ``+target_yaw``) both closes distance to ``target_xy`` *and* preserves
    the heading the success check requires (``cos(target_yaw - base_yaw)``).

    This is the placement that fixes the teleport-start 0/N bug (see
    ``diagnostics/TELEPORT_SUCCESS_DIAGNOSIS.md``): the previous
    :func:`interpolate_start_pose` placed the start on the
    ``[native_start -> goal]`` segment facing the goal *point*, a heading
    that is unrelated to the fixed fixture docking heading
    ``env.target_ori[2]`` the env's ``_check_success`` tests, so teleported
    starts failed ``ori_check`` forever.

    Pure numpy — no sim state — so the geometry is unit-testable without a
    live robosuite env (see ``tests/envs/test_robocasa_kitchen_env.py``).

    Args:
        target_xy: ``(2,)`` goal base position ``(x, y)`` (``== target_pos[:2]``).
        target_yaw: Docking heading (``env.target_ori[2]``), radians.
        d: Distance behind the dock along the ray, in metres (clamped to
            ``>= 0``).

    Returns:
        ``(x, y, yaw)`` floats.
    """
    gx, gy = (
        float(v) for v in np.asarray(target_xy, dtype=np.float64).reshape(2)
    )
    tyaw = float(target_yaw)
    d = float(max(0.0, d))
    x = gx - d * np.cos(tyaw)
    y = gy - d * np.sin(tyaw)
    return float(x), float(y), tyaw


def solve_start_distance_docking(
    target_xy,
    target_yaw: float,
    requested_d: float,
    is_free,
    max_tries: int = 5,
) -> tuple[float, float, float, float, bool]:
    """Resolve a collision-free controlled start pose on the docking ray.

    Places the base on the docking ray (:func:`docking_ray_start_pose`)
    ``requested_d`` behind the goal, facing ``target_yaw``. If that pose is
    in collision (``is_free`` returns ``False``), bisects the distance
    **toward 0 along the ray** (toward the goal) up to ``max_tries`` times
    and accepts the nearest-to-``requested_d`` collision-free point found —
    contrast :func:`solve_start_distance`, which bisected back toward the
    (now discarded) native start. If no free point is found even near the
    dock, falls back to the dock itself (``d = 0``).

    Always ``teleported=True``: unlike the old segment placement there is no
    "keep the native start" branch — the native start carries the wrong
    heading (the bug), so the controlled start is always the docking-ray
    pose.

    The collision predicate ``is_free(x, y, yaw) -> bool`` is injected so
    this function stays pure w.r.t. the sim and is unit-testable with a
    synthetic predicate (see the tests).

    Args:
        target_xy: ``(2,)`` goal base position ``(x, y)``.
        target_yaw: Docking heading (``env.target_ori[2]``), radians.
        requested_d: Requested start distance behind the dock, in metres.
        is_free: Callable ``(x, y, yaw) -> bool``, ``True`` iff collision-free.
        max_tries: Maximum bisection iterations.

    Returns:
        ``(x, y, yaw, achieved_d, teleported)`` — the resolved pose, its
        achieved distance from the goal, and ``teleported`` (always ``True``).
    """
    requested_d = float(max(0.0, requested_d))

    # Candidate exactly at the requested distance behind the dock.
    x, y, yaw = docking_ray_start_pose(target_xy, target_yaw, requested_d)
    if is_free(x, y, yaw):
        return x, y, yaw, requested_d, True

    # Colliding at requested_d: bisect the distance toward 0 (toward the
    # goal, along the ray) to find the nearest collision-free point.
    lo = 0.0  # assumed-free end (at/near the dock)
    hi = requested_d  # colliding end (requested distance)
    best: tuple[float, float, float, float, bool] | None = None
    for _ in range(int(max_tries)):
        mid = 0.5 * (lo + hi)
        x, y, yaw = docking_ray_start_pose(target_xy, target_yaw, mid)
        if is_free(x, y, yaw):
            best = (x, y, yaw, mid, True)
            lo = mid  # push back out toward the requested distance
        else:
            hi = mid  # still colliding — move closer to the goal
    if best is not None:
        return best

    # Nothing free found even near the dock — place at the dock itself.
    x, y, yaw = docking_ray_start_pose(target_xy, target_yaw, 0.0)
    return x, y, yaw, 0.0, True


def wrap_to_pi(angle: float) -> float:
    """Wrap an angle (radians) into ``[-pi, pi)``.

    Pure numpy — no sim — so it is unit-testable in the main env. Used to
    normalise the composed start heading in the orientation-controlled
    (POMDP) start (:meth:`RoboCasaNavigateKitchenEnv._apply_controlled_start`).
    ``pi`` maps to ``-pi`` (the same physical heading).
    """
    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)


def compose_start_yaw(docking_yaw: float, offset_deg: float) -> float:
    """Docking heading rotated by ``offset_deg`` DEGREES, wrapped to ``[-pi, pi)``.

    The orientation-controlled POMDP start keeps the docking-ray *position*
    (``d`` behind the goal at ``start_distance``) but rotates the *heading*
    away from the docking heading by ``offset_deg`` degrees, so the goal
    fixture can start outside the camera FOV (hidden goal direction ->
    scan-then-home). Returns the composed final yaw in radians.

    ``offset_deg`` is taken in degrees (config ergonomics) and converted
    internally; the result is ``wrap_to_pi(docking_yaw + radians(offset_deg))``.
    Pure numpy — no sim — so the yaw composition + wrap is unit-testable
    without a live robosuite env (see ``tests/envs/test_robocasa_kitchen_env.py``).

    Args:
        docking_yaw: Fixture docking heading ``env.target_ori[2]`` (radians).
        offset_deg: Rotation applied to the docking heading, in degrees.

    Returns:
        Composed final yaw (radians), wrapped to ``[-pi, pi)``.
    """
    return wrap_to_pi(
        float(docking_yaw) + float(np.deg2rad(float(offset_deg)))
    )


def _qpos_index(sim, joint_name: str) -> int:
    """First qpos index of a joint, robust to the address's return type.

    robosuite's ``get_joint_qpos_addr`` returns a numpy integer for
    slide/hinge joints (``np.int32`` — NOT a python ``int``) and a
    ``(start, end)`` tuple for free/ball joints.
    """
    addr = sim.model.get_joint_qpos_addr(joint_name)
    if isinstance(addr, tuple):
        return int(addr[0])
    return int(addr)


class RoboCasaNavigateKitchenEnv(gym.Env):
    """Base-navigation task in a procedurally generated RoboCasa kitchen.

    A plain ``gym.Env`` (not a ``gym.Wrapper``): the underlying
    ``robocasa``/``robosuite`` env is not itself a Gymnasium env (its
    ``reset()`` returns an obs dict only, ``step()`` a 4-tuple), so we
    drive it directly rather than wrap it. Because ``self`` *is*
    ``self.unwrapped`` here, ``variation_space`` /
    ``set_state_from_proprio`` / ``set_goal_from_proprio`` need no
    mirroring onto an inner env (contrast with ``MiniWorldRoomEnv``,
    which wraps a real Gymnasium env and must mirror these onto
    ``self.env.unwrapped``).

    Args:
        split: ``'target'`` (10 fixed layout/style kitchen scenes) or
            ``'pretrain'`` (held-out larger scene pool).
        camera: Camera name forwarded to robosuite for both the observed
            frame (via :meth:`render`) and the goal frame. One of
            ``'robot0_agentview_left'``, ``'robot0_agentview_right'``,
            ``'robot0_eye_in_hand'``.
        obs_size: ``(H, W)`` of the rendered RGB frame.
        nav_only: If ``True`` (default), every :meth:`step` action is
            sanitized to a pure base-navigation command: the arm
            (dims 0-6) and torso (dim 10) are zeroed and ``base_mode``
            (dim 11) is forced to ``+1.0``. This task is base-navigation
            only, so a planner should never be able to move the arm.
        action_dims: Optional list of dataset-layout indices (each in
            ``range(12)``, non-empty, no duplicates) selecting a reduced
            action space, e.g. ``[7, 8, 9]`` for base-only navigation.
            When set, ``action_space`` becomes ``Box(-1, 1,
            (len(action_dims),), float32)`` and :meth:`step` scatters
            incoming reduced-width actions back onto the full 12-D
            dataset layout (see :func:`scatter_reduced_action`) before
            sanitization. Mirrors ``RoboCasaHDF5Dataset(action_dims=
            ...)`` so the training data yaml and this env's eval config
            can share the same literal. Defaults to ``None`` (full 12-D
            action space, unchanged behavior).
        compact_base_action: If ``True``, ``action_space`` becomes
            ``Box(-1, 1, (3,))`` — a compact 3-D base command
            ``[base_x, base_y, base_yaw]`` — and :meth:`step` scatters it
            into dims ``[7, 8, 9]`` of a zeros(12) dataset-layout vector
            before the usual ``nav_only`` masking (which then force-sets
            ``mode=+1``). This matches a world model trained on the
            base-only ``action_dims: [7, 8, 9]`` data config: the planner
            emits 3-D actions and the env expands them. Default ``False``
            keeps the full 12-D dataset-layout action space. Opt-in via
            env kwargs (e.g. ``gym.make(..., compact_base_action=True)``).
            Shorthand for ``action_dims=[7, 8, 9]``; combining it with a
            different ``action_dims`` raises ``ValueError``.
        start_distance: If set (metres), the base is teleported at reset to
            a controlled start pose on the **docking ray**: this distance
            *behind* ``env.target_pos`` along ``-env.target_ori[2]``, already
            **facing the docking heading** ``env.target_ori[2]`` — the same
            heading ``env._check_success`` requires. Used by the
            success-vs-start-distance sweep (native NavigateKitchen starts
            are ~3-5 m; the latent GoalMSE cost is only informative within
            ~1.5-2 m). Because the start already faces the docking heading,
            ``ori_check`` holds from step 0 and forward motion both closes
            distance to the goal and preserves the heading (fixing the
            teleport-start 0/N bug — see
            ``diagnostics/TELEPORT_SUCCESS_DIAGNOSIS.md``). After teleport
            the base is checked for fixture collisions and the distance is
            bisected toward 0 along the ray (toward the goal) if needed; the
            achieved distance is always recorded in
            ``info['start_distance_achieved']``. ``None`` (default) keeps the
            native env start. Opt-in via env kwargs (e.g.
            ``gym.make(..., start_distance=1.5)``).
        start_yaw_offset: Orientation-controlled POMDP start, in DEGREES
            (requires ``start_distance``). When set, the controlled docking-
            ray start keeps its collision-resolved *position* (``start_distance``
            behind the goal on the docking ray) but rotates the final heading
            by this many degrees off the docking heading ``env.target_ori[2]``
            (:func:`compose_start_yaw`, wrapped to ``[-pi, pi)``). At
            ``|offset| >= 90`` the goal fixture starts outside the camera FOV
            (``in_fov_frac ~ 0``), so the hidden variable is the goal
            *direction* and the required behavior is scan-then-home. The
            applied offset is logged (``[start_yaw_offset] requested=.. applied=..``)
            and stored in ``info['start_yaw_offset_applied']``; the initial
            goal-fixture visibility at the rotated start is measured
            (:func:`occlusion.compute_occlusion`) and stored in
            ``info['start_in_fov_frac']``. ``None`` (default) uses the plain
            docking heading. Ignored (warning) if ``occlusion_target`` is set.
        start_pose: Explicit start pose ``(x, y, yaw)`` in the world frame
            (metres, metres, RADIANS), e.g. a waypoint replayed from a
            scripted expert trajectory. When set it supersedes
            ``start_distance`` / ``start_yaw_offset`` / ``occlusion_target``:
            the base is teleported there after the native goal is
            computed, the goal-fixture visibility is measured, and the
            straight-line distance to the goal is stored in
            ``info['start_distance_achieved']``. No collision check is
            done; the pose is assumed free (it came from a real rollout).
        layout_seed: If set, every reset builds this kitchen (layout,
            source and target fixture) regardless of the reset ``seed``,
            so ``eval.num_eval`` episodes repeat one scene with fresh
            planner randomness. ``None`` (default) derives the layout from
            the reset seed.
        render_mode: Forwarded to ``gym.Env``; only ``'rgb_array'`` makes
            sense here (RoboCasa's own on-screen viewer is unrelated).

    Raises:
        RuntimeError: If ``robocasa`` / ``robosuite`` are not importable
            (see :func:`_import_robocasa`).
    """

    metadata = {'render_modes': ['rgb_array']}

    def __init__(
        self,
        split: str = 'target',
        camera: str = 'robot0_agentview_left',
        obs_size: tuple[int, int] = (224, 224),
        nav_only: bool = True,
        action_dims: list[int] | None = None,
        compact_base_action: bool = False,
        start_distance: float | None = None,
        start_yaw_offset: float | None = None,
        occlusion_target: float | None = None,
        occlusion_tol: float = 0.1,
        occlusion_n_candidates: int = 16,
        occlusion_n_points: int = 200,
        start_pose: tuple[float, float, float] | None = None,
        layout_seed: int | None = None,
        render_mode: str = 'rgb_array',
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if split not in _VALID_SPLITS:
            raise ValueError(
                f'split must be one of {_VALID_SPLITS}, got {split!r}'
            )
        if camera not in _VALID_CAMERAS:
            raise ValueError(
                f'camera must be one of {_VALID_CAMERAS}, got {camera!r}'
            )
        # Hydra/OmegaConf passes this in as a `ListConfig`, not a plain
        # python list — coerce to plain `int`s so downstream numpy fancy
        # indexing (`scatter_reduced_action`) and set()-based validation
        # work regardless of caller.
        action_dims = (
            None if action_dims is None else [int(i) for i in action_dims]
        )
        # `compact_base_action=True` is shorthand for the base-only
        # reduced action space `action_dims=[7, 8, 9]`; both kwargs share
        # the single `scatter_reduced_action` path in `step()`.
        if compact_base_action:
            if action_dims is None:
                action_dims = list(BASE_ACTION_DIMS)
            elif action_dims != list(BASE_ACTION_DIMS):
                raise ValueError(
                    'compact_base_action=True implies action_dims='
                    f'{list(BASE_ACTION_DIMS)}, got conflicting '
                    f'action_dims={action_dims!r}'
                )
        if action_dims is not None:
            _validate_action_dims(action_dims)

        create_env = _import_robocasa()

        self.split = split
        self.camera = camera
        self.obs_size = (int(obs_size[0]), int(obs_size[1]))
        self.nav_only = bool(nav_only)
        self.action_dims = action_dims
        self.compact_base_action = action_dims == list(BASE_ACTION_DIMS)
        self.start_distance = (
            None if start_distance is None else float(start_distance)
        )
        # Orientation-controlled POMDP start (opt-in; DEGREES). When set, the
        # controlled docking-ray start (requires `start_distance`) keeps its
        # collision-resolved POSITION but rotates the final heading by this
        # many degrees away from the docking heading, so the goal fixture can
        # start outside the camera FOV (hidden goal direction -> scan-then-
        # home). `None` (default) uses the plain docking heading. Applied in
        # `_apply_controlled_start`; ignored (with a warning) if
        # `start_distance` is None or `occlusion_target` is set (the ring path).
        self.start_yaw_offset = (
            None if start_yaw_offset is None else float(start_yaw_offset)
        )
        if self.start_yaw_offset is not None and self.start_distance is None:
            logging.warning(
                'RoboCasaNavigateKitchenEnv: start_yaw_offset set but '
                'start_distance is None; start_yaw_offset requires the '
                'controlled docking-ray start and will be ignored.'
            )
        # Controlled-occlusion start (opt-in). When `occlusion_target` is set
        # the controlled start is chosen from candidate poses on the
        # `start_distance` ring around the goal (all facing the docking
        # heading) to hit a requested goal-fixture occlusion level — see
        # `_apply_controlled_occlusion_start`. Requires `start_distance` set
        # (the ring radius). `None` (default) uses the plain docking-ray start.
        self.occlusion_target = (
            None if occlusion_target is None else float(occlusion_target)
        )
        self.occlusion_tol = float(occlusion_tol)
        self.occlusion_n_candidates = int(occlusion_n_candidates)
        self.occlusion_n_points = int(occlusion_n_points)
        # Explicit-pose start (opt-in), e.g. waypoints of a scripted expert
        # trajectory; supersedes the docking-ray / ring starts. See
        # `_apply_start_pose`.
        if start_pose is not None:
            start_pose = tuple(float(v) for v in start_pose)
            if len(start_pose) != 3:
                raise ValueError(
                    f'start_pose must be (x, y, yaw), got {start_pose!r}'
                )
            if start_distance is not None or occlusion_target is not None:
                logging.warning(
                    'RoboCasaNavigateKitchenEnv: start_pose set; ignoring '
                    'start_distance / start_yaw_offset / occlusion_target.'
                )
        self.start_pose = start_pose
        self.layout_seed = None if layout_seed is None else int(layout_seed)
        self.render_mode = render_mode
        self.env_name = f'RoboCasa-NavigateKitchen-{split}'

        # TODO(robocasa-verify): `create_env`'s exact keyword surface —
        # written from the documented API
        # (`robocasa.utils.env_utils.create_env`), not exercised against
        # a real install (robocasa is not importable in this venv).
        self.env = create_env(
            env_name='NavigateKitchen',
            split=split,
            robots='PandaOmron',
            camera_names=[camera],
            camera_widths=self.obs_size[1],
            camera_heights=self.obs_size[0],
            seed=0,
            render_onscreen=False,
            **kwargs,
        )

        action_width = (
            12 if self.action_dims is None else len(self.action_dims)
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(action_width,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Dict(
            {
                'proprio': gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32
                ),
            }
        )

        self.variation_space = swm_spaces.Dict(
            {'rng_seed': swm_spaces.Discrete(n=65536, init_value=0)},
            sampling_order=['rng_seed'],
        )

        self._split_indexes: dict[str, tuple[int, int]] | None = None
        self._total_action_dim: int | None = None
        self._goal_image: np.ndarray | None = None
        self._goal_proprio: np.ndarray | None = None
        self._start_distance_achieved: float | None = None
        self._start_yaw_offset_applied: float | None = None
        self._start_in_fov_frac: float | None = None
        self._occlusion_achieved: float | None = None
        self._target_geom_ids: set[int] | None = None

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict, dict]:
        options = options or {}
        # A pinned `layout_seed` replaces the reset seed for scene
        # construction only (repeat one kitchen across episodes).
        if self.layout_seed is not None:
            seed = self.layout_seed

        # If 'rng_seed' is part of the active variation, we use that as
        # the layout seed so scenes stay deterministic w.r.t. the
        # recorded factor (mirrors MiniWorldRoomEnv / LabMazeEnv).
        var_keys = options.get('variation') or ()
        if (
            seed is not None
            and 'rng_seed' not in var_keys
            and 'all' not in var_keys
        ):
            self.variation_space['rng_seed'].set_init_value(int(seed) % 65536)

        # Only fall back to resampling `rng_seed` (with an unseeded RNG)
        # when the caller did not pass a seed — otherwise the resample
        # would overwrite the seed-derived init value above and make
        # `reset(seed=N)` nondeterministic.
        swm_spaces.reset_variation_space(
            self.variation_space,
            seed=None,
            options=options,
            default_variations=DEFAULT_VARIATIONS if seed is None else (),
        )
        rng_seed = int(self.variation_space['rng_seed'].value)

        # No swm-specific keys (`variation`, `variation_values`) are
        # forwarded upstream: robocasa's own `env.reset()` takes no
        # `options` argument at all (see legacy `envs/robocasa.py`), so
        # there is nothing to strip here — unlike MiniWorldRoomEnv /
        # LabMazeEnv which do pass an `upstream_options` dict through.

        # Reseed the per-episode scene/fixture RNG the same way
        # robocasa's own gym wrapper does on reset
        # (`robocasa/wrappers/gym_wrapper.py::RoboCasaGymEnv.reset`):
        # NavigateKitchen samples src/target fixtures from `self.rng`.
        self.env.rng = np.random.default_rng(rng_seed)

        obs_dict = self.env.reset()

        proprio = self._extract_proprio(obs_dict)
        goal_proprio = self._compute_goal_proprio(proprio)
        goal_image = self._render_goal(goal_proprio)
        self._goal_proprio = goal_proprio
        self._goal_image = goal_image

        # Controlled-start teleport (success-vs-start-distance sweep): must
        # run AFTER the native goal was computed & rendered above, so the
        # goal is the env's own target and only the *start* pose is moved.
        # When `occlusion_target` is set, the controlled-occlusion start
        # (ring selection at the `start_distance` radius) supersedes the
        # plain docking-ray start.
        # Reset the orientation-controlled-start records; `_apply_controlled_
        # start` fills them when `start_yaw_offset` is active.
        self._start_yaw_offset_applied = None
        self._start_in_fov_frac = None
        if self.start_pose is not None:
            proprio, start_distance_achieved = self._apply_start_pose(
                goal_proprio
            )
            occlusion_achieved = None
        elif self.occlusion_target is not None:
            proprio, start_distance_achieved, occlusion_achieved = (
                self._apply_controlled_occlusion_start(proprio, goal_proprio)
            )
        else:
            proprio, start_distance_achieved = self._apply_controlled_start(
                proprio, goal_proprio
            )
            occlusion_achieved = None
        self._start_distance_achieved = start_distance_achieved
        self._occlusion_achieved = occlusion_achieved

        success = bool(self.env._check_success())
        # `proprio` is surfaced via the obs dict only —
        # `EverythingToInfoWrapper` merges obs keys into `info` and
        # asserts they don't collide with keys the env set itself.
        info = {
            'env_name': self.env_name,
            'state': proprio.copy(),
            'goal': goal_image.copy(),
            'goal_proprio': goal_proprio.copy(),
            'success': success,
            'start_distance_achieved': start_distance_achieved,
            'start_yaw_offset_applied': self._start_yaw_offset_applied,
            'start_in_fov_frac': self._start_in_fov_frac,
            'occlusion_achieved': occlusion_achieved,
        }
        obs = {'proprio': proprio}
        return obs, info

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if self.action_dims is not None:
            action = scatter_reduced_action(action, self.action_dims)
        action = np.clip(action, -1.0, 1.0)

        if self.nav_only:
            action = action.copy()
            action[_EEF_SLICE] = 0.0
            action[_GRIPPER_IDX] = 0.0
            action[_TORSO_IDX] = 0.0
            action[_MODE_IDX] = 1.0

        env_action = self._to_env_action(action)
        obs_dict, reward, done, _robosuite_info = self.env.step(env_action)

        proprio = self._extract_proprio(obs_dict)
        success = bool(self.env._check_success())

        # `proprio` via obs only — see the matching note in `reset`.
        info = {
            'env_name': self.env_name,
            'state': proprio.copy(),
            'goal': self._goal_image.copy(),
            'goal_proprio': self._goal_proprio.copy(),
            'success': success,
            'start_distance_achieved': self._start_distance_achieved,
            'start_yaw_offset_applied': self._start_yaw_offset_applied,
            'start_in_fov_frac': self._start_in_fov_frac,
            'occlusion_achieved': self._occlusion_achieved,
        }
        obs = {'proprio': proprio}
        terminated = success
        # `done` from robosuite (horizon truncation) is deliberately
        # ignored — the gymnasium `TimeLimit` wrapper (from
        # `max_episode_steps` in `register()`) owns truncation.
        truncated = False
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray:
        img = self.env.sim.render(
            camera_name=self.camera,
            height=self.obs_size[0],
            width=self.obs_size[1],
        )
        # Vertical flip: robosuite's offscreen renderer returns images
        # bottom-up (matches the legacy `envs/robocasa.py:render` and
        # OpenGL's bottom-left origin convention).
        return np.asarray(img, dtype=np.uint8)[::-1].copy()

    def close(self) -> None:
        if hasattr(self.env, 'close'):
            self.env.close()

    # ------------------------------------------------------------------
    # World.evaluate hooks
    # ------------------------------------------------------------------

    def set_state_from_proprio(self, proprio: np.ndarray) -> None:
        """Not supported: RoboCasa scenes have no recorded seed/ep_meta.

        The external NavigateKitchen HDF5 dataset carries no scene/layout
        metadata, so there is no way to reconstruct the exact kitchen a
        recorded episode ran in — only *episodic* evaluation (env-native
        resets, success read from ``env._check_success()``) is supported.
        See ``docs/guides/robocasa.md`` for the setup.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            'RoboCasa scenes are procedurally generated; dataset state '
            'replay is not supported — use episodic evaluation.'
        )

    def set_goal_from_proprio(self, goal_proprio: np.ndarray) -> None:
        """Set the goal base pose from a ``(16,)`` vector and re-render.

        Only ``goal_proprio[0:3]`` (target base xy z) and
        ``goal_proprio[3:7]`` (target base orientation quaternion) are
        used to place the goal; the arm/gripper suffix
        (``goal_proprio[7:16]``) is stored as-is (it is informational
        only — the goal render always keeps the *current* arm pose, see
        the module docstring).
        """
        goal_proprio = np.asarray(goal_proprio, dtype=np.float32).reshape(-1)
        assert goal_proprio.shape[0] == 16, (
            f'goal_proprio must be (16,), got {goal_proprio.shape}'
        )
        self._goal_proprio = goal_proprio.copy()
        self._goal_image = self._render_goal(self._goal_proprio)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _get_split_indexes(self) -> tuple[dict[str, tuple[int, int]], int]:
        if self._split_indexes is None:
            # Live-verified (robosuite 1.5.2 PandaOmron):
            # OrderedDict([('right', (0, 6)), ('right_gripper', (6, 7)),
            # ('base', (7, 10)), ('torso', (10, 11))]), action_dim 12.
            robot = self.env.robots[0]
            self._split_indexes = dict(
                robot.composite_controller._action_split_indexes
            )
            self._total_action_dim = int(self.env.action_dim)
        return self._split_indexes, self._total_action_dim

    def _to_env_action(self, action: np.ndarray) -> np.ndarray:
        split_indexes, total_dim = self._get_split_indexes()
        return dataset_action_to_env(action, split_indexes, total_dim)

    def _extract_proprio(self, obs_dict: dict) -> np.ndarray:
        """Assemble the 16-D proprio vector from the robosuite obs dict.

        Key mapping matches robocasa's own gym wrapper
        (``PandaOmronKeyConverter.map_obs``, per the task brief) and the
        external NavigateKitchen dataset's ``robot_states`` layout.
        """
        return np.concatenate(
            [
                np.asarray(
                    obs_dict['robot0_base_pos'], dtype=np.float32
                ).reshape(3),
                np.asarray(
                    obs_dict['robot0_base_quat'], dtype=np.float32
                ).reshape(4),
                np.asarray(
                    obs_dict['robot0_base_to_eef_pos'], dtype=np.float32
                ).reshape(3),
                np.asarray(
                    obs_dict['robot0_base_to_eef_quat'], dtype=np.float32
                ).reshape(4),
                np.asarray(
                    obs_dict['robot0_gripper_qpos'], dtype=np.float32
                ).reshape(2),
            ]
        ).astype(np.float32)

    def _compute_goal_proprio(self, proprio: np.ndarray) -> np.ndarray:
        """Build ``goal_proprio`` from ``env.target_pos`` / ``target_ori``.

        ``target_ori`` is a ``(3,)`` euler angle; only the yaw (index 2)
        component matters for a planar mobile base, matching
        ``env._check_success()``'s own yaw-only orientation check (per
        the task brief).
        """
        target_pos = np.asarray(self.env.target_pos, dtype=np.float32).reshape(
            3
        )
        target_ori = np.asarray(self.env.target_ori, dtype=np.float32).reshape(
            3
        )
        target_quat = _yaw_to_quat_xyzw(float(target_ori[2]))
        # `env.target_pos[2]` is a ground-plane 0 while the observed
        # `robot0_base_pos` z sits at ~0.7 with near-zero variance in
        # the demo data — keep the *current* z so the aliased proprio
        # z-score scaler doesn't see a huge outlier on that dim.
        target_pos = target_pos.copy()
        target_pos[2] = proprio[2]
        # arm/gripper suffix stays at the current pose — the goal only
        # constrains the base placement (see module docstring).
        return np.concatenate([target_pos, target_quat, proprio[7:16]]).astype(
            np.float32
        )

    def _find_base_planar_joints(self) -> tuple[str, str, str] | None:
        """Return the (forward, side, yaw) mobile-base joint names.

        Verified against a live PandaOmron env: the Omron base exposes
        two slide joints ``mobilebase0_joint_mobile_forward`` /
        ``..._mobile_side`` and a hinge ``..._mobile_yaw`` (qpos addrs
        0/1/2); ``..._joint_torso_height`` is deliberately excluded.
        Falls back to rendering the robot at its *current* base pose
        (rather than raising) if the names are not found — a degraded
        but non-fatal goal image.
        """
        sim = self.env.sim
        names = [sim.model.joint_id2name(i) for i in range(sim.model.njnt)]

        def find(suffix: str) -> str | None:
            matches = [n for n in names if n and n.endswith(suffix)]
            return matches[0] if len(matches) == 1 else None

        fwd = find('joint_mobile_forward')
        side = find('joint_mobile_side')
        yaw = find('joint_mobile_yaw')
        if fwd and side and yaw:
            return fwd, side, yaw
        logging.warning(
            'RoboCasaNavigateKitchenEnv: could not find mobile-base '
            'planar joints by name; goal image will show the robot at '
            'its current base pose instead of the target pose.'
        )
        return None

    def _base_world_pose(self) -> tuple[float, float, float]:
        """Current world-frame ``(x, y, yaw)`` of the mobile base body."""
        sim = self.env.sim
        body_id = sim.model.body_name2id('mobilebase0_base')
        x, y = (float(v) for v in sim.data.body_xpos[body_id][:2])
        xmat = np.asarray(sim.data.body_xmat[body_id]).reshape(3, 3)
        yaw = float(np.arctan2(xmat[1, 0], xmat[0, 0]))
        return x, y, yaw

    def _teleport_base(
        self,
        joints: tuple[str, str, str],
        x: float,
        y: float,
        yaw: float,
    ) -> None:
        """Place the base body at the world-frame pose ``(x, y, yaw)``.

        The forward/side slides displace the base in the robot's
        *mount* frame (the spawn pose), the yaw hinge comes after them
        in the chain, and the ``mobilebase0_base`` body hangs off the
        hinge with a fixed offset that rotates with the yaw joint:

            world_yaw = mount_yaw + yaw_joint
            world_xy  = mount_xy + R(mount_yaw) @ [fwd, side]
                        + R(world_yaw) @ body_offset

        Rather than modelling ``body_offset`` explicitly, this writes
        the yaw hinge first, then measure-and-corrects the slides by
        rotating the observed world residual into the mount frame
        (exact after one pass; a second pass guards numerics).
        Verified live: teleporting to ``env.target_pos``/``target_ori``
        this way makes ``env._check_success()`` return True.
        """
        sim = self.env.sim
        qpos_idx = [_qpos_index(sim, name) for name in joints]

        _, _, world_yaw = self._base_world_pose()
        mount_yaw = world_yaw - float(sim.data.qpos[qpos_idx[2]])
        cos_m, sin_m = float(np.cos(mount_yaw)), float(np.sin(mount_yaw))

        sim.data.qpos[qpos_idx[2]] = yaw - mount_yaw
        sim.forward()

        for _ in range(2):
            world_x, world_y, _ = self._base_world_pose()
            dx, dy = x - world_x, y - world_y
            sim.data.qpos[qpos_idx[0]] += cos_m * dx + sin_m * dy
            sim.data.qpos[qpos_idx[1]] += -sin_m * dx + cos_m * dy
            sim.forward()

    # ------------------------------------------------------------------
    # Controlled-start teleport (success-vs-start-distance sweep)
    # ------------------------------------------------------------------

    def _apply_controlled_start(
        self,
        proprio: np.ndarray,
        goal_proprio: np.ndarray,
    ) -> tuple[np.ndarray, float | None]:
        """Optionally teleport the base to a controlled start distance.

        No-op returning ``(proprio, None)`` when ``start_distance`` is
        ``None``. Otherwise resolves a collision-free start pose on the
        **docking ray** — the requested distance *behind* the goal along
        ``-env.target_ori[2]``, already facing the docking heading
        ``env.target_ori[2]`` (:func:`docking_ray_start_pose` /
        :func:`solve_start_distance_docking`) — teleports there, settles the
        sim, and re-reads the proprio. On collision the distance is bisected
        toward 0 along the ray (toward the goal); the native start is *not*
        used for placement (it carries the wrong heading — the bug this fix
        addresses; see ``diagnostics/TELEPORT_SUCCESS_DIAGNOSIS.md``). Always
        logs and returns the achieved start-to-goal distance.

        Starting on the docking ray facing the docking heading means
        ``ori_check`` is satisfied from step 0 and pure forward motion both
        closes distance to ``target_pos`` and holds the heading, so
        ``_check_success`` can fire after ~``(d - 0.20)`` m of forward drive.
        """
        if self.start_distance is None:
            return proprio, None

        start_xy = (float(proprio[0]), float(proprio[1]))
        goal_xy = (float(goal_proprio[0]), float(goal_proprio[1]))
        native = float(
            np.hypot(start_xy[0] - goal_xy[0], start_xy[1] - goal_xy[1])
        )
        # The docking heading the success check requires: env.target_ori[2]
        # (fixture-facing yaw from compute_robot_base_placement_pose). This
        # is the SAME quantity `_compute_goal_proprio` bakes into the goal
        # quaternion, so start heading == goal heading.
        target_yaw = float(np.asarray(self.env.target_ori).reshape(3)[2])

        joints = self._find_base_planar_joints()
        if joints is None:
            logging.warning(
                'RoboCasaNavigateKitchenEnv: start_distance set but base '
                'planar joints not found; keeping native start '
                f'(distance {native:.3f} m).'
            )
            return proprio, native

        x, y, yaw, achieved, teleported = solve_start_distance_docking(
            goal_xy,
            target_yaw,
            self.start_distance,
            is_free=lambda tx, ty, tyaw: (
                not self._base_in_collision(joints, tx, ty, tyaw)
            ),
            max_tries=5,
        )

        # Orientation-controlled POMDP start: keep the collision-resolved
        # docking-ray POSITION (x, y) but rotate the final heading by
        # `start_yaw_offset` degrees off the docking heading, so the goal
        # fixture can start outside the camera FOV (hidden goal direction ->
        # scan-then-home). Position is unchanged from the ray point, so the
        # collision handling above is untouched (this is a rotation in place).
        final_yaw = yaw
        if self.start_yaw_offset is not None:
            final_yaw = compose_start_yaw(target_yaw, self.start_yaw_offset)
            applied_deg = float(np.rad2deg(wrap_to_pi(final_yaw - target_yaw)))
            self._start_yaw_offset_applied = applied_deg
            logging.info(
                f'[start_yaw_offset] requested={self.start_yaw_offset:.1f} applied={applied_deg:.1f}'
            )

        # The docking-ray placement always teleports (there is no
        # "keep native" branch); the final `_teleport_base` overwrites any
        # base motion the collision probes applied during bisection.
        self._teleport_base(joints, x, y, final_yaw)
        self._settle_sim()
        obs_dict = self.env._get_observations(force_update=True)
        proprio = self._extract_proprio(obs_dict)

        logging.info(
            f'[start_distance] requested={self.start_distance:.3f} native={native:.3f} '
            f'achieved={achieved:.3f} teleported={teleported}'
        )

        # Record the actual initial goal-fixture visibility at the (rotated)
        # start so every episode logs its own observability; in_fov_frac ~ 0
        # once |offset| >= 90 (goal out of frame at t=0). Only measured when
        # the orientation-controlled start is active (avoids the render/raycast
        # cost on the plain distance sweep).
        if self.start_yaw_offset is not None:
            self._start_in_fov_frac = self._measure_start_visibility()

        return proprio, achieved

    def _apply_start_pose(
        self, goal_proprio: np.ndarray
    ) -> tuple[np.ndarray, float | None]:
        """Teleport the base to the explicit ``start_pose`` ``(x, y, yaw)``.

        Returns the settled proprio and the straight-line start-to-goal
        distance; also records the goal-fixture in-FOV fraction at the
        start in ``info['start_in_fov_frac']``. Keeps the native start
        (with a warning) if the base planar joints are not found.
        """
        joints = self._find_base_planar_joints()
        if joints is None:
            logging.warning(
                'RoboCasaNavigateKitchenEnv: start_pose set but base planar '
                'joints not found; keeping native start.'
            )
            return self._extract_proprio(
                self.env._get_observations(force_update=True)
            ), None

        x, y, yaw = self.start_pose
        self._teleport_base(joints, x, y, yaw)
        self._settle_sim()
        obs_dict = self.env._get_observations(force_update=True)
        proprio = self._extract_proprio(obs_dict)
        dist = float(
            np.hypot(
                proprio[0] - goal_proprio[0], proprio[1] - goal_proprio[1]
            )
        )
        bx, by, byaw = self._base_world_pose()
        logging.info(
            f'[start_pose] requested=({x:.3f}, {y:.3f}, {yaw:.3f}) '
            f'achieved=({bx:.3f}, {by:.3f}, {byaw:.3f}) dist_to_goal={dist:.3f}'
        )
        self._start_in_fov_frac = self._measure_start_visibility()
        return proprio, dist

    def _measure_start_visibility(self) -> float | None:
        """Raycast goal-fixture visibility at the current base pose.

        Logs and returns ``in_fov_frac`` (the key orientation-sweep number:
        the fraction of goal-fixture sample points inside the camera frustum),
        plus the ``occlusion`` / ``visibility`` metrics, via
        :func:`occlusion.compute_occlusion`. Any failure is non-fatal
        (returns ``None``) so a metric error can never abort an episode.
        """
        try:
            from stable_worldmodel.envs.robocasa_kitchen import (
                occlusion as occ,
            )

            geom_ids = self._target_fixture_geom_ids()
            metric = occ.compute_occlusion(
                self,
                geom_ids=geom_ids,
                n_points=self.occlusion_n_points,
                rng=np.random.default_rng(0),
            )
            logging.info(
                '[start_visibility] in_fov_frac={:.3f} occlusion={:.3f} '
                'visibility={:.3f} n_in_fov={}/{}'.format(
                    metric['in_fov_frac'],
                    metric['occlusion'],
                    metric['visibility'],
                    metric['n_in_fov'],
                    metric['n_points'],
                )
            )
            return float(metric['in_fov_frac'])
        except Exception as exc:  # noqa: BLE001
            logging.warning(
                'RoboCasaNavigateKitchenEnv: start-visibility metric failed '
                '({}); recording start_in_fov_frac=None.',
                exc,
            )
            return None

    def _target_fixture_geom_ids(self) -> set[int]:
        """Goal-fixture geom ids for the current scene (recomputed/reset).

        The target fixture changes every scene reset, so this is
        recomputed each episode rather than cached across resets.
        """
        from stable_worldmodel.envs.robocasa_kitchen import occlusion

        self._target_geom_ids = occlusion.fixture_geom_ids(
            self.env.sim, self.env.target_fixture
        )
        return self._target_geom_ids

    def _apply_controlled_occlusion_start(
        self,
        proprio: np.ndarray,
        goal_proprio: np.ndarray,
    ) -> tuple[np.ndarray, float | None, float | None]:
        """Teleport to a ring start chosen to hit a target occlusion level.

        Samples ``occlusion_n_candidates`` collision-free candidate poses on
        the ``start_distance`` ring around the goal (all facing the docking
        heading ``env.target_ori[2]`` — see
        :func:`occlusion.sample_ring_poses` for why the yaw is fixed rather
        than facing the goal point), scores each by the raycast goal-fixture
        occlusion (:func:`occlusion.compute_occlusion`), and teleports to the
        candidate whose occlusion is closest to ``occlusion_target`` (any
        within ``occlusion_tol`` is acceptable; otherwise the nearest is
        used). Returns ``(proprio, achieved_distance, achieved_occlusion)``.

        Requires ``start_distance`` (the ring radius) to be set; if it is
        ``None`` this is a no-op returning ``(proprio, None, None)``. Because
        ring starts do not face the goal *point*, ``pos_check`` is only
        satisfied after the policy repositions to the dock — the docking
        heading (``ori_check``) already holds from step 0. This trades the
        on-ray "drive straight in" guarantee for controllable occlusion at a
        fixed distance; it is intended for occlusion-binned analysis, not the
        distance sweep.
        """
        from stable_worldmodel.envs.robocasa_kitchen import occlusion as occ

        if self.start_distance is None:
            logging.warning(
                'RoboCasaNavigateKitchenEnv: occlusion_target set but '
                'start_distance (ring radius) is None; skipping controlled '
                'occlusion start.'
            )
            return proprio, None, None

        goal_xy = (float(goal_proprio[0]), float(goal_proprio[1]))
        target_yaw = float(np.asarray(self.env.target_ori).reshape(3)[2])
        radius = float(self.start_distance)

        joints = self._find_base_planar_joints()
        if joints is None:
            logging.warning(
                'RoboCasaNavigateKitchenEnv: occlusion start requested but '
                'base planar joints not found; keeping native start.'
            )
            return proprio, None, None

        geom_ids = self._target_fixture_geom_ids()
        rng = np.random.default_rng(0)
        candidates = occ.sample_ring_poses(
            goal_xy, target_yaw, radius, self.occlusion_n_candidates
        )

        scored: list[
            tuple[float, float, float, float]
        ] = []  # (occ, x, y, yaw)
        for cx, cy, cyaw in candidates:
            if self._base_in_collision(joints, cx, cy, cyaw):
                continue
            self._settle_sim()
            metric = occ.compute_occlusion(
                self,
                geom_ids=geom_ids,
                n_points=self.occlusion_n_points,
                rng=rng,
            )
            occ_val = metric['occlusion']
            if not np.isfinite(occ_val):
                # goal fixture entirely out of frame at this pose — treat as
                # fully occluded/unobservable for selection purposes.
                occ_val = 1.0
            scored.append((float(occ_val), cx, cy, cyaw))

        if not scored:
            logging.warning(
                'RoboCasaNavigateKitchenEnv: no collision-free ring '
                'candidate found for occlusion start; keeping native start.'
            )
            return proprio, None, None

        # Prefer any candidate within tolerance; otherwise the closest.
        target = float(self.occlusion_target)
        within = [
            s for s in scored if abs(s[0] - target) <= self.occlusion_tol
        ]
        pool = within if within else scored
        best = min(pool, key=lambda s: abs(s[0] - target))
        best_occ, bx, by, byaw = best

        self._teleport_base(joints, bx, by, byaw)
        self._settle_sim()
        obs_dict = self.env._get_observations(force_update=True)
        proprio = self._extract_proprio(obs_dict)
        achieved_d = float(np.hypot(bx - goal_xy[0], by - goal_xy[1]))

        logging.info(
            f'[occlusion_start] target={target:.3f} achieved_occ={best_occ:.3f} radius={radius:.3f} '
            f'achieved_d={achieved_d:.3f} n_candidates={self.occlusion_n_candidates} n_free={len(scored)}'
        )
        return proprio, achieved_d, best_occ

    def _settle_sim(self) -> None:
        """Advance the sim a few steps so a teleported pose settles.

        Uses raw MuJoCo integration (``sim.step``) rather than
        ``env.step`` so the episode's ``TimeLimit`` budget is not consumed;
        falls back to ``sim.forward`` (kinematics refresh only) if raw
        stepping fails.
        """
        sim = self.env.sim
        try:
            for _ in range(_SETTLE_STEPS):
                sim.step()
        except Exception as exc:  # noqa: BLE001
            logging.debug(f'settle sim.step() failed ({exc}); forward only')
        sim.forward()

    def _base_in_collision(
        self,
        joints: tuple[str, str, str],
        x: float,
        y: float,
        yaw: float,
    ) -> bool:
        """Teleport the base to ``(x, y, yaw)`` and report a fixture hit.

        Teleports (kinematic write + ``sim.forward``), then scans MuJoCo
        contacts for any robot-vs-fixture pair (floor/ground contacts and
        robot self-collisions are ignored — see
        :meth:`_count_robot_fixture_contacts`). Any failure is treated as
        collision-free so a probing error can never silently block the
        whole sweep.
        """
        try:
            self._teleport_base(joints, x, y, yaw)
            return self._count_robot_fixture_contacts() > 0
        except Exception:  # noqa: BLE001
            logging.warning(
                'RoboCasaNavigateKitchenEnv: collision probe failed; '
                'treating pose as collision-free.'
            )
            return False

    def _count_robot_fixture_contacts(self) -> int:
        """Count active MuJoCo contacts between the robot and a fixture.

        A contact counts iff exactly one geom is a robot geom
        (:data:`_ROBOT_GEOM_PREFIXES`) and the other is a *named*,
        non-floor environment geom. Robot self-collisions (both robot),
        environment-environment contacts (neither robot), floor/ground
        contacts, and unnamed geoms are all skipped.
        """
        sim = self.env.sim
        count = 0
        for i in range(int(sim.data.ncon)):
            contact = sim.data.contact[i]
            g1 = sim.model.geom_id2name(int(contact.geom1))
            g2 = sim.model.geom_id2name(int(contact.geom2))
            r1 = self._is_robot_geom(g1)
            r2 = self._is_robot_geom(g2)
            if r1 == r2:
                continue  # self-collision or env-env — not a fixture hit
            other = g2 if r1 else g1
            if not other:
                continue  # unnamed geom — ignore (bias toward free)
            low = other.lower()
            if any(s in low for s in _COLLISION_IGNORE_SUBSTRINGS):
                continue
            count += 1
        return count

    @staticmethod
    def _is_robot_geom(name: str | None) -> bool:
        """True iff ``name`` marks an arm/gripper/mobile-base geom."""
        if not name:
            return False
        return any(prefix in name for prefix in _ROBOT_GEOM_PREFIXES)

    def _render_goal(self, goal_proprio: np.ndarray) -> np.ndarray:
        """Render the goal image by teleporting the base, then restoring.

        Follows the save/teleport/render/restore pattern used by
        ``MiniWorldRoomEnv._render_from_pose``: save the mobile base's
        planar joint qpos, move it to the target pose, ``sim.forward()``,
        render, restore, ``sim.forward()`` again.
        """
        joints = self._find_base_planar_joints()
        if joints is None:
            return self.render()

        sim = self.env.sim
        target_x = float(goal_proprio[0])
        target_y = float(goal_proprio[1])
        target_yaw = _quat_xyzw_to_yaw(goal_proprio[3:7])

        qpos_idx = [_qpos_index(sim, name) for name in joints]
        saved_qpos = [float(sim.data.qpos[i]) for i in qpos_idx]

        try:
            self._teleport_base(joints, target_x, target_y, target_yaw)
            img = self.render()
        finally:
            for idx, value in zip(qpos_idx, saved_qpos):
                sim.data.qpos[idx] = value
            sim.forward()

        return img
