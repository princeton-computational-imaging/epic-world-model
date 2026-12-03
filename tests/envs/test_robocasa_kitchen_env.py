"""Tests for swm/RoboCasaNavigateKitchen{,Pretrain}-v0.

robocasa/robosuite are not part of this repo's main `uv` environment —
they hard-assert exact `mujoco==3.3.1` / `numpy==2.2.5` pins at import
time (see `docs/guides/robocasa.md` for the dedicated venv). Tests that need a
live env are gated behind `_robocasa_available()` and must SKIP cleanly
here; the registration, `dataset_action_to_env`, quat-helper, and expert-
policy geometry tests are pure numpy and always run.
"""

import numpy as np
import pytest

import stable_worldmodel as swm  # noqa: F401 — registers the env ids
from stable_worldmodel.envs.robocasa_kitchen.env import (
    _quat_xyzw_to_yaw,
    _validate_action_dims,
    _yaw_to_quat_xyzw,
    compact_base_action_to_dataset,
    compose_start_yaw,
    dataset_action_to_env,
    docking_ray_start_pose,
    interpolate_start_pose,
    solve_start_distance,
    solve_start_distance_docking,
    wrap_to_pi,
    scatter_reduced_action,
)
from stable_worldmodel.envs.robocasa_kitchen.expert_policy import (
    NavigateKitchenExpertPolicy,
)
from stable_worldmodel.envs.robocasa_kitchen.occlusion import (
    allocate_points_per_geom,
    in_fov_mask,
    project_world_to_pixel,
    sample_ring_poses,
)


def _robocasa_available() -> bool:
    try:
        from stable_worldmodel.envs.robocasa_kitchen.env import (
            _import_robocasa,
        )

        _import_robocasa()
        return True
    except Exception:
        return False


_ROBOCASA_OK = _robocasa_available()
_gated = pytest.mark.skipif(
    not _ROBOCASA_OK,
    reason='robocasa/robosuite not importable in this venv '
    '(see docs/guides/robocasa.md for the dedicated venv setup)',
)


# ---------------------------------------------------------------------
# Ungated: registration
# ---------------------------------------------------------------------


def test_envs_are_registered():
    assert 'swm/RoboCasaNavigateKitchen-v0' in swm.envs.WORLDS
    assert 'swm/RoboCasaNavigateKitchenPretrain-v0' in swm.envs.WORLDS


def test_envs_are_continuous_not_discrete():
    assert 'swm/RoboCasaNavigateKitchen-v0' not in swm.envs.DISCRETE_WORLDS
    assert (
        'swm/RoboCasaNavigateKitchenPretrain-v0'
        not in swm.envs.DISCRETE_WORLDS
    )


# ---------------------------------------------------------------------
# Ungated: dataset_action_to_env (pure numpy)
# ---------------------------------------------------------------------


def test_dataset_action_to_env_identity_layout():
    split_indexes = {
        'right': (0, 6),
        'right_gripper': (6, 7),
        'base': (7, 10),
        'torso': (10, 11),
    }
    action = (np.arange(12, dtype=np.float32) / 11.0) - 0.5
    out = dataset_action_to_env(action, split_indexes, total_dim=12)
    assert out.shape == (12,)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, action)


def test_dataset_action_to_env_shifted_layout():
    # A synthetic env layout where 'right' starts at offset 1 (some
    # other part occupies index 0) and the flat action is wider than
    # 12-D (e.g. a second arm) — base_mode still must land on the very
    # last index regardless of `split_indexes` contents.
    split_indexes = {
        'right': (1, 7),
        'right_gripper': (7, 8),
        'base': (8, 11),
        'torso': (11, 12),
    }
    total_dim = 13
    action = np.array(
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, -0.1, -0.2, -0.3],
        dtype=np.float32,
    )
    out = dataset_action_to_env(action, split_indexes, total_dim)
    assert out.shape == (13,)
    np.testing.assert_allclose(out[1:7], action[0:6])  # eef pos+rot
    np.testing.assert_allclose(out[7:8], action[6:7])  # gripper
    np.testing.assert_allclose(out[8:11], action[7:10])  # base
    np.testing.assert_allclose(out[11:12], action[10:11])  # torso
    assert out[0] == 0.0  # untouched slot
    assert out[-1] == action[11]  # base_mode


def test_dataset_action_to_env_missing_part_left_zero():
    # A layout that has no 'torso' part at all (e.g. a fixed-torso
    # robot) — the corresponding output slot should simply stay zero
    # instead of raising, while base_mode is still always set.
    split_indexes = {
        'right': (0, 6),
        'right_gripper': (6, 7),
        'base': (7, 10),
    }
    action = np.ones(12, dtype=np.float32)
    out = dataset_action_to_env(action, split_indexes, total_dim=12)
    np.testing.assert_allclose(out[0:10], np.ones(10, dtype=np.float32))
    assert out[10] == 0.0  # no segment maps to this slot -> stays zero
    assert out[-1] == action[11]  # base_mode always set regardless


def test_dataset_action_to_env_wrong_input_shape_raises():
    with pytest.raises(AssertionError):
        dataset_action_to_env(np.zeros(11), {}, total_dim=12)


def test_dataset_action_to_env_mismatched_segment_width_raises():
    split_indexes = {'right': (0, 5)}  # 5 wide, but dataset segment is 6
    with pytest.raises(ValueError):
        dataset_action_to_env(
            np.zeros(12, dtype=np.float32), split_indexes, total_dim=12
        )


# ---------------------------------------------------------------------
# Ungated: scatter_reduced_action (pure numpy)
# ---------------------------------------------------------------------


def test_scatter_reduced_action_places_values_and_zeros_rest():
    out = scatter_reduced_action([0.4, -0.2, 0.9], [7, 8, 9])
    assert out.shape == (12,)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[7:10], [0.4, -0.2, 0.9])
    rest = np.delete(out, [7, 8, 9])
    np.testing.assert_allclose(rest, np.zeros(9, dtype=np.float32))


def test_scatter_reduced_action_non_contiguous_dims():
    out = scatter_reduced_action([0.5, -0.75], [7, 9])
    assert out.shape == (12,)
    assert out[7] == pytest.approx(0.5)
    assert out[9] == pytest.approx(-0.75)
    rest = np.delete(out, [7, 9])
    np.testing.assert_allclose(rest, np.zeros(10, dtype=np.float32))


def test_scatter_reduced_action_width_mismatch_raises():
    with pytest.raises(ValueError):
        scatter_reduced_action([0.1, 0.2], [7, 8, 9])


# ---------------------------------------------------------------------
# Ungated: _validate_action_dims (pure python)
# ---------------------------------------------------------------------


def test_validate_action_dims_accepts_valid_list():
    _validate_action_dims([7, 8, 9])  # should not raise


def test_validate_action_dims_rejects_empty():
    with pytest.raises(ValueError):
        _validate_action_dims([])


def test_validate_action_dims_rejects_out_of_range():
    with pytest.raises(ValueError):
        _validate_action_dims([0, 12])


def test_validate_action_dims_rejects_duplicates():
    with pytest.raises(ValueError):
        _validate_action_dims([7, 8, 8])


# ---------------------------------------------------------------------
# Ungated: compact_base_action_to_dataset (pure numpy)
# ---------------------------------------------------------------------


def test_compact_base_action_scatters_to_base_dims():
    # [x, y, yaw] must land on dataset dims [7, 8, 9]; every other dim
    # (arm 0-6, torso 10, mode 11) stays zero — nav_only sets mode later.
    action = np.array([0.3, -0.5, 0.8], dtype=np.float32)
    out = compact_base_action_to_dataset(action)
    assert out.shape == (12,)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[7:10], action)  # base x, y, yaw
    np.testing.assert_allclose(out[0:7], 0.0)  # arm + gripper untouched
    assert out[10] == 0.0  # torso untouched
    assert out[11] == 0.0  # base_mode set by nav_only masking, not here


def test_compact_base_action_roundtrips_through_env_remap():
    # The compact scatter followed by the dataset->env remap (identity
    # layout) must leave the base command on the env's `base` slice.
    split_indexes = {
        'right': (0, 6),
        'right_gripper': (6, 7),
        'base': (7, 10),
        'torso': (10, 11),
    }
    action = np.array([0.1, 0.2, -0.4], dtype=np.float32)
    dataset_action = compact_base_action_to_dataset(action)
    env_action = dataset_action_to_env(
        dataset_action, split_indexes, total_dim=12
    )
    np.testing.assert_allclose(env_action[7:10], action)


def test_compact_base_action_wrong_shape_raises():
    with pytest.raises(ValueError):
        compact_base_action_to_dataset(np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError):
        compact_base_action_to_dataset(np.zeros(12, dtype=np.float32))


# ---------------------------------------------------------------------
# Ungated: controlled-start geometry + bisection (pure numpy)
# ---------------------------------------------------------------------


def test_interpolate_point_on_segment_distance_from_goal():
    # Goal at origin, native start 4 m east. A start distance of 1.5 m must
    # land 1.5 m east of the goal, on the segment, facing the goal (yaw pi).
    x, y, yaw = interpolate_start_pose((4.0, 0.0), (0.0, 0.0), 1.5)
    assert abs(x - 1.5) < 1e-6
    assert abs(y - 0.0) < 1e-6
    # facing the goal (which is to the west) -> yaw == +-pi
    assert abs(abs(yaw) - np.pi) < 1e-6


def test_interpolate_facing_yaw_diagonal():
    # Native start north-east of goal; the point faces back toward the goal
    # (south-west), i.e. yaw == atan2(-1, -1) == -3pi/4.
    gx, gy = 2.0, 3.0
    sx, sy = 2.0 + 3.0, 3.0 + 3.0  # 45deg, native distance ~4.24 m
    x, y, yaw = interpolate_start_pose((sx, sy), (gx, gy), 1.0)
    # point is 1 m from goal along the diagonal toward the start
    d = np.hypot(x - gx, y - gy)
    assert abs(d - 1.0) < 1e-6
    # on the segment: same 45deg bearing from goal
    assert abs((x - gx) - (y - gy)) < 1e-6
    expected_yaw = np.arctan2(gy - y, gx - x)
    assert abs(yaw - expected_yaw) < 1e-6


def test_interpolate_clamps_distance_to_native():
    # Requesting a distance beyond the native start clamps to the native
    # start itself (point == start).
    x, y, _ = interpolate_start_pose((1.0, 0.0), (0.0, 0.0), 5.0)
    assert abs(x - 1.0) < 1e-6 and abs(y - 0.0) < 1e-6


def test_solve_keeps_native_when_already_closer():
    # Native distance (1 m) < requested (2 m): keep native, no teleport.
    x, y, _yaw, achieved, teleported = solve_start_distance(
        (1.0, 0.0), (0.0, 0.0), 2.0, is_free=lambda *_: True
    )
    assert teleported is False
    assert abs(achieved - 1.0) < 1e-6
    assert abs(x - 1.0) < 1e-6 and abs(y - 0.0) < 1e-6


def test_solve_teleports_to_requested_when_free():
    x, _y, _yaw, achieved, teleported = solve_start_distance(
        (4.0, 0.0), (0.0, 0.0), 1.5, is_free=lambda *_: True
    )
    assert teleported is True
    assert abs(achieved - 1.5) < 1e-6
    assert abs(x - 1.5) < 1e-6


def test_solve_bisects_back_to_nearest_free_point():
    # Everything within 2.5 m of the goal collides; free beyond. Requesting
    # 1.0 m must bisect back to just past the 2.5 m collision boundary and
    # report an achieved distance >= 2.5 (and < native 4.0).
    native = 4.0

    def is_free(x, y, yaw):
        return np.hypot(x, y) >= 2.5

    x, y, yaw, achieved, teleported = solve_start_distance(
        (native, 0.0), (0.0, 0.0), 1.0, is_free=is_free, max_tries=20
    )
    assert teleported is True
    assert achieved >= 2.5 - 1e-9
    assert achieved < native
    # accepted point is itself collision-free
    assert is_free(x, y, yaw)
    # bisection converges close to the boundary (nearest free to the goal)
    assert achieved < 2.6


def test_solve_falls_back_to_native_when_all_collide():
    # No point in [requested, native] is free -> keep native, no teleport.
    x, _y, _yaw, achieved, teleported = solve_start_distance(
        (4.0, 0.0), (0.0, 0.0), 1.0, is_free=lambda *_: False
    )
    assert teleported is False
    assert abs(achieved - 4.0) < 1e-6
    assert abs(x - 4.0) < 1e-6


# ---------------------------------------------------------------------
# Ungated: docking-ray controlled-start geometry + bisection (pure numpy)
#
# The fix for the teleport-start 0/N bug (diagnostics/
# TELEPORT_SUCCESS_DIAGNOSIS.md): the controlled start is placed on the
# DOCKING RAY (behind target_pos along -target_yaw, facing target_yaw), NOT
# on the [native_start -> goal] segment facing the goal point.
# ---------------------------------------------------------------------


def test_docking_ray_places_behind_goal_facing_docking_yaw():
    # Goal at origin, docking yaw 0 (facing +x). A start distance of 1.5 m
    # must land 1.5 m *behind* the dock (at x = -1.5, y = 0) and face the
    # docking heading (yaw == 0), so driving forward (+body_x) heads at the
    # goal while holding the heading.
    x, y, yaw = docking_ray_start_pose((0.0, 0.0), 0.0, 1.5)
    assert abs(x - (-1.5)) < 1e-9
    assert abs(y - 0.0) < 1e-9
    assert abs(yaw - 0.0) < 1e-9


def test_docking_ray_yaw_equals_docking_yaw_diagonal():
    # A non-axis docking heading: the start must sit d behind the goal along
    # -target_yaw and carry yaw == target_yaw exactly (independent of any
    # native start — pure function of the goal + docking heading).
    gx, gy = 2.0, 3.0
    tyaw = 0.7
    d = 1.25
    x, y, yaw = docking_ray_start_pose((gx, gy), tyaw, d)
    assert abs(yaw - tyaw) < 1e-9
    # exactly d from the goal
    assert abs(np.hypot(x - gx, y - gy) - d) < 1e-9
    # behind the dock: displacement is -d*(cos,sin)
    assert abs((x - gx) - (-d * np.cos(tyaw))) < 1e-9
    assert abs((y - gy) - (-d * np.sin(tyaw))) < 1e-9
    # driving forward (+target_yaw) from the start heads toward the goal
    fwd = np.array([np.cos(tyaw), np.sin(tyaw)])
    to_goal = np.array([gx - x, gy - y])
    to_goal /= np.linalg.norm(to_goal)
    assert np.dot(fwd, to_goal) > 1.0 - 1e-9


def test_docking_ray_clamps_negative_distance_to_zero():
    x, y, yaw = docking_ray_start_pose((1.0, -2.0), 0.3, -5.0)
    assert abs(x - 1.0) < 1e-9 and abs(y - (-2.0)) < 1e-9  # at the dock
    assert abs(yaw - 0.3) < 1e-9


def test_solve_docking_teleports_to_requested_when_free():
    x, _y, yaw, achieved, teleported = solve_start_distance_docking(
        (0.0, 0.0), 0.0, 1.5, is_free=lambda *_: True
    )
    assert teleported is True
    assert abs(achieved - 1.5) < 1e-6
    assert abs(x - (-1.5)) < 1e-6  # behind the dock along -yaw
    assert abs(yaw - 0.0) < 1e-6


def test_solve_docking_bisects_toward_goal_on_collision():
    # Docking yaw 0 -> ray runs along -x. Everything farther than 1.0 m
    # behind the goal collides; nearer is free. Requesting 3.0 m must bisect
    # the distance DOWN toward the goal and accept an achieved distance just
    # under 1.0 (the nearest-to-requested free point on the ray).
    def is_free(x, y, yaw):
        # x = -d (yaw 0), so |x| == d; free iff within 1.0 m of the dock.
        return np.hypot(x, y) <= 1.0

    x, y, yaw, achieved, teleported = solve_start_distance_docking(
        (0.0, 0.0), 0.0, 3.0, is_free=is_free, max_tries=30
    )
    assert teleported is True
    assert achieved <= 1.0 + 1e-9
    assert achieved > 0.9  # converges just inside the 1.0 m free boundary
    assert is_free(x, y, yaw)  # accepted point is collision-free
    assert abs(yaw - 0.0) < 1e-9  # heading is always the docking yaw
    # placement is on the ray behind the goal
    assert abs(x - (-achieved)) < 1e-6 and abs(y - 0.0) < 1e-6


def test_solve_docking_falls_back_to_dock_when_all_collide():
    # Nothing on the ray is free -> fall back to the dock itself (d == 0),
    # still teleporting (there is no "keep native" branch anymore).
    x, y, yaw, achieved, teleported = solve_start_distance_docking(
        (0.5, -0.5), 1.0, 2.0, is_free=lambda *_: False, max_tries=10
    )
    assert teleported is True
    assert abs(achieved - 0.0) < 1e-9
    assert abs(x - 0.5) < 1e-9 and abs(y - (-0.5)) < 1e-9  # at the dock
    assert abs(yaw - 1.0) < 1e-9


# ---------------------------------------------------------------------
# Ungated: orientation-controlled (POMDP) start yaw composition (pure numpy)
# ---------------------------------------------------------------------


def test_wrap_to_pi_maps_into_range():
    # A spread of angles (incl. many wraps) must land in [-pi, pi] and stay
    # equivalent modulo 2pi (same cos/sin).
    for a in np.linspace(-4.0 * np.pi, 4.0 * np.pi, 97):
        w = wrap_to_pi(a)
        assert -np.pi - 1e-9 <= w <= np.pi + 1e-9
        assert abs(np.cos(w) - np.cos(a)) < 1e-9
        assert abs(np.sin(w) - np.sin(a)) < 1e-9


def test_wrap_to_pi_boundaries():
    assert abs(wrap_to_pi(0.0) - 0.0) < 1e-12
    # +pi wraps to -pi (same physical heading); 2pi -> 0.
    assert abs(wrap_to_pi(np.pi) - (-np.pi)) < 1e-9
    assert abs(wrap_to_pi(2.0 * np.pi) - 0.0) < 1e-9
    assert abs(wrap_to_pi(3.0 * np.pi) - (-np.pi)) < 1e-9


def test_compose_start_yaw_zero_offset_is_docking_heading():
    # Offset 0 deg must return the docking heading unchanged (up to wrap).
    for tyaw in (0.0, 0.7, -1.3, 2.9):
        out = compose_start_yaw(tyaw, 0.0)
        assert abs(np.cos(out) - np.cos(tyaw)) < 1e-9
        assert abs(np.sin(out) - np.sin(tyaw)) < 1e-9


def test_compose_start_yaw_degrees_to_radians_and_direction():
    # Composition adds `offset_deg` (converted to radians) to the docking
    # heading; verify the *relative* rotation for the sweep offsets, robust
    # to wrapping via the angle between headings.
    tyaw = 0.4
    for offset_deg in (0.0, 45.0, 90.0, 135.0, 180.0):
        out = compose_start_yaw(tyaw, offset_deg)
        # relative rotation = out - tyaw, wrapped; cos matches cos(offset_rad)
        rel = wrap_to_pi(out - tyaw)
        assert abs(np.cos(rel) - np.cos(np.deg2rad(offset_deg))) < 1e-9
        assert abs(np.sin(rel) - np.sin(np.deg2rad(offset_deg))) < 1e-9
        # output is always wrapped into range
        assert -np.pi - 1e-9 <= out <= np.pi + 1e-9


def test_compose_start_yaw_180_is_antiparallel():
    # A 180-deg offset must point opposite the docking heading: forward
    # (cos,sin) of the composed yaw is anti-parallel to the docking forward,
    # i.e. the goal (ahead along the docking heading) is directly behind ->
    # out of a forward-facing camera FOV.
    for tyaw in (0.0, 0.9, -2.1):
        out = compose_start_yaw(tyaw, 180.0)
        fwd = np.array([np.cos(out), np.sin(out)])
        dock_fwd = np.array([np.cos(tyaw), np.sin(tyaw)])
        assert np.dot(fwd, dock_fwd) < -1.0 + 1e-9


def test_compose_start_yaw_wraps_large_result():
    # docking heading near +pi plus a positive offset must wrap into range.
    out = compose_start_yaw(3.0, 90.0)  # 3.0 + ~1.571 = 4.571 rad -> wrap
    assert -np.pi - 1e-9 <= out <= np.pi + 1e-9
    expected = wrap_to_pi(3.0 + np.deg2rad(90.0))
    assert abs(wrap_to_pi(out - expected)) < 1e-9


# ---------------------------------------------------------------------
# Ungated: occlusion-metric geometry (pure numpy)
# ---------------------------------------------------------------------


def _pinhole_world_to_cam(f, cx, cy):
    # Camera at world origin looking down +z (world == camera frame here),
    # so world->pixel is just the intrinsics with an identity extrinsic.
    K = np.array(
        [[f, 0, cx, 0], [0, f, cy, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    return K


def test_project_world_to_pixel_center_and_depth():
    w2c = _pinhole_world_to_cam(f=100.0, cx=64.0, cy=64.0)
    # a point straight ahead (on the optical axis) projects to the centre;
    # depth is its +z distance.
    u, v, depth = project_world_to_pixel(np.array([[0.0, 0.0, 2.0]]), w2c)
    assert abs(u[0] - 64.0) < 1e-6
    assert abs(v[0] - 64.0) < 1e-6
    assert abs(depth[0] - 2.0) < 1e-6


def test_project_world_to_pixel_offset_and_behind():
    w2c = _pinhole_world_to_cam(f=100.0, cx=64.0, cy=64.0)
    pts = np.array([[0.5, -0.25, 2.0], [0.0, 0.0, -1.0]])
    u, v, depth = project_world_to_pixel(pts, w2c)
    # x/z = 0.25 -> u = 64 + 100*0.25 = 89; y/z = -0.125 -> v = 64 - 12.5
    assert abs(u[0] - 89.0) < 1e-6
    assert abs(v[0] - 51.5) < 1e-6
    # the second point is behind the camera -> negative depth
    assert depth[1] < 0.0


def test_in_fov_mask_frustum_membership():
    u = np.array([10.0, -1.0, 200.0, 50.0])
    v = np.array([10.0, 50.0, 50.0, 300.0])
    depth = np.array([1.0, 1.0, 1.0, 1.0])
    mask = in_fov_mask(u, v, depth, width=128, height=128)
    assert mask.tolist() == [True, False, False, False]
    # a point in-frame but behind the camera is out of frustum
    mask2 = in_fov_mask(
        np.array([10.0]), np.array([10.0]), np.array([-1.0]), 128, 128
    )
    assert mask2.tolist() == [False]


def test_allocate_points_per_geom_budget_and_proportionality():
    rbounds = np.array([1.0, 0.1, 0.1])
    counts = allocate_points_per_geom(rbounds, total=100)
    assert counts.sum() == 100
    assert (counts >= 1).all()
    # the largest geom gets the most points
    assert counts[0] > counts[1] and counts[0] > counts[2]


def test_allocate_points_per_geom_floor_one_each():
    rbounds = np.array([1.0, 2.0, 3.0])
    # asking for fewer points than geoms still gives one each
    counts = allocate_points_per_geom(rbounds, total=1)
    assert counts.tolist() == [1, 1, 1]
    assert allocate_points_per_geom(np.array([]), total=10).shape == (0,)


def test_sample_ring_poses_radius_yaw_and_docking_anchor():
    goal = (2.0, 3.0)
    tyaw = 0.6
    d = 1.5
    poses = sample_ring_poses(goal, tyaw, d, n_angles=8)
    assert len(poses) == 8
    for x, y, yaw in poses:
        # every candidate is exactly d from the goal ...
        assert abs(np.hypot(x - goal[0], y - goal[1]) - d) < 1e-9
        # ... and faces the docking heading regardless of ring position
        assert abs(yaw - tyaw) < 1e-9
    # the first candidate (angle 0) sits on the docking ray behind the dock
    x0, y0, _ = poses[0]
    assert abs(x0 - (goal[0] - d * np.cos(tyaw))) < 1e-9
    assert abs(y0 - (goal[1] - d * np.sin(tyaw))) < 1e-9


def test_sample_ring_poses_clamps_and_min_one():
    poses = sample_ring_poses((0.0, 0.0), 0.0, -3.0, n_angles=0)
    assert len(poses) == 1  # n_angles floored to 1
    x, y, _yaw = poses[0]
    assert abs(x) < 1e-9 and abs(y) < 1e-9  # radius clamped to 0


# ---------------------------------------------------------------------
# Ungated: quat<->yaw helpers (pure numpy)
# ---------------------------------------------------------------------


def test_yaw_quat_roundtrip():
    for yaw in (0.0, 0.5, -1.2, np.pi / 2, -np.pi / 2, 3.0):
        quat = _yaw_to_quat_xyzw(yaw)
        assert quat.shape == (4,)
        recovered = _quat_xyzw_to_yaw(quat)
        diff = (recovered - yaw + np.pi) % (2 * np.pi) - np.pi
        assert abs(diff) < 1e-5


def test_identity_yaw_is_identity_quat():
    quat = _yaw_to_quat_xyzw(0.0)
    np.testing.assert_allclose(quat, [0.0, 0.0, 0.0, 1.0], atol=1e-6)


# ---------------------------------------------------------------------
# Ungated: expert-policy geometry (synthetic infos, pure numpy)
# ---------------------------------------------------------------------


class _FakeSpec:
    id = 'swm/RoboCasaNavigateKitchen-v0'


class _FakeEnv:
    spec = _FakeSpec()


def _make_proprio(x: float, y: float, yaw: float) -> np.ndarray:
    quat = _yaw_to_quat_xyzw(yaw)
    tail = np.zeros(9, dtype=np.float32)
    return np.concatenate(
        [np.array([x, y, 0.0], dtype=np.float32), quat, tail]
    ).astype(np.float32)


def test_expert_set_env_asserts_env_id():
    policy = NavigateKitchenExpertPolicy()

    class _BadSpec:
        id = 'swm/SomeOtherEnv-v0'

    class _BadEnv:
        spec = _BadSpec()

    with pytest.raises(AssertionError):
        policy.set_env(_BadEnv())


def test_expert_drives_forward_when_goal_ahead():
    policy = NavigateKitchenExpertPolicy()
    policy.set_env(_FakeEnv())
    proprio = _make_proprio(0.0, 0.0, 0.0)[None, :]
    goal = _make_proprio(1.0, 0.0, 0.0)[None, :]
    action = policy.get_action({'proprio': proprio, 'goal_proprio': goal})

    assert action.shape == (1, 12)
    assert action[0, 6] == -1.0  # gripper
    assert action[0, 11] == 1.0  # base_mode
    assert action[0, 7] > 0.1  # forward
    assert abs(action[0, 9]) < 0.3  # roughly aligned -> little rotation
    np.testing.assert_allclose(action[0, 0:6], 0.0)  # arm untouched
    assert action[0, 10] == 0.0  # torso untouched


def test_expert_rotates_in_place_when_goal_behind():
    policy = NavigateKitchenExpertPolicy()
    policy.set_env(_FakeEnv())
    proprio = _make_proprio(0.0, 0.0, 0.0)[None, :]
    goal = _make_proprio(-1.0, 0.0, 0.0)[None, :]
    action = policy.get_action({'proprio': proprio, 'goal_proprio': goal})

    assert abs(action[0, 9]) > 0.5  # strong rotation
    assert abs(action[0, 7]) < 1e-6  # no forward motion while turning


def test_expert_aligns_yaw_only_once_at_goal():
    policy = NavigateKitchenExpertPolicy(pos_tol=0.2)
    policy.set_env(_FakeEnv())
    proprio = _make_proprio(0.0, 0.0, 0.0)[None, :]
    # Within pos_tol but misaligned in yaw.
    goal = _make_proprio(0.05, 0.0, np.pi / 2)[None, :]
    action = policy.get_action({'proprio': proprio, 'goal_proprio': goal})

    assert abs(action[0, 7]) < 1e-6  # no forward
    assert abs(action[0, 8]) < 1e-6  # no lateral (never used)
    assert abs(action[0, 9]) > 0.3  # yaw correction


def test_expert_zero_action_when_aligned_at_goal():
    policy = NavigateKitchenExpertPolicy(pos_tol=0.2, align_tol=0.3)
    policy.set_env(_FakeEnv())
    proprio = _make_proprio(0.0, 0.0, 0.3)[None, :]
    goal = _make_proprio(0.02, -0.01, 0.32)[None, :]
    action = policy.get_action({'proprio': proprio, 'goal_proprio': goal})

    assert abs(action[0, 7]) < 1e-6
    assert abs(action[0, 9]) < 1e-6


def test_expert_handles_history_stacking_dim():
    policy = NavigateKitchenExpertPolicy()
    policy.set_env(_FakeEnv())
    proprio = _make_proprio(0.0, 0.0, 0.0)[None, None, :]  # (n_envs, hist, D)
    goal = _make_proprio(1.0, 0.0, 0.0)[None, None, :]
    action = policy.get_action({'proprio': proprio, 'goal_proprio': goal})
    assert action.shape == (1, 12)


# ---------------------------------------------------------------------
# Gated: require a live robocasa/robosuite install (see docs/guides/robocasa.md)
# ---------------------------------------------------------------------


@_gated
def test_reset_and_step_info_keys_match():
    import gymnasium as gym

    env = gym.make('swm/RoboCasaNavigateKitchen-v0').unwrapped
    obs, info = env.reset(seed=0)
    reset_keys = set(info.keys())

    for key in (
        'env_name',
        'state',
        'goal',
        'goal_proprio',
        'success',
    ):
        assert key in info

    # `proprio` is surfaced via the obs dict only; the wrapper stack
    # (`EverythingToInfoWrapper`) merges obs keys into `info` and
    # asserts they don't collide with keys the env set itself.
    assert 'proprio' not in info
    assert obs['proprio'].shape == (16,)
    assert obs['proprio'].dtype == np.float32
    assert info['goal_proprio'].shape == (16,)
    assert info['goal'].dtype == np.uint8
    assert info['goal'].ndim == 3 and info['goal'].shape[2] == 3
    assert isinstance(info['success'], bool)
    assert 'action' not in info

    _, _, terminated, truncated, info2 = env.step(env.action_space.sample())
    assert set(info2.keys()) == reset_keys
    assert isinstance(terminated, bool)
    assert truncated is False
    env.close()


@_gated
def test_nav_only_sanitizes_arm_actions():
    from stable_worldmodel.envs.robocasa_kitchen.env import (
        RoboCasaNavigateKitchenEnv,
    )

    env = RoboCasaNavigateKitchenEnv(nav_only=True)
    obs0, _ = env.reset(seed=0)
    eef0 = obs0['proprio'][7:10].copy()

    action = np.ones(12, dtype=np.float32)
    obs = obs0
    for _ in range(5):
        obs, _, _, _, _ = env.step(action)

    eef1 = obs['proprio'][7:10]
    assert np.linalg.norm(eef1 - eef0) < 0.05
    env.close()


@_gated
def test_action_dims_reduces_action_space():
    from stable_worldmodel.envs.robocasa_kitchen.env import (
        RoboCasaNavigateKitchenEnv,
    )

    env = RoboCasaNavigateKitchenEnv(action_dims=[7, 8, 9])
    assert env.action_space.shape == (3,)
    env.close()

    env = RoboCasaNavigateKitchenEnv()
    assert env.action_space.shape == (12,)
    env.close()


@_gated
def test_compact_base_action_is_action_dims_shorthand():
    from stable_worldmodel.envs.robocasa_kitchen.env import (
        RoboCasaNavigateKitchenEnv,
    )

    env = RoboCasaNavigateKitchenEnv(compact_base_action=True)
    assert env.action_space.shape == (3,)
    assert env.action_dims == [7, 8, 9]
    env.close()


def test_compact_base_action_conflicting_action_dims_raises():
    # The kwarg check runs before the lazy robocasa import, so this is
    # ungated.
    from stable_worldmodel.envs.robocasa_kitchen.env import (
        RoboCasaNavigateKitchenEnv,
    )

    with pytest.raises(ValueError, match='compact_base_action'):
        RoboCasaNavigateKitchenEnv(
            compact_base_action=True, action_dims=[7, 8]
        )


@_gated
def test_goal_image_is_non_trivial():
    from stable_worldmodel.envs.robocasa_kitchen.env import (
        RoboCasaNavigateKitchenEnv,
    )

    env = RoboCasaNavigateKitchenEnv()
    _, info = env.reset(seed=0)
    goal = info['goal']
    assert float(goal.std()) > 1.0  # not a single flat color
    env.close()


@_gated
def test_world_collect_smoke(tmp_path):
    world = swm.World(
        'swm/RoboCasaNavigateKitchen-v0',
        num_envs=1,
        image_shape=(64, 64),
        max_episode_steps=20,
    )
    world.set_policy(NavigateKitchenExpertPolicy())
    # HDF5, matching the real collection pipeline
    # (`scripts/data/collect_robocasa_nav.py` writes swm-native HDF5
    # shards). The Lance writer would sanitize the dotted column name to
    # `variation_rng_seed` (`data/formats/lance.py::_to_lance_name`);
    # HDF5 preserves `variation.rng_seed` as-is.
    out = tmp_path / 'robocasa_nav_smoke.h5'
    world.collect(
        out,
        episodes=2,
        seed=0,
        options={'variation': ['rng_seed']},
        format='hdf5',
    )
    world.envs.close()

    ds = swm.data.load_dataset(str(out))
    assert 'variation.rng_seed' in ds.column_names
    assert len(ds.lengths) == 2


@_gated
def test_expert_reaches_goal_within_budget():
    import gymnasium as gym

    reached_any = False
    for seed in (0, 1, 2):
        env = gym.make('swm/RoboCasaNavigateKitchen-v0')
        policy = NavigateKitchenExpertPolicy()
        policy.set_env(env)
        obs, info = env.reset(seed=seed)
        proprio = obs['proprio'][None, :]
        goal_proprio = info['goal_proprio'][None, :]
        reached = False
        for _ in range(450):
            action = policy.get_action(
                {'proprio': proprio, 'goal_proprio': goal_proprio}
            )[0]
            obs, _, terminated, _, info = env.step(action)
            proprio = obs['proprio'][None, :]
            goal_proprio = info['goal_proprio'][None, :]
            if terminated:
                reached = True
                break
        env.close()
        if reached:
            reached_any = True
            break

    assert reached_any, 'expert failed to reach the goal on all 3 seeds'
