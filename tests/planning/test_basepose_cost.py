"""Synthetic (no-GPU) tests for the hybrid BasePoseCost planning term.

Verifies (1) the kinematic base-velocity integration hits a known
displacement, (2) yaw integrates and rotates the subsequent xy direction
(body-frame semantics), and (3) the cost decreases monotonically for
candidates that drive toward the goal vs away.
"""

import math

import numpy as np
import torch

from stable_worldmodel.planning.objective import (
    BasePoseCost,
    make_goal_mse_basepose,
)


class _IdentityScaler:
    """Minimal sklearn-StandardScaler stand-in (un-norm is identity)."""

    def __init__(self, dim):
        self.mean_ = np.zeros(dim, dtype=np.float32)
        self.scale_ = np.ones(dim, dtype=np.float32)


def _proprio(x, y, yaw):
    """(16,) proprio vector with base pose (x, y, yaw), scalar-last quat."""
    p = np.zeros(16, dtype=np.float32)
    p[0], p[1] = x, y
    p[3:7] = [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]  # xyzw
    return p


def _fwd_action_block(vx, vy, vyaw, action_block=5):
    """One horizon step: action_block sub-steps of [vx, vy, vyaw]."""
    return np.tile([vx, vy, vyaw], action_block).astype(np.float32)


def _make_cost(action_block=5, yaw_weight=0.5):
    cost = BasePoseCost(action_block=action_block, yaw_weight=yaw_weight)
    cost.set_scalers(_IdentityScaler(16), _IdentityScaler(3))
    return cost


def _info(actions, cur_proprio, goal_proprio):
    """Assemble a (B=1, S, ...) info_dict as the solver would present it."""
    a = torch.tensor(actions)[None]  # (1, S, H, A)
    S = a.shape[1]
    cur = torch.tensor(cur_proprio)[None, None, None].expand(1, S, 1, 16)
    goal = torch.tensor(goal_proprio)[None, None, None].expand(1, S, 1, 16)
    return {
        'action_candidates': a.contiguous(),
        'proprio': cur.contiguous(),
        'goal_proprio': goal.contiguous(),
    }


def test_known_forward_displacement():
    """Forward command integrates to n_sub * s_xy metres along +x at yaw 0."""
    cost = _make_cost()
    H, ab = 2, 5
    n_sub = H * ab
    fwd = np.stack([_fwd_action_block(1.0, 0.0, 0.0) for _ in range(H)])
    # Reproduce the internal integration and check final x.
    expected_x = n_sub * cost.s_xy
    # goal at exactly the predicted endpoint -> cost ~ 0.
    info_at_goal = _info(
        fwd[None], _proprio(0, 0, 0), _proprio(expected_x, 0, 0)
    )
    c = cost(info_at_goal)
    assert c.shape == (1, 1)
    assert float(c[0, 0]) < 1e-2, f'cost at predicted endpoint = {float(c)}'
    # and a goal one metre short is ~1 m away.
    info_short = _info(
        fwd[None], _proprio(0, 0, 0), _proprio(expected_x - 1.0, 0, 0)
    )
    assert abs(float(cost(info_short)[0, 0]) - 1.0) < 1e-2


def test_yaw_rotates_subsequent_xy():
    """After a +90 deg yaw, a 'forward' xy command moves +y, not +x."""
    cost = _make_cost(yaw_weight=0.0)  # isolate xy
    ab = 5
    # step 1: pure yaw to +90 deg; step 2: pure forward.
    yaw_per_sub = cost.s_yaw
    n_yaw_sub = ab  # one horizon block of yaw
    total_yaw = n_yaw_sub * yaw_per_sub
    blk_yaw = _fwd_action_block(0.0, 0.0, 1.0)
    blk_fwd = _fwd_action_block(1.0, 0.0, 0.0)
    acts = np.stack([blk_yaw, blk_fwd])[None]  # (1, H=2, A)
    # predicted endpoint: y ~ ab*s_xy*sin(total_yaw), x ~ ab*s_xy*cos(total_yaw)
    ex = ab * cost.s_xy * math.cos(total_yaw)
    ey = ab * cost.s_xy * math.sin(total_yaw)
    info = _info(acts, _proprio(0, 0, 0), _proprio(ex, ey, 0))
    assert float(cost(info)[0, 0]) < 1e-2
    # a naive (no-rotation) integrator would have put the robot at (2*ab*s_xy, 0)
    assert ey > 1e-3  # yaw actually deflected the motion


def test_monotone_toward_goal():
    """Cost ranks forward < stay < backward when the goal is ahead (+x)."""
    cost = _make_cost()
    H, ab = 5, 5
    fwd = np.stack([_fwd_action_block(1.0, 0.0, 0.0) for _ in range(H)])
    back = np.stack([_fwd_action_block(-1.0, 0.0, 0.0) for _ in range(H)])
    stay = np.zeros((H, 3 * ab), dtype=np.float32)
    acts = np.stack([fwd, back, stay])  # (S=3, H, A)
    goal = _proprio(2.0, 0.0, 0.0)  # 2 m ahead
    info = _info(acts, _proprio(0, 0, 0), goal)
    c = cost(info)[0]  # (3,)
    c_fwd, c_back, c_stay = (float(v) for v in c)
    assert c_fwd < c_stay < c_back, (c_fwd, c_stay, c_back)


def test_hybrid_factory_composition():
    """make_goal_mse_basepose builds GoalMSE + lambda*BasePoseCost."""
    obj = make_goal_mse_basepose(lambda_basepose=3.0)
    assert obj.weights == [1.0, 3.0]
    # the BasePoseCost lives at objectives[1]; scalers still need wiring.
    bp = [m for m in obj.modules() if isinstance(m, BasePoseCost)]
    assert len(bp) == 1
    bp[0].set_scalers(_IdentityScaler(16), _IdentityScaler(3))
    H = 5
    fwd = np.stack([_fwd_action_block(1.0, 0.0, 0.0) for _ in range(H)])
    info = _info(fwd[None], _proprio(0, 0, 0), _proprio(2.0, 0, 0))
    # add a goal_emb/predicted_emb so the GoalMSE term is finite.
    # goal_emb (B, T, dim); predicted_emb (B, S, T-1, dim).
    info['goal_emb'] = torch.zeros(1, 1, 4)
    info['predicted_emb'] = torch.zeros(1, 1, 1, 4)
    out = obj(info)
    assert out.shape == (1, 1)
    assert torch.isfinite(out).all()


if __name__ == '__main__':
    test_known_forward_displacement()
    test_yaw_rotates_subsequent_xy()
    test_monotone_toward_goal()
    test_hybrid_factory_composition()
    print('ALL BASEPOSE COST TESTS PASSED')
