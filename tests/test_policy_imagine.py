"""Tests for WorldModelPolicy replan hooks and imagined-rollout capture."""

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from gymnasium import spaces as gym_spaces

from stable_worldmodel.policy import PlanConfig, WorldModelPolicy

HORIZON, ACTION_DIM, EMB_DIM, HIST = 4, 2, 3, 1


class FakeCost(torch.nn.Module):
    """Costable stand-in: writes a deterministic ``predicted_emb``.

    ``predicted_emb[b, s, t] = sum(actions[b, s]) + t`` (broadcast over
    ``D``), optionally folded ``k`` times along the sample axis like
    ``LeWM_FM`` with ``n_flow_samples=k`` (draw ``j`` offset by ``100*j``).
    Cost is the per-candidate action sum.
    """

    def __init__(self, k=1, key='predicted_emb'):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.k = k
        self.key = key
        self.calls = []

    def get_cost(self, info_dict, action_candidates):
        self.calls.append(
            {
                k: v.shape
                for k, v in info_dict.items()
                if torch.is_tensor(v) or isinstance(v, np.ndarray)
            }
        )
        B, S, T, _ = action_candidates.shape
        base = action_candidates.sum(dim=(2, 3))  # (B, S)
        t = torch.arange(HIST + T, dtype=base.dtype)
        emb = base[..., None] + t  # (B, S, T')
        emb = emb[..., None].expand(B, S, HIST + T, EMB_DIM)
        if self.k > 1:
            draws = [emb + 100 * j for j in range(self.k)]
            emb = torch.stack(draws, dim=2).reshape(B, S * self.k, -1, EMB_DIM)
        info_dict[self.key] = emb
        return base


class CostSolver:
    """Minimal Solver exposing ``cost``; returns a fixed plan."""

    def __init__(self, cost, plan_value=1.0):
        self.cost = cost
        self.plan_value = plan_value

    def configure(self, *, action_space, n_envs, config):
        self._config = config
        self._action_space = action_space

    @property
    def action_dim(self):
        return self._action_space.shape[-1]

    @property
    def n_envs(self):
        return 1

    @property
    def horizon(self):
        return self._config.horizon

    def solve(self, info_dict, init_action=None):
        batch = len(next(iter(info_dict.values())))
        actions = torch.full(
            (batch, self._config.horizon, ACTION_DIM), self.plan_value
        )
        return {'actions': actions}

    def __call__(self, info_dict, init_action=None):
        return self.solve(info_dict, init_action)


def _make_policy(n_envs=2, cost=None, receding=1, **kwargs):
    solver = CostSolver(cost if cost is not None else FakeCost())
    config = PlanConfig(horizon=HORIZON, receding_horizon=receding)
    policy = WorldModelPolicy(solver=solver, config=config, **kwargs)
    env = MagicMock()
    env.num_envs = n_envs
    env.single_action_space = gym_spaces.Box(-1, 1, shape=(ACTION_DIM,))
    env.action_space = gym_spaces.Box(-1, 1, shape=(n_envs, ACTION_DIM))
    policy.set_env(env)
    return policy


def _info(n_envs=2):
    return {
        'proprio': np.arange(n_envs * HIST * 2, dtype=np.float32).reshape(
            n_envs, HIST, 2
        ),
        'step_idx': np.zeros((n_envs, HIST), dtype=np.int64),
    }


def test_replan_callbacks_receive_env_idx_and_outputs():
    seen = []
    policy = _make_policy(
        replan_callbacks=[lambda *a: seen.append(a)], receding=2
    )
    policy.get_action(_info())
    assert len(seen) == 1
    pol, env_idx, info, outputs = seen[0]
    assert pol is policy
    assert env_idx == [0, 1]
    assert info['proprio'].shape == (2, HIST, 2)
    assert outputs['actions'].shape == (2, HORIZON, ACTION_DIM)

    # second step consumes the buffered action: no replan, no callback
    policy.get_action(_info())
    assert len(seen) == 1


def test_replan_callbacks_only_for_replanning_envs():
    seen = []
    policy = _make_policy(receding=2)
    policy.replan_callbacks.append(lambda *a: seen.append(a[1]))
    policy.get_action(_info())
    policy.get_action(_info())  # both buffers now empty
    info = _info()
    info['_needs_flush'] = np.array([False, False])
    # env 1 flushed mid-plan -> only env 1 replans next step
    policy._action_buffer[0].append(torch.zeros(ACTION_DIM))
    policy.get_action(info)
    assert seen == [[0, 1], [1]]


def test_episode_counts_track_flushes():
    policy = _make_policy()
    np.testing.assert_array_equal(policy.episode_counts, [0, 0])
    info = _info()
    info['_needs_flush'] = np.array([False, True])
    policy.get_action(info)
    np.testing.assert_array_equal(policy.episode_counts, [0, 1])


def test_imagine_shapes_and_values():
    cost = FakeCost()
    policy = _make_policy(cost=cost)
    info = policy._prepare_info(_info())
    actions = torch.ones(2, HORIZON, ACTION_DIM)
    actions[1] *= 2
    latents, costs = policy.imagine(info, actions)

    assert latents.shape == (2, HIST + HORIZON, EMB_DIM)
    assert latents.dtype == torch.float32
    assert latents.device.type == 'cpu'
    torch.testing.assert_close(costs, torch.tensor([8.0, 16.0]))
    torch.testing.assert_close(
        latents[1, :, 0], 16.0 + torch.arange(HIST + HORIZON).float()
    )
    # info was expanded with a single candidate axis
    assert cost.calls[-1]['proprio'] == (2, 1, HIST, 2)
    assert cost.calls[-1]['step_idx'] == (2, 1, HIST)


def test_imagine_takes_first_folded_draw():
    policy = _make_policy(cost=FakeCost(k=3))
    info = policy._prepare_info(_info())
    latents, _ = policy.imagine(info, torch.zeros(2, HORIZON, ACTION_DIM))
    assert latents.shape == (2, HIST + HORIZON, EMB_DIM)
    torch.testing.assert_close(
        latents[0, :, 0], torch.arange(HIST + HORIZON).float()
    )


def test_imagine_patch_key():
    policy = _make_policy(cost=FakeCost(key='predicted_pixels_emb'))
    info = policy._prepare_info(_info())
    latents, _ = policy.imagine(info, torch.zeros(2, HORIZON, ACTION_DIM))
    assert latents.shape[0] == 2


def test_imagine_errors():
    policy = _make_policy(cost=FakeCost(key='something_else'))
    info = policy._prepare_info(_info())
    with pytest.raises(KeyError):
        policy.imagine(info, torch.zeros(2, HORIZON, ACTION_DIM))

    policy.solver.cost = None
    with pytest.raises(AttributeError):
        policy.imagine(info, torch.zeros(2, HORIZON, ACTION_DIM))


def test_imagine_hides_prejepa_init_cache():
    """A state-keyed init cache must not leak into the S=1 reroll."""
    cost = FakeCost()
    cost.model = torch.nn.Module()
    sentinel = {'emb': torch.zeros(2, 300, 1)}
    cost.model._init_cached_info = sentinel
    seen = []
    orig = cost.get_cost

    def spy(info_dict, action_candidates):
        seen.append(hasattr(cost.model, '_init_cached_info'))
        return orig(info_dict, action_candidates)

    cost.get_cost = spy
    policy = _make_policy(cost=cost)
    info = policy._prepare_info(_info())
    policy.imagine(info, torch.zeros(2, HORIZON, ACTION_DIM))
    assert seen == [False]
    assert cost.model._init_cached_info is sentinel


class _TinyDynamics(torch.nn.Module):
    """Minimal LeWM-like Dynamics: encode + rollout over real params."""

    def __init__(self, dim=EMB_DIM):
        super().__init__()
        self.proj = torch.nn.Linear(ACTION_DIM, dim)

    def encode(self, info):
        px = info['pixels'].flatten(start_dim=2).mean(dim=-1)  # (B, T)
        info['emb'] = px[..., None].expand(*px.shape, EMB_DIM).contiguous()
        return info

    def rollout(self, info, action_candidates):
        info['predicted_emb'] = self.proj(action_candidates)
        return info


def test_imagine_end_to_end_with_cem_and_goal_mse():
    """Replan hook -> imagine through the real planning stack."""
    from stable_worldmodel.planning import GoalMSE, ShootingCostEvaluator
    from stable_worldmodel.planning.solver.cem import CEMSolver

    torch.manual_seed(0)
    cost = ShootingCostEvaluator(_TinyDynamics(), GoalMSE())
    solver = CEMSolver(cost=cost, num_samples=16, n_steps=2, topk=4, seed=0)
    config = PlanConfig(horizon=HORIZON, receding_horizon=1)
    captured = []

    def hook(policy, env_idx, info, outputs):
        captured.append(policy.imagine(info, outputs['actions']))

    policy = WorldModelPolicy(
        solver=solver, config=config, replan_callbacks=[hook]
    )
    env = MagicMock()
    env.num_envs = 2
    env.single_action_space = gym_spaces.Box(-1, 1, shape=(ACTION_DIM,))
    env.action_space = gym_spaces.Box(-1, 1, shape=(2, ACTION_DIM))
    policy.set_env(env)

    info = {
        'pixels': torch.randn(2, HORIZON, 3, 4, 4),
        'goal': torch.randn(2, HORIZON, 3, 4, 4),
        'action': torch.zeros(2, HORIZON, ACTION_DIM),
    }
    action = policy.get_action(info)
    assert action.shape == (2, ACTION_DIM)
    assert len(captured) == 1
    latents, costs = captured[0]
    assert latents.shape == (2, HORIZON, EMB_DIM)
    assert costs.shape == (2,) and torch.isfinite(costs).all()
