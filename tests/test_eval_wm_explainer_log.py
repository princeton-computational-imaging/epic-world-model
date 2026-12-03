"""CPU tests for ``scripts/plan/eval_wm_explainer_log.py``.

Drives the logging hooks (solver callback, replan callback, step hook)
through a real CEM solve of a tiny ``LeWM_FM`` with an
``ExplorationCost`` objective, and checks the per-episode ``.npz`` keys,
shapes and dtypes. The env is faked; only ``policy.get_action`` is
exercised, exactly as ``World`` does.
"""

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces as gym_spaces
from torch import nn

from stable_worldmodel.planning import ExplorationCost, ShootingCostEvaluator
from stable_worldmodel.planning.solver import CEMSolver
from stable_worldmodel.policy import PlanConfig, WorldModelPolicy
from stable_worldmodel.wm.lewm_fm import FlowMatchingPredictor, LeWM_FM

PLAN_DIR = Path(__file__).parents[1] / 'scripts' / 'plan'
SCRIPT = PLAN_DIR / 'eval_wm_explainer_log.py'

N_ENVS, S, K, D, A = 2, 6, 3, 16, 2
H, T = 2, 4  # history frames, plan horizon
N_STEPS, TOPK = 4, 2
KEEP = (0, 1, 3)
IMG_RAW, IMG = 16, 8
BUDGET = 3


@pytest.fixture(scope='module')
def explainer():
    saved = os.environ.get('MUJOCO_GL')
    sys.path.insert(0, str(PLAN_DIR))
    try:
        spec = importlib.util.spec_from_file_location(
            'eval_wm_explainer_log', SCRIPT
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(PLAN_DIR))
        if saved is None:
            os.environ.pop('MUJOCO_GL', None)
        else:
            os.environ['MUJOCO_GL'] = saved
    return module


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3 * IMG * IMG, D)

    def forward(self, pixels, interpolate_pos_encoding=False):
        emb = self.proj(pixels.flatten(1))
        return SimpleNamespace(last_hidden_state=emb.unsqueeze(1))


class TinyActionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dim = A
        self.proj = nn.Linear(A, D)

    def forward(self, action):
        return self.proj(action.float())


def _model():
    torch.manual_seed(0)
    return LeWM_FM(
        encoder=TinyEncoder(),
        predictor=FlowMatchingPredictor(
            num_frames=4,
            depth=1,
            heads=2,
            mlp_dim=32,
            input_dim=D,
            hidden_dim=D,
            dim_head=8,
        ),
        action_encoder=TinyActionEncoder(),
        n_flow_steps=2,
        n_flow_samples=K,
    ).eval()


def _resize(x):
    x = x.float()[None] / 255.0
    return nn.functional.interpolate(x, size=(IMG, IMG))[0]


class FakeEnv:
    def __init__(self, i):
        self.unwrapped = SimpleNamespace(
            data=SimpleNamespace(qpos=np.array([i, 2.0 * i, 0.0])),
            cur_goal_xy=np.array([9.0, float(i)]),
            maze_map=[[1, 1], [1, 0]],
        )


def _infos(rng, terminated=None):
    infos = {
        'pixels': rng.integers(
            0, 255, (N_ENVS, H, IMG_RAW, IMG_RAW, 3), dtype=np.uint8
        ),
        'goal': rng.integers(
            0, 255, (N_ENVS, H, IMG_RAW, IMG_RAW, 3), dtype=np.uint8
        ),
        'action': rng.standard_normal((N_ENVS, H, A)).astype(np.float32),
    }
    if terminated is not None:
        infos['terminated'] = np.asarray(terminated, dtype=bool)
    return infos


def _build(explainer, receding=2):
    model = _model()
    objective = ExplorationCost(
        n_samples=K, disagreement_weight=0.5, capture_analysis=True
    )
    cost = ShootingCostEvaluator(model, objective)
    solver = CEMSolver(
        cost=cost,
        num_samples=S,
        n_steps=N_STEPS,
        topk=TOPK,
        batch_size=1,  # chunked solve: exercises chunk concatenation
    )
    cb = explainer.ExplainerCallback(objective, keep_iters=KEEP)
    solver.callbacks.append(cb)
    log = explainer.ReplanLog(cb, objective, N_STEPS)
    policy = WorldModelPolicy(
        solver=solver,
        config=PlanConfig(horizon=T, receding_horizon=receding, history_len=H),
        transform={'pixels': _resize, 'goal': _resize},
        replan_callbacks=[log],
    )
    env = MagicMock()
    env.num_envs = N_ENVS
    env.single_action_space = gym_spaces.Box(-1, 1, shape=(A,))
    env.action_space = gym.vector.utils.batch_space(
        gym_spaces.Box(-1.0, 1.0, (A,), np.float32), N_ENVS
    )
    policy.set_env(env)

    world = SimpleNamespace(
        num_envs=N_ENVS,
        envs=SimpleNamespace(envs=[FakeEnv(i) for i in range(N_ENVS)]),
        terminateds=np.zeros(N_ENVS, dtype=bool),
        infos=None,
    )
    rec = explainer.StepRecorder(world, policy, model, BUDGET)
    explainer.install_step_hook(policy, rec, log)
    return policy, world, rec, log


def _drive(policy, world, steps, terminated_at=None):
    rng = np.random.default_rng(0)
    for t in range(steps):
        term = terminated_at(t) if terminated_at else None
        world.infos = _infos(rng, term)
        policy.get_action(world.infos)
    world.infos = _infos(rng)  # observation after the last step


def test_npz_keys_shapes_dtypes(explainer):
    torch.manual_seed(0)
    policy, world, rec, log = _build(explainer)
    _drive(policy, world, BUDGET)
    rec.finish()

    # receding_horizon=2 over 3 steps -> replans at steps 0 and 2
    assert [r['step'] for r in log.replans] == [0, 2]
    assert rec.t == BUDGET

    for e in range(N_ENVS):
        arrs = explainer.episode_arrays(e, rec, log)

        assert arrs['frames'].shape == (BUDGET + 1, IMG_RAW, IMG_RAW, 3)
        assert arrs['frames'].dtype == np.uint8
        assert arrs['xy'].shape == (BUDGET + 1, 2)
        np.testing.assert_allclose(arrs['xy'][0], [e, 2 * e])
        assert arrs['z_t'].shape == (BUDGET + 1, D)
        assert arrs['z_t'].dtype == np.float32
        assert np.isfinite(arrs['z_t']).all()
        assert arrs['success'].shape == (BUDGET + 1,)
        assert arrs['success'].dtype == bool
        np.testing.assert_allclose(arrs['goal_xy'], [9.0, e])
        assert arrs['goal_img'].shape == (IMG_RAW, IMG_RAW, 3)
        assert arrs['goal_img'].dtype == np.uint8
        assert arrs['replan_steps'].tolist() == [0, 2]

        for r in range(2):
            p = f'r{r}_'
            exp = {
                'z_goal': ((D,), np.float32),
                'plan_mean': ((T, A), np.float32),
                'plan_var': ((T, A), np.float32),
                'exec_pred': ((1, K, T + 1, D), np.float16),
                'goal_cost': ((N_STEPS, S, K), np.float32),
                'disagreement': ((N_STEPS, S), np.float32),
                'cost': ((N_STEPS, S), np.float32),
                'final': ((len(KEEP), S, K, D), np.float16),
                'actions': ((len(KEEP), S, T, A), np.float32),
            }
            for key, (shape, dtype) in exp.items():
                a = arrs[p + key]
                assert a.shape == shape, (key, a.shape)
                assert a.dtype == dtype, (key, a.dtype)
                assert np.isfinite(a).all(), key
            # z-scored goal term minus weighted z-scored disagreement:
            # both terms are zero-mean over the candidate axis
            np.testing.assert_allclose(
                arrs[p + 'cost'].mean(axis=1), 0.0, atol=1e-4
            )
        # iteration 0 samples around the zero mean; candidate 0 is the mean
        np.testing.assert_allclose(arrs['r0_actions'][0, 0], 0.0)

    # the key set matches the documented layout
    base = {
        'frames',
        'xy',
        'z_t',
        'success',
        'goal_xy',
        'goal_img',
        'replan_steps',
    }
    per_replan = {
        'z_goal',
        'plan_mean',
        'plan_var',
        'exec_pred',
        'goal_cost',
        'disagreement',
        'cost',
        'final',
        'actions',
    }
    expected = base | {f'r{r}_{k}' for r in range(2) for k in per_replan}
    assert set(explainer.episode_arrays(0, rec, log)) == expected


def test_envs_that_do_not_replan_get_nan_rows(explainer):
    torch.manual_seed(0)
    policy, world, rec, log = _build(explainer, receding=1)
    # env 1 is terminated from step 1 on: only env 0 replans there
    _drive(
        policy,
        world,
        2,
        terminated_at=lambda t: [False, t >= 1],
    )
    assert log.replans[1]['rows'] == {0: 0}
    assert log.replans[1]['goal_cost'].shape[0] == 1

    dead = explainer.episode_arrays(1, rec, log)
    alive = explainer.episode_arrays(0, rec, log)
    assert dead['r1_goal_cost'].shape == alive['r1_goal_cost'].shape
    assert np.isnan(dead['r1_goal_cost']).all()
    assert np.isfinite(alive['r1_goal_cost']).all()
    assert np.isfinite(dead['r0_goal_cost']).all()


def test_keep_iters_clipped_to_n_steps(explainer):
    cb = explainer.ExplainerCallback(
        ExplorationCost(n_samples=K, capture_analysis=True)
    )
    assert cb.keep_iters == explainer.KEEP_ITERS


def test_hydra_config_composes_and_instantiates(explainer):
    """The documented launch overrides compose on this branch."""
    import hydra
    from hydra.utils import instantiate
    from omegaconf import open_dict

    with hydra.initialize_config_dir(
        config_dir=str(PLAN_DIR / 'config'), version_base=None
    ):
        cfg = hydra.compose(
            config_name='visual_pointmaze_giant',
            overrides=[
                '+experiment=visual_pointmaze_giant_imf_explore',
                'policy=some/ckpt.pt',
                'objective.disagreement_weight=0.4',
                '+policy_overrides.n_flow_samples=5',
                '+policy_overrides.n_flow_steps=2',
                '+output.dir=method_explainer_pointmaze_giant_imf',
                '+explainer_log.run_name=r1',
            ],
        )
    assert cfg.explainer_log.run_name == 'r1'
    assert cfg.objective.n_samples == 5
    with open_dict(cfg):
        cfg.objective.capture_analysis = True
    objective = instantiate(cfg.objective)
    assert objective.capture_analysis and objective.n_samples == 5
