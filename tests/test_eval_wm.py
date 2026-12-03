"""Tests for the helper surface of ``scripts/plan/eval_wm.py``.

Covers the imagined-rollout decoder hook, the ``output.dir`` resolution,
``policy_overrides`` and objective scaler wiring. ``eval_wm.py`` is a
script, so it is loaded by path (its import-time ``MUJOCO_GL`` default
is undone afterwards).
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from sklearn.preprocessing import StandardScaler

from stable_worldmodel.wm.decoder import CLSTokenDecoder

EVAL_WM = Path(__file__).parents[1] / 'scripts' / 'plan' / 'eval_wm.py'


@pytest.fixture(scope='module')
def eval_wm():
    saved = os.environ.get('MUJOCO_GL')
    spec = importlib.util.spec_from_file_location('eval_wm', EVAL_WM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if saved is None:
        os.environ.pop('MUJOCO_GL', None)
    else:
        os.environ['MUJOCO_GL'] = saved
    return module


###########################
## Decoder replan hook   ##
###########################

EMB_DIM, T, IMG = 8, 3, 32


class FakePolicy:
    """Stands in for WorldModelPolicy.imagine with scripted draws."""

    def __init__(self, n_envs, costs, fail=None):
        self.costs = list(costs)  # one (B,) tensor per imagine call
        self.fail = fail
        self.episode_counts = np.zeros(n_envs, dtype=np.int64)
        self.calls = 0

    def imagine(self, info_dict, actions, latent_keys):
        if self.fail is not None:
            raise self.fail
        c = self.costs[self.calls % len(self.costs)]
        self.calls += 1
        # encode the draw id in the latent so ranking is observable
        lat = torch.full((len(c), T, EMB_DIM), float(self.calls))
        return lat, c


def _decoder():
    torch.manual_seed(0)
    return CLSTokenDecoder(
        embed_dim=EMB_DIM, img_size=IMG, base_channels=16
    ).eval()


def _read_frames(path):
    import imageio

    reader = imageio.get_reader(str(path))
    frames = [f for f in reader]
    reader.close()
    return np.stack(frames)


def test_rollout_decoder_writes_hstacked_mp4(eval_wm, tmp_path):
    decoder = _decoder()
    hook = eval_wm.ImaginedRolloutDecoder(
        decoder, tmp_path, n_samples=2, device='cpu'
    )
    policy = FakePolicy(
        n_envs=4,
        costs=[torch.tensor([5.0, 1.0]), torch.tensor([2.0, 3.0])],
    )
    actions = torch.zeros(2, 4, 2)
    hook(policy, [0, 3], {}, {'actions': actions})
    hook(policy, [0, 3], {}, {'actions': actions})

    for env in (0, 3):
        for k in (0, 1):
            assert (tmp_path / f'env_{env}' / f'replan_{k:04d}.mp4').exists()
    assert not (tmp_path / 'env_1').exists()
    assert hook.n_written == 4

    frames = _read_frames(tmp_path / 'env_0' / 'replan_0000.mp4')
    assert frames.shape[:3] == (T, IMG, 2 * IMG)


class _RecordingDecoder(torch.nn.Module):
    """Records decoder inputs; emits blank (n, T, 3, IMG, IMG) frames."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, z):
        self.inputs.append(z.clone())
        return torch.zeros(*z.shape[:2], 3, IMG, IMG)


def test_rollout_decoder_ranks_by_cost(eval_wm, tmp_path):
    decoder = _RecordingDecoder()
    hook = eval_wm.ImaginedRolloutDecoder(
        decoder, tmp_path, n_samples=3, device='cpu'
    )
    # draw ids 1, 2, 3; env 0 prefers draw 3, env 1 prefers draw 1
    policy = FakePolicy(
        n_envs=2,
        costs=[
            torch.tensor([5.0, 1.0]),
            torch.tensor([4.0, 2.0]),
            torch.tensor([3.0, 3.0]),
        ],
    )
    hook(policy, [0, 1], {}, {'actions': torch.zeros(2, 4, 2)})
    order = [z[:, 0, 0].tolist() for z in decoder.inputs]
    assert order == [[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]]
    assert decoder.inputs[0].shape == (3, T, EMB_DIM)


def test_rollout_decoder_per_episode_layout(eval_wm, tmp_path):
    hook = eval_wm.ImaginedRolloutDecoder(
        _decoder(), tmp_path, device='cpu', per_episode=True
    )
    policy = FakePolicy(n_envs=1, costs=[torch.tensor([0.0])])
    out = {'actions': torch.zeros(1, 4, 2)}
    hook(policy, [0], {}, out)
    policy.episode_counts[0] = 1
    hook(policy, [0], {}, out)
    hook(policy, [0], {}, out)
    base = tmp_path / 'env_0'
    assert (base / 'local_ep_000' / 'replan_0000.mp4').exists()
    assert (base / 'local_ep_001' / 'replan_0000.mp4').exists()
    assert (base / 'local_ep_001' / 'replan_0001.mp4').exists()


def test_rollout_decoder_disables_itself(eval_wm, tmp_path):
    hook = eval_wm.ImaginedRolloutDecoder(_decoder(), tmp_path, device='cpu')
    policy = FakePolicy(n_envs=1, costs=[], fail=KeyError('no latent'))
    hook(policy, [0], {}, {'actions': torch.zeros(1, 4, 2)})
    assert hook.disabled
    hook(policy, [0], {}, {'actions': torch.zeros(1, 4, 2)})
    assert hook.n_written == 0
    assert not any(tmp_path.iterdir())


def test_link_rollout_videos(eval_wm, tmp_path):
    (tmp_path / 'env_0.mp4').write_bytes(b'x')
    decoded = tmp_path / 'decoded'
    eval_wm.link_rollout_videos(decoded, tmp_path, n_envs=2)
    link = decoded / 'env_0' / 'rollout.mp4'
    assert link.is_symlink() and link.resolve() == tmp_path / 'env_0.mp4'
    assert not (decoded / 'env_1').exists()
    eval_wm.link_rollout_videos(decoded, tmp_path, n_envs=1)  # idempotent


def test_load_decoder_disabled_without_checkpoint(eval_wm):
    assert eval_wm.load_decoder(OmegaConf.create({})) is None
    cfg = OmegaConf.create({'decoder': {'checkpoint': None}})
    assert eval_wm.load_decoder(cfg) is None


###########################
## Config helpers        ##
###########################


def test_resolve_results_dir(eval_wm, tmp_path, monkeypatch):
    monkeypatch.setenv('STABLEWM_HOME', str(tmp_path))
    ckpts = tmp_path / 'checkpoints'

    cfg = OmegaConf.create({'policy': 'run/weights.pt', 'output': {}})
    assert eval_wm.resolve_results_dir(cfg) == ckpts / 'run'

    cfg.output.dir = 'dec_run'
    assert eval_wm.resolve_results_dir(cfg) == ckpts / 'dec_run'

    cfg.output.dir = str(tmp_path / 'abs_run')
    assert eval_wm.resolve_results_dir(cfg) == tmp_path / 'abs_run'

    cfg = OmegaConf.create({'policy': 'random', 'output': {}})
    assert eval_wm.resolve_results_dir(cfg) == EVAL_WM.parent

    cfg = OmegaConf.create(
        {'policy': 'random', 'output': {'results_dir': '/x'}}
    )
    with pytest.raises(ValueError, match='output.dir'):
        eval_wm.resolve_results_dir(cfg)


def test_policy_extra_args(eval_wm):
    assert eval_wm.policy_extra_args(OmegaConf.create({})) is None
    cfg = OmegaConf.create({'policy_overrides': {}})
    assert eval_wm.policy_extra_args(cfg) is None
    cfg = OmegaConf.create({'policy_overrides': {'n_flow_samples': 5}})
    assert eval_wm.policy_extra_args(cfg) == {'n_flow_samples': 5}
    # Nested overrides patch one leaf instead of replacing the sub-config.
    cfg = OmegaConf.create(
        {'policy_overrides': {'encoder': {'weights_path': '/w.pth'}}}
    )
    assert eval_wm.policy_extra_args(cfg) == {'encoder.weights_path': '/w.pth'}


class _ScaledTerm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scalers = None

    def set_scalers(self, proprio_scaler, action_scaler):
        self.scalers = (proprio_scaler, action_scaler)

    def forward(self, info):
        return info


def test_wire_objective_scalers(eval_wm):
    term = _ScaledTerm()
    objective = torch.nn.ModuleList([torch.nn.Identity(), term])
    process = {'proprio': StandardScaler(), 'action': StandardScaler()}
    assert eval_wm.wire_objective_scalers(objective, process) == 1
    assert term.scalers == (process['proprio'], process['action'])

    # plain objectives / callables are a no-op
    assert eval_wm.wire_objective_scalers(torch.nn.Identity(), {}) == 0
    assert eval_wm.wire_objective_scalers(lambda info: info, {}) == 0

    with pytest.raises(ValueError, match='proprio'):
        eval_wm.wire_objective_scalers(_ScaledTerm(), {'action': None})


def test_episode_col(eval_wm):
    class _DS:
        def __init__(self, cols, schema=()):
            self.column_names = cols
            self._schema_names = schema

    assert eval_wm.episode_col(_DS(['episode_idx', 'x'])) == 'episode_idx'
    assert eval_wm.episode_col(_DS(['x'], ['episode_idx'])) == 'episode_idx'
    assert eval_wm.episode_col(_DS(['ep_idx'])) == 'ep_idx'


###########################
## Cost evaluator choice ##
###########################


class _FakeStochasticModel:
    def __init__(self, n_flow_samples=1):
        self.n_flow_samples = n_flow_samples


def test_build_cost_evaluator_folds_exploration_draws(eval_wm):
    from stable_worldmodel.planning import (
        ExplorationCost,
        ExploringCostEvaluator,
    )

    objective = ExplorationCost(n_samples=5, disagreement_weight=0.5)
    cost = eval_wm.build_cost_evaluator(_FakeStochasticModel(), objective)
    assert isinstance(cost, ExploringCostEvaluator)
    assert cost.n_samples == 5
    assert cost.objective is objective


def test_build_cost_evaluator_keeps_plain_path(eval_wm):
    from stable_worldmodel.planning import (
        ExplorationCost,
        ExploringCostEvaluator,
        GoalMSE,
        ShootingCostEvaluator,
    )

    for model, objective in [
        (_FakeStochasticModel(), GoalMSE()),
        (_FakeStochasticModel(), ExplorationCost(n_samples=1)),
        # the model already folds the same number of draws itself
        (_FakeStochasticModel(5), ExplorationCost(n_samples=5)),
        (object(), GoalMSE()),
    ]:
        cost = eval_wm.build_cost_evaluator(model, objective)
        assert type(cost) is ShootingCostEvaluator
        assert not isinstance(cost, ExploringCostEvaluator)


def test_build_cost_evaluator_rejects_mismatched_draws(eval_wm):
    from stable_worldmodel.planning import ExplorationCost

    with pytest.raises(ValueError, match='n_flow_samples'):
        eval_wm.build_cost_evaluator(
            _FakeStochasticModel(3), ExplorationCost(n_samples=5)
        )
