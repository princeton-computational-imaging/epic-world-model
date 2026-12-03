"""Reference-value tests for the exploration planning cost.

The dev branch's ``LeWM_FM`` owned an exploration-aware planning cost
(``_get_exploration_cost``): K stochastic rollout draws per candidate,
per-draw final-step goal cost averaged over draws, minus a weighted
disagreement bonus, each term optionally per-batch z-score normalized.
That cost now lives in the composable planning layer as
``ExplorationCost`` (objective) driven by ``ExploringCostEvaluator``
(rolls out with ``model.rollout(..., n_samples=k)``).

``_reference_exploration_cost`` below is a literal transcription of the
dev members (``_encode_goal`` + ``_sample_candidate_rollouts`` +
``_compute_disagreement`` + ``_normalize_cost_term`` +
``_get_exploration_cost`` from
``git show origin/dev:stable_worldmodel/wm/lewm_fm/lewm.py``), adapted
only for the rollout call: the S*K fold now lives inside
``LeWM_FM.rollout(n_samples=k)``, which returns ``predicted_emb`` of
shape ``(B, S*K, T, D)`` (sample-major, draw-minor). Seeding torch
identically before the component and the reference makes the stochastic
flow sampling consume the same noise, so the outputs must match
bit-for-bit.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from einops import rearrange
from torch import nn

from stable_worldmodel.planning import (
    ExplorationCost,
    ExploringCostEvaluator,
    ShootingCostEvaluator,
)
from stable_worldmodel.wm.lewm_fm import FlowMatchingPredictor, LeWM_FM

# tiny CEM-like dimensions (mirrors tests/wm/test_lewm_fm.py)
B, S, H, D, A = 2, 3, 2, 16, 2
T = 4  # action-plan horizon (H history steps + T - H future steps)
K = 3  # noise draws per candidate
NUM_FRAMES = 4
IMG = (3, 8, 8)
SEED = 1234

YAML_PATH = (
    Path(__file__).resolve().parents[2]
    / 'scripts'
    / 'plan'
    / 'config'
    / 'objective'
    / 'exploration.yaml'
)


class TinyEncoder(nn.Module):
    """ViT-like stub returning an object with ``last_hidden_state``."""

    def __init__(self, dim=D):
        super().__init__()
        self.proj = nn.Linear(IMG[0] * IMG[1] * IMG[2], dim)

    def forward(self, pixels, interpolate_pos_encoding=False):
        emb = self.proj(pixels.flatten(1))
        # (B*T, 1, D): index 0 plays the role of the CLS token
        return SimpleNamespace(last_hidden_state=emb.unsqueeze(1))


class TinyActionEncoder(nn.Module):
    def __init__(self, action_dim=A, dim=D):
        super().__init__()
        self.input_dim = action_dim
        self.proj = nn.Linear(action_dim, dim)

    def forward(self, action):
        return self.proj(action.float())


def _make_model(**kwargs):
    torch.manual_seed(0)
    return LeWM_FM(
        encoder=TinyEncoder(),
        predictor=FlowMatchingPredictor(
            num_frames=NUM_FRAMES,
            depth=1,
            heads=2,
            mlp_dim=32,
            input_dim=D,
            hidden_dim=D,
            dim_head=8,
        ),
        action_encoder=TinyActionEncoder(),
        n_flow_steps=2,
        **kwargs,
    )


def _make_inputs():
    """Fixed CEM-expanded info_dict + action candidates."""
    torch.manual_seed(7)
    info = {
        'pixels': torch.randn(B, S, H, *IMG),
        'goal': torch.randn(B, S, H, *IMG),
        'action': torch.randn(B, S, H, A),
    }
    action_candidates = torch.randn(B, S, T, A)
    return info, action_candidates


def _clone(info):
    return {
        k: (v.clone() if torch.is_tensor(v) else v) for k, v in info.items()
    }


# ---------------------------------------------------------------------------
# Reference: literal transcription of dev's LeWM_FM exploration members
# ---------------------------------------------------------------------------


def _reference_exploration_cost(
    model,
    info_dict,
    action_candidates,
    n_samples,
    disagreement_weight,
    disagreement_signal,
    normalize,
):
    """Dev ``_get_exploration_cost``, transcribed verbatim.

    Only the rollout call is adapted: dev's
    ``_sample_candidate_rollouts`` expanded the candidates itself and
    called ``rollout``; on this branch the identical S*K fold lives in
    ``LeWM_FM.rollout(n_samples=k)``.
    """
    # -- dev _encode_goal
    goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
    goal['pixels'] = goal['goal']
    for k in info_dict:
        if k.startswith('goal_'):
            goal[k[len('goal_') :]] = goal.pop(k)
    goal.pop('action')
    goal = model.encode(goal)
    info_dict['goal_emb'] = goal['emb']

    # -- dev _sample_candidate_rollouts (fold now inside rollout)
    rollout_info = model.rollout(
        info_dict, action_candidates, n_samples=n_samples
    )
    pred = rollout_info['predicted_emb']
    pred_samples = rearrange(pred, 'b (s k) t d -> b s k t d', k=n_samples)

    final = pred_samples[..., -1, :]
    goal_final = info_dict['goal_emb'][:, None, None, -1, :]
    goal_cost_per_sample = (final - goal_final.detach()).pow(2).sum(dim=-1)
    # average over all noise samples -> cost per action candidate
    goal_cost = goal_cost_per_sample.mean(dim=-1)

    # -- dev _compute_disagreement
    if disagreement_signal == 'final_var':
        disagreement = final.var(dim=2).mean(dim=-1)
    elif disagreement_signal == 'pairwise_dist':
        diffs = final.unsqueeze(3) - final.unsqueeze(2)
        disagreement = diffs.pow(2).sum(dim=-1).sqrt().mean(dim=(2, 3))
    else:
        raise ValueError(f'Unknown disagreement signal: {disagreement_signal}')

    # -- dev _normalize_cost_term
    def _normalize_cost_term(x):
        if normalize == 'zscore':
            return (x - x.mean(dim=1, keepdim=True)) / (
                x.std(dim=1, keepdim=True) + 1e-8
            )
        if normalize == 'none':
            return x
        raise ValueError(f'Unknown exploration normalization: {normalize}')

    goal_n = _normalize_cost_term(goal_cost)
    dis_n = _normalize_cost_term(disagreement)
    return goal_n - disagreement_weight * dis_n


# ---------------------------------------------------------------------------
# Parity against the dev reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('disagreement_signal', ['final_var', 'pairwise_dist'])
@pytest.mark.parametrize('normalize', ['zscore', 'none'])
def test_matches_dev_reference(disagreement_signal, normalize):
    """ExploringCostEvaluator == dev _get_exploration_cost, bit-for-bit."""
    model = _make_model()
    info, ac = _make_inputs()
    weight = 0.7

    evaluator = ExploringCostEvaluator(
        model,
        n_samples=K,
        disagreement_weight=weight,
        disagreement_signal=disagreement_signal,
        normalize=normalize,
    )
    torch.manual_seed(SEED)
    cost = evaluator.get_cost(_clone(info), ac)

    torch.manual_seed(SEED)
    reference = _reference_exploration_cost(
        model,
        _clone(info),
        ac,
        n_samples=K,
        disagreement_weight=weight,
        disagreement_signal=disagreement_signal,
        normalize=normalize,
    )

    assert cost.shape == (B, S)
    assert torch.isfinite(cost).all()
    assert torch.allclose(cost, reference)


def test_weight_zero_reduces_to_mean_goal_cost():
    """weight=0 (normalize off) is the plain per-K-mean goal cost."""
    model = _make_model()
    info, ac = _make_inputs()

    evaluator = ExploringCostEvaluator(
        model,
        n_samples=K,
        disagreement_weight=0.0,
        disagreement_signal='pairwise_dist',
        normalize='none',
    )
    torch.manual_seed(SEED)
    cost = evaluator.get_cost(_clone(info), ac)

    # expected: mean-over-K of the final-step squared goal distance
    torch.manual_seed(SEED)
    info_ref = _clone(info)
    goal = {k: v[:, 0] for k, v in info_ref.items() if torch.is_tensor(v)}
    goal['pixels'] = goal['goal']
    goal.pop('action')
    info_ref['goal_emb'] = model.encode(goal)['emb']
    rollout_info = model.rollout(info_ref, ac, n_samples=K)
    pred_samples = rearrange(
        rollout_info['predicted_emb'], 'b (s k) t d -> b s k t d', k=K
    )
    final = pred_samples[..., -1, :]
    goal_final = info_ref['goal_emb'][:, None, None, -1, :]
    expected = (final - goal_final).pow(2).sum(dim=-1).mean(dim=-1)

    assert torch.allclose(cost, expected)


def test_objective_through_plain_shooting_evaluator():
    """ExplorationCost also composes with the stock ShootingCostEvaluator.

    When the model's own ``n_flow_samples`` carries the K fold (the
    ``eval_wm.py`` hydra path: ``ShootingCostEvaluator(model,
    instantiate(cfg.objective))``), the plain evaluator produces the
    same cost as ``ExploringCostEvaluator``.
    """
    info, ac = _make_inputs()
    objective = ExplorationCost(
        n_samples=K,
        disagreement_weight=0.5,
        disagreement_signal='pairwise_dist',
        normalize='zscore',
    )

    torch.manual_seed(SEED)
    via_model_default = ShootingCostEvaluator(
        _make_model(n_flow_samples=K), objective
    ).get_cost(_clone(info), ac)

    torch.manual_seed(SEED)
    via_exploring = ExploringCostEvaluator(
        _make_model(),
        n_samples=K,
        disagreement_weight=0.5,
        disagreement_signal='pairwise_dist',
        normalize='zscore',
    ).get_cost(_clone(info), ac)

    assert torch.allclose(via_model_default, via_exploring)


# ---------------------------------------------------------------------------
# Defaults, validation, hydra config
# ---------------------------------------------------------------------------


def test_defaults_match_dev_configure_exploration():
    """Defaults mirror dev's LeWM_FM.__init__ exploration attributes."""
    objective = ExplorationCost()
    assert objective.n_samples == 1  # dev _n_flow_samples
    assert objective.disagreement_weight == 0.0
    assert objective.disagreement_signal == 'final_var'
    assert objective.normalize == 'zscore'

    evaluator = ExploringCostEvaluator(_make_model())
    assert evaluator.n_samples == 1
    assert isinstance(evaluator.objective, ExplorationCost)
    assert evaluator.objective.disagreement_weight == 0.0
    assert evaluator.objective.disagreement_signal == 'final_var'
    assert evaluator.objective.normalize == 'zscore'


def test_invalid_options_raise():
    with pytest.raises(ValueError, match='disagreement signal'):
        ExplorationCost(disagreement_signal='entropy')
    with pytest.raises(ValueError, match='normalization'):
        ExplorationCost(normalize='minmax')


def test_default_construction_cost_is_finite():
    """ExplorationCost() defaults never go NaN (final_var over K=1).

    With disagreement_weight=0 and capture_analysis=False the forward
    short-circuits to the goal cost, so the single-draw variance (NaN)
    is never computed.
    """
    objective = ExplorationCost()
    torch.manual_seed(0)
    info = {
        'predicted_emb': torch.randn(B, S, T, D),  # K = 1 fold
        'goal_emb': torch.randn(B, T, D),
    }
    cost = objective(info)
    assert cost.shape == (B, S)
    assert torch.isfinite(cost).all()


def test_final_var_single_draw_raises_when_consumed():
    """final_var + n_samples=1 is rejected when disagreement is used."""
    with pytest.raises(ValueError, match='n_samples >= 2'):
        ExplorationCost(disagreement_weight=0.5)
    with pytest.raises(ValueError, match='n_samples >= 2'):
        ExplorationCost(capture_analysis=True)
    # not consumed (weight 0, no capture): valid, cost short-circuits
    ExplorationCost()
    # consumed but K >= 2: valid
    ExplorationCost(n_samples=2, disagreement_weight=0.5)
    ExplorationCost(n_samples=2, capture_analysis=True)


def test_capture_analysis_weight_zero_cost_is_finite():
    """weight=0 + capture: disagreement feeds the stash, not the cost."""
    objective = ExplorationCost(
        disagreement_signal='pairwise_dist', capture_analysis=True
    )
    torch.manual_seed(0)
    info = {
        'predicted_emb': torch.randn(B, S, T, D),  # K = 1 fold
        'goal_emb': torch.randn(B, T, D),
    }
    cost = objective(info)
    assert torch.isfinite(cost).all()
    stash = objective._last_analysis
    assert stash is not None
    # single draw -> pairwise distance is identically zero in the stash
    assert torch.all(stash['disagreement'] == 0)
    assert torch.allclose(stash['cost'], cost.detach().cpu())


def test_evaluator_n_samples_mismatch_raises():
    """Explicit evaluator/objective n_samples disagreement is an error."""
    objective = ExplorationCost(n_samples=K)
    with pytest.raises(ValueError, match='disagrees'):
        ExploringCostEvaluator(
            _make_model(), n_samples=K + 1, objective=objective
        )


def test_evaluator_derives_n_samples_from_objective():
    """Unset evaluator n_samples is taken from the objective's fold."""
    evaluator = ExploringCostEvaluator(
        _make_model(), objective=ExplorationCost(n_samples=K)
    )
    assert evaluator.n_samples == K


def test_hydra_config_instantiates():
    """The objective yaml resolves to an ExplorationCost with dev defaults."""
    hydra_utils = pytest.importorskip('hydra.utils')
    omegaconf = pytest.importorskip('omegaconf')

    cfg = omegaconf.OmegaConf.load(YAML_PATH)
    objective = hydra_utils.instantiate(cfg)

    assert isinstance(objective, ExplorationCost)
    assert objective.n_samples == 1
    assert objective.disagreement_weight == 0.0
    assert objective.disagreement_signal == 'final_var'
    assert objective.normalize == 'zscore'


def test_capture_analysis_publishes_dev_stash():
    """capture_analysis=True mirrors dev's latent-analysis dict."""
    model = _make_model()
    info, cands = _make_inputs()

    evaluator = ExploringCostEvaluator(
        model,
        n_samples=K,
        disagreement_weight=0.5,
        capture_analysis=True,
    )
    assert evaluator._last_analysis is None

    torch.manual_seed(1234)
    cost = evaluator.get_cost(_clone(info), cands)

    stash = evaluator._last_analysis
    assert stash is not None
    assert set(stash) == {
        'final',
        'goal_cost_per_sample',
        'disagreement',
        'cost',
        'z_goal',
    }
    assert stash['final'].shape == (B, S, K, D)
    assert stash['goal_cost_per_sample'].shape == (B, S, K)
    assert stash['disagreement'].shape == (B, S)
    assert stash['cost'].shape == (B, S)
    for value in stash.values():
        assert value.device.type == 'cpu'
        assert not value.requires_grad
    assert torch.allclose(stash['cost'], cost.detach().cpu())


def test_latent_analysis_callback_harvests_evaluator():
    """End-to-end: CEMSolver + ExploringCostEvaluator + callback."""
    from stable_worldmodel.planning.solver import CEMSolver
    from stable_worldmodel.planning.solver.callbacks import (
        LatentAnalysisCallback,
    )
    from stable_worldmodel.policy import PlanConfig

    import gymnasium as gym
    import numpy as np

    model = _make_model()
    evaluator = ExploringCostEvaluator(
        model, n_samples=K, capture_analysis=True
    )

    n_steps = 2
    callback = LatentAnalysisCallback(cost=evaluator, n_steps=n_steps)
    solver = CEMSolver(
        cost=evaluator,
        num_samples=S,
        n_steps=n_steps,
        topk=2,
        batch_size=B,
        callbacks=[callback],
    )
    solver.configure(
        action_space=gym.vector.utils.batch_space(
            gym.spaces.Box(-1.0, 1.0, (A,), np.float32), B
        ),
        n_envs=B,
        config=PlanConfig(horizon=T, receding_horizon=T, history_len=H),
    )

    torch.manual_seed(1234)
    info, _ = _make_inputs()
    # solve() expects un-expanded (B, H, ...) inputs; it folds in its
    # own num_samples candidate axis (unlike get_cost, which takes the
    # already-expanded info of _make_inputs)
    unexpanded = {k: v[:, 0] for k, v in info.items()}
    solver.solve(unexpanded)

    analysis = callback.last_analysis
    assert analysis is not None
    # solver-level captures
    assert 'costs' in analysis
    # evaluator seam harvested
    for key in (
        'final',
        'goal_cost_per_sample',
        'disagreement',
        'cost',
        'z_goal',
    ):
        assert key in analysis, key


def test_latent_analysis_callback_harvests_plain_shooting_evaluator():
    """The objective-seam fallback reaches ExplorationCost's stash.

    The ``eval_wm.py`` hydra path wraps the objective in a plain
    ``ShootingCostEvaluator``, which does not re-expose the stash its
    objective publishes; the callback must fall back to
    ``cost.objective._last_analysis``.
    """
    from stable_worldmodel.planning.solver import CEMSolver
    from stable_worldmodel.planning.solver.callbacks import (
        LatentAnalysisCallback,
    )
    from stable_worldmodel.policy import PlanConfig

    import gymnasium as gym
    import numpy as np

    objective = ExplorationCost(
        n_samples=K, disagreement_weight=0.5, capture_analysis=True
    )
    evaluator = ShootingCostEvaluator(_make_model(n_flow_samples=K), objective)
    assert getattr(evaluator, '_last_analysis', None) is None

    n_steps = 2
    callback = LatentAnalysisCallback(cost=evaluator, n_steps=n_steps)
    solver = CEMSolver(
        cost=evaluator,
        num_samples=S,
        n_steps=n_steps,
        topk=2,
        batch_size=B,
        callbacks=[callback],
    )
    solver.configure(
        action_space=gym.vector.utils.batch_space(
            gym.spaces.Box(-1.0, 1.0, (A,), np.float32), B
        ),
        n_envs=B,
        config=PlanConfig(horizon=T, receding_horizon=T, history_len=H),
    )

    torch.manual_seed(1234)
    info, _ = _make_inputs()
    unexpanded = {k: v[:, 0] for k, v in info.items()}
    solver.solve(unexpanded)

    analysis = callback.last_analysis
    assert analysis is not None
    for key in (
        'final',
        'goal_cost_per_sample',
        'disagreement',
        'cost',
        'z_goal',
    ):
        assert key in analysis, key
