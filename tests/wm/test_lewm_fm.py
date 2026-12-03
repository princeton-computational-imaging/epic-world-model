"""Tests for the flow-matching LeWM variant (``wm.lewm_fm``).

``LeWM_FM`` implements the same ``Dynamics`` surface as ``LeWM`` —
``encode``/``rollout`` populating ``emb``/``act_emb``/``predicted_emb``
— but integrates a stochastic flow-matching predictor at rollout time.
Planning cost is composed externally via
``ShootingCostEvaluator(model, GoalMSE())``; training losses live on the
predictors (``predictor.loss``), mirroring how the upstream training
script drives ``LeWM``.
"""

from types import SimpleNamespace

import pytest
import torch
from einops import rearrange
from torch import nn

from stable_worldmodel.planning import GoalMSE, ShootingCostEvaluator
from stable_worldmodel.protocols import Dynamics
from stable_worldmodel.wm.lewm_fm import (
    DriftingPredictor,
    FlowMatchingPredictor,
    IMeanFlowPredictor,
    LeWM_FM,
)

# tiny CEM-like dimensions
B, S, H, D, A = 2, 3, 2, 16, 2
T = 4  # action-plan horizon (H history steps + T - H future steps)
NUM_FRAMES = 4
IMG = (3, 8, 8)

PREDICTOR_CLASSES = [
    FlowMatchingPredictor,
    IMeanFlowPredictor,
    DriftingPredictor,
]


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


def _make_predictor(cls):
    return cls(
        num_frames=NUM_FRAMES,
        depth=1,
        heads=2,
        mlp_dim=32,
        input_dim=D,
        hidden_dim=D,
        dim_head=8,
    )


def _make_model(cls=FlowMatchingPredictor, **kwargs):
    torch.manual_seed(0)
    # one-step predictors run with a single Euler step
    n_flow_steps = 2 if cls is FlowMatchingPredictor else 1
    kwargs.setdefault('n_flow_steps', n_flow_steps)
    return LeWM_FM(
        encoder=TinyEncoder(),
        predictor=_make_predictor(cls),
        action_encoder=TinyActionEncoder(),
        **kwargs,
    )


def _make_rollout_info():
    """CEM-expanded info_dict mimicking what a solver passes down."""
    return {
        'pixels': torch.randn(B, S, H, *IMG),
        'goal': torch.randn(B, S, H, *IMG),
        'action': torch.randn(B, S, H, A),
    }


@pytest.mark.parametrize('cls', PREDICTOR_CLASSES)
def test_lewm_fm_satisfies_dynamics_protocol(cls):
    """LeWM_FM exposes encode/rollout, so a ShootingCostEvaluator can wrap it."""
    assert isinstance(_make_model(cls), Dynamics)


def test_lewm_fm_does_not_expose_planning_cost():
    """Cost lives in the ShootingCostEvaluator seam, not on the model."""
    model = _make_model()
    assert not hasattr(model, 'get_cost')
    assert not hasattr(model, 'criterion')


def test_encode_populates_emb_and_act_emb():
    model = _make_model()
    info = {
        'pixels': torch.randn(B, T, *IMG),
        'action': torch.randn(B, T, A),
    }
    info = model.encode(info)
    assert info['emb'].shape == (B, T, D)
    assert info['act_emb'].shape == (B, T, D)
    assert torch.isfinite(info['emb']).all()
    assert torch.isfinite(info['act_emb']).all()


@pytest.mark.parametrize('cls', PREDICTOR_CLASSES)
def test_rollout_predicted_emb_shape(cls):
    """rollout populates predicted_emb with the (B, S, T, dim) contract."""
    torch.manual_seed(0)
    model = _make_model(cls)
    info = _make_rollout_info()
    action_sequence = torch.randn(B, S, T, A)

    info = model.rollout(info, action_sequence)

    pred = info['predicted_emb']
    # H history frames + (T - H) predicted steps + 1 final prediction
    assert pred.shape == (B, S, T + 1, D)
    assert torch.isfinite(pred).all()


def test_rollout_multi_sample_folds_draws_into_sample_axis():
    """n_flow_samples > 1 keeps (B, S, T, dim) with S = candidates * draws."""
    torch.manual_seed(0)
    k = 2
    model = _make_model(FlowMatchingPredictor, n_flow_samples=k)
    info = _make_rollout_info()
    action_sequence = torch.randn(B, S, T, A)

    info = model.rollout(info, action_sequence)

    pred = info['predicted_emb']
    assert pred.shape == (B, S * k, T + 1, D)
    assert torch.isfinite(pred).all()


def test_rollout_n_samples_argument_overrides_default():
    torch.manual_seed(0)
    model = _make_model(FlowMatchingPredictor)  # n_flow_samples=1
    info = _make_rollout_info()
    action_sequence = torch.randn(B, S, T, A)

    info = model.rollout(info, action_sequence, n_samples=3)

    assert info['predicted_emb'].shape == (B, S * 3, T + 1, D)


@pytest.mark.parametrize('cls', PREDICTOR_CLASSES)
def test_predictor_sample_multi_shape(cls):
    torch.manual_seed(0)
    model = _make_model(cls)
    x_hist = torch.randn(B, H, D)
    c = torch.randn(B, H, D)

    z = model.predictor.sample_multi(x_hist, c, n_samples=4, n_steps=1)

    assert z.shape == (B, 4, H, D)
    assert torch.isfinite(z).all()


@pytest.mark.parametrize('cls', PREDICTOR_CLASSES)
def test_training_loss_is_finite_scalar(cls):
    """Mirror the training forward: encode a batch, predictor.loss on it."""
    torch.manual_seed(0)
    model = _make_model(cls)
    ctx_len, n_preds = H, T - H
    batch = {
        'pixels': torch.randn(B, T, *IMG),
        'action': torch.randn(B, T, A),
    }

    output = model.encode(batch)
    ctx_emb = output['emb'][:, :ctx_len]
    ctx_act = output['act_emb'][:, :ctx_len]
    tgt_emb = output['emb'][:, n_preds:]

    loss = model.predictor.loss(ctx_emb, ctx_act, tgt_emb)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    grads = [
        p.grad for p in model.predictor.parameters() if p.grad is not None
    ]
    assert grads, 'training loss must reach the predictor parameters'
    assert all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize('cls', PREDICTOR_CLASSES)
def test_predictor_forward_matches_manual_conditioning(cls):
    """Each forward = shared transformer pass with the variant's
    documented conditioning token (time / time + h / zeros)."""
    torch.manual_seed(0)
    m = _make_predictor(cls).eval()
    x_t = torch.randn(B, H, D)
    x_hist = torch.randn(B, H, D)
    c = torch.randn(B, H, D)
    t = torch.rand(B)
    r = t * 0.5

    with torch.no_grad():
        if cls is IMeanFlowPredictor:
            out = m(x_t, x_hist, c, t, r)
            tok = m.time_mlp(t) + m.h_mlp(t - r)
            cond_tok = tok.unsqueeze(1).expand(B, H, D)
        elif cls is DriftingPredictor:
            out = m(x_t, x_hist, c)
            cond_tok = torch.zeros_like(c)
        else:
            out = m(x_t, x_hist, c, t)
            cond_tok = m.time_mlp(t).unsqueeze(1).expand(B, H, D)

        x_seq = torch.cat([x_hist, x_t], dim=1)
        x_seq = x_seq + m.pos_embedding[:, : 2 * H]
        cond = torch.cat([c + cond_tok, cond_tok], dim=1)
        expected = m.transformer(x_seq, cond)[:, H:]

    assert torch.equal(out, expected)


def test_predict_applies_pred_proj():
    """A non-Identity pred_proj is applied to the sampled block."""
    torch.manual_seed(0)
    proj = nn.Linear(D, D)
    model = _make_model(FlowMatchingPredictor, pred_proj=proj)
    emb = torch.randn(B, H, D)
    act_emb = torch.randn(B, H, D)

    torch.manual_seed(1)
    raw = model.predictor.sample(emb, act_emb, n_steps=2)
    torch.manual_seed(1)
    out = model.predict(emb, act_emb)

    expected = proj(rearrange(raw, 'b t d -> (b t) d'))
    expected = rearrange(expected, '(b t) d -> b t d', b=B)
    assert torch.allclose(out, expected)
    assert not torch.allclose(out, raw)


class _Scale(nn.Module):
    """Parameter-free scaling projection for pred_proj tests."""

    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        return x * self.factor


def test_rollout_applies_pred_proj():
    """pred_proj reaches rollout: predicted frames scale, history
    frames (encoder output, not pred_proj) stay untouched."""
    model_id = _make_model(FlowMatchingPredictor)
    model_sc = _make_model(FlowMatchingPredictor, pred_proj=_Scale(2.0))

    torch.manual_seed(42)
    info_a = _make_rollout_info()
    action_sequence = torch.randn(B, S, T, A)
    info_b = {k: v.clone() for k, v in info_a.items()}

    torch.manual_seed(7)
    pred_id = model_id.rollout(info_a, action_sequence)['predicted_emb']
    torch.manual_seed(7)
    pred_sc = model_sc.rollout(info_b, action_sequence)['predicted_emb']

    # encoded history frames bypass pred_proj
    assert torch.equal(pred_sc[:, :, :H], pred_id[:, :, :H])
    # the first predicted frame is exactly the scaled prediction
    assert torch.allclose(pred_sc[:, :, H], 2.0 * pred_id[:, :, H])


def test_shooting_cost_evaluator_end_to_end():
    """ShootingCostEvaluator(LeWM_FM, GoalMSE) yields a (B, S) cost."""
    torch.manual_seed(0)
    model = _make_model(FlowMatchingPredictor)
    info_dict = _make_rollout_info()
    action_candidates = torch.randn(B, S, T, A)

    cost = ShootingCostEvaluator(model, GoalMSE()).get_cost(
        info_dict, action_candidates
    )

    assert cost.shape == (B, S)
    assert torch.isfinite(cost).all()
