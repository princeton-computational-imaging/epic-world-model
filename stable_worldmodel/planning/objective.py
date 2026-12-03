"""Pluggable planning objectives, decoupled from the world model.

An :class:`~stable_worldmodel.protocols.Objective` scores a populated
``info_dict`` (after the world model has rolled out candidate actions) and
returns a per-candidate cost tensor of shape ``(B, S)``. Objectives are plain,
composable objects: swapping or combining costs no longer requires subclassing
the world model. The ``Objective`` protocol itself lives in
:mod:`stable_worldmodel.protocols`; this module holds concrete objectives.
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from loguru import logger as logging

from stable_worldmodel.protocols import Objective


class GoalMSE(nn.Module):
    """Last-step MSE between predicted and goal embeddings.

    Reads ``predicted_emb`` ``(B, S, T-1, dim)`` and ``goal_emb``
    ``(B, T, dim)``; returns per-candidate cost ``(B, S)``.

    Behavior-preserving extraction of ``LeWM.criterion`` (reproduces it
    bit-for-bit), so an existing model migrates to the ``ShootingCostEvaluator`` seam
    without changing results.
    """

    def __init__(
        self, pred_key: str = 'predicted_emb', goal_key: str = 'goal_emb'
    ) -> None:
        super().__init__()
        self.pred_key = pred_key
        self.goal_key = goal_key

    def forward(self, info_dict: dict) -> torch.Tensor:
        pred_emb = info_dict[self.pred_key]
        goal_emb = info_dict[self.goal_key][:, None, -1:, :].expand_as(
            pred_emb
        )
        return F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction='none',
        ).sum(dim=tuple(range(2, pred_emb.ndim)))


class ControlPenalty(nn.Module):
    """L2 penalty on the action candidates themselves.

    Reads ``action_candidates`` (shape ``(B, S, H, action_dim)``) from the
    ``info_dict`` — the ``ShootingCostEvaluator`` stores them there before scoring —
    and returns a per-candidate cost ``(B, S)``. Demonstrates a cost the world
    model never had to know about.
    """

    def __init__(self, action_key: str = 'action_candidates') -> None:
        super().__init__()
        self.action_key = action_key

    def forward(self, info_dict: dict) -> torch.Tensor:
        actions = info_dict[self.action_key]
        return actions.pow(2).sum(dim=tuple(range(2, actions.ndim)))


class ExplorationCost(nn.Module):
    """Exploration-aware goal cost over K stochastic rollout draws.

    Behavior-preserving extraction of the dev-branch
    ``LeWM_FM._get_exploration_cost``: the per-draw final-step squared
    goal distance is averaged over the K noise draws, and a
    disagreement signal across the draws is subtracted with weight
    ``disagreement_weight``; each term is optionally per-batch z-score
    normalized over the candidate axis first.

    Reads ``predicted_emb`` of shape ``(B, S * n_samples, T, dim)`` —
    the sample-major/draw-minor fold produced by
    ``LeWM_FM.rollout(..., n_samples=k)`` — and ``goal_emb``
    ``(B, T, dim)``; returns a per-candidate cost ``(B, S)``.

    Args (defaults mirror dev's ``configure_exploration`` attributes):
        n_samples: Number of independent noise draws K folded into the
            sample axis (dev ``n_flow_samples``, default 1).
        disagreement_weight: Weight of the (normalized) disagreement
            bonus subtracted from the goal cost (default 0.0).
        disagreement_signal: ``'final_var'`` — mean (unbiased) variance
            of the final-step embedding across draws, finite only for
            ``n_samples >= 2`` — or ``'pairwise_dist'`` — mean pairwise
            L2 distance between the final-step draws.

            ``__init__`` raises a ``ValueError`` for ``'final_var'``
            with ``n_samples < 2`` when the disagreement is actually
            consumed (``disagreement_weight != 0`` or
            ``capture_analysis=True``), because the unbiased variance
            over a single draw is NaN and would poison the cost. With
            the shipped defaults (``disagreement_weight=0.0``,
            ``capture_analysis=False``) the disagreement is never
            computed and ``forward`` short-circuits to the goal cost,
            so ``ExplorationCost()`` is valid and finite as-is.
        normalize: ``'zscore'`` — per-batch z-score over candidates
            (dim 1, eps 1e-8) — or ``'none'``.
        pred_key: ``info_dict`` key of the folded rollout predictions.
        goal_key: ``info_dict`` key of the goal embedding.
        capture_analysis: When True, stash dev's latent-analysis dict
            (``final``, ``goal_cost_per_sample``, ``disagreement``,
            ``cost``, ``z_goal``, detached on CPU) on
            ``self._last_analysis`` after every forward, for harvesting
            by ``LatentAnalysisCallback`` (default False).
    """

    def __init__(
        self,
        n_samples: int = 1,
        disagreement_weight: float = 0.0,
        disagreement_signal: str = 'final_var',
        normalize: str = 'zscore',
        pred_key: str = 'predicted_emb',
        goal_key: str = 'goal_emb',
        capture_analysis: bool = False,
    ) -> None:
        super().__init__()
        if disagreement_signal not in ('final_var', 'pairwise_dist'):
            raise ValueError(
                f'Unknown disagreement signal: {disagreement_signal}'
            )
        if normalize not in ('zscore', 'none'):
            raise ValueError(f'Unknown exploration normalization: {normalize}')

        n_samples = int(n_samples)
        disagreement_weight = float(disagreement_weight)
        consumes_disagreement = disagreement_weight != 0.0 or capture_analysis
        if (
            disagreement_signal == 'final_var'
            and n_samples < 2
            and consumes_disagreement
        ):
            raise ValueError(
                "disagreement_signal='final_var' requires n_samples >= 2 "
                'when the disagreement is consumed (disagreement_weight '
                '!= 0 or capture_analysis=True): the unbiased variance '
                'over a single noise draw is NaN and would poison the '
                'cost. Increase n_samples or switch to '
                "disagreement_signal='pairwise_dist'."
            )
        if (
            disagreement_signal == 'pairwise_dist'
            and n_samples < 2
            and disagreement_weight != 0.0
        ):
            logging.warning(
                "ExplorationCost: disagreement_signal='pairwise_dist' "
                'with n_samples=1 is identically zero, so '
                f'disagreement_weight={disagreement_weight} has no '
                'effect; use n_samples >= 2 for a meaningful '
                'disagreement bonus.'
            )

        self.n_samples = n_samples
        self.disagreement_weight = disagreement_weight
        self.disagreement_signal = disagreement_signal
        self.normalize = normalize
        self.pred_key = pred_key
        self.goal_key = goal_key
        self.capture_analysis = bool(capture_analysis)
        self._last_analysis = None

    def _compute_disagreement(
        self, pred_samples: torch.Tensor
    ) -> torch.Tensor:
        """Disagreement across draws; ``(B, S, K, T, D) -> (B, S)``."""
        final = pred_samples[..., -1, :]

        if self.disagreement_signal == 'final_var':
            return final.var(dim=2).mean(dim=-1)
        # 'pairwise_dist' (validated in __init__)
        diffs = final.unsqueeze(3) - final.unsqueeze(2)
        return diffs.pow(2).sum(dim=-1).sqrt().mean(dim=(2, 3))

    def _normalize_cost_term(self, x: torch.Tensor) -> torch.Tensor:
        """Per-batch z-score over the candidate axis, or identity."""
        if self.normalize == 'zscore':
            return (x - x.mean(dim=1, keepdim=True)) / (
                x.std(dim=1, keepdim=True) + 1e-8
            )
        return x

    def forward(self, info_dict: dict) -> torch.Tensor:
        pred = info_dict[self.pred_key]  # (B, S*K, T, D)
        pred_samples = rearrange(
            pred, 'b (s k) t d -> b s k t d', k=self.n_samples
        )

        final = pred_samples[..., -1, :]  # (B, S, K, D)
        goal_final = info_dict[self.goal_key][:, None, None, -1, :]
        goal_cost_per_sample = (final - goal_final.detach()).pow(2).sum(dim=-1)
        # average over noise draws -> cost per action candidate
        goal_cost = goal_cost_per_sample.mean(dim=-1)
        goal_n = self._normalize_cost_term(goal_cost)

        # No disagreement consumer: the cost is the goal term alone.
        # Skip the disagreement compute entirely — 'final_var' over a
        # single draw is NaN and even `goal_n - 0.0 * NaN` is NaN.
        if self.disagreement_weight == 0.0 and not self.capture_analysis:
            return goal_n

        # disagreement across noise draws per action candidate
        disagreement = self._compute_disagreement(pred_samples)

        if self.disagreement_weight != 0.0:
            dis_n = self._normalize_cost_term(disagreement)
            cost = goal_n - self.disagreement_weight * dis_n
        else:
            # weight == 0: disagreement feeds only the capture stash
            # below and must never touch the returned cost.
            cost = goal_n

        if self.capture_analysis:
            # mirrors dev's LeWM_FM latent-analysis stash, key for key
            self._last_analysis = {
                'final': final.detach().cpu(),
                'goal_cost_per_sample': (goal_cost_per_sample.detach().cpu()),
                'disagreement': disagreement.detach().cpu(),
                'cost': cost.detach().cpu(),
                'z_goal': (
                    info_dict[self.goal_key][:, -1].detach().cpu().clone()
                ),
            }

        return cost


class BasePoseCost(nn.Module):
    """Predicted-base-pose distance to ``goal_proprio`` via dead-reckoning.

    A far-range directional term: the frozen-DINOv3
    ``GoalMSE`` latent saturates beyond ~1.5--2 m (no gradient pointing
    *toward* the goal base pose), so CEM is captured by yaw-spin
    view-matching. This cost supplies a smooth, monotone-to-goal signal at
    *all* ranges by kinematically integrating the planned base-velocity
    commands from the current base pose and scoring the predicted final base
    pose against the goal.

    Reads from the (already rolled-out) ``info_dict``:

    - ``action_candidates`` ``(B, S, H, A)`` -- the CEM candidate action
      sequences the ``ShootingCostEvaluator`` stashes there. ``A ==
      action_block * 3``: each horizon step packs ``action_block`` consecutive
      3-D base commands ``[base_x, base_y, base_yaw]`` in temporal order (the
      dataset's ``reshape(num_steps, -1)`` grouping).
    - ``proprio`` ``(B, S, T, 16)`` -- current robot state; base pose is
      ``[0:2]`` (xy) and ``[3:7]`` (scalar-last quaternion -> yaw).
    - ``goal_proprio`` ``(B, S, T, 16)`` -- same layout at the target pose.

    **All three arrive z-scored** (the eval pipeline fits a
    ``StandardScaler`` on ``action`` and ``proprio``, aliasing the latter onto
    ``goal_proprio``), so this cost un-normalizes them back to metric units
    with the scalers wired in via :meth:`set_scalers` before integrating --
    integration in z-scored space would distort the body-frame rotation. The
    scalers are set at eval time (they are not known at hydra-instantiation
    time); :meth:`forward` raises if they were never set.

    Kinematics (robosuite ``MobileBaseJointVelocityController``): the base
    command is a velocity in the robot's **current body frame**, so xy is
    rotated by the running heading and yaw integrates:

        X <- X + s_xy * (a_x cos(TH) - a_y sin(TH))
        Y <- Y + s_xy * (a_x sin(TH) + a_y cos(TH))
        TH <- TH + s_yaw * a_yaw

    ``s_xy`` / ``s_yaw`` are calibrated empirically against recorded demos
    (per-step yaw residual RMS 0.003 rad; whole-trajectory endpoint error
    ~0.45 m over 1--5 m paths). Commands are clamped to ``[-1, 1]`` to match
    what ``env.step`` actually executes.

    Returns per-candidate cost ``(B, S)``: ``xy_dist_m + yaw_weight *
    |angle_wrap(pred_yaw - goal_yaw)|``. The xy term is a *linear* metric
    distance (constant far-range gradient), not squared, so it keeps pulling
    at 3--5 m where the latent cost is flat.
    """

    def __init__(
        self,
        s_xy: float = 0.03202,
        s_yaw: float = 0.06206,
        yaw_weight: float = 0.5,
        action_block: int = 5,
        action_key: str = 'action_candidates',
        proprio_key: str = 'proprio',
        goal_proprio_key: str = 'goal_proprio',
    ) -> None:
        super().__init__()
        self.s_xy = float(s_xy)
        self.s_yaw = float(s_yaw)
        self.yaw_weight = float(yaw_weight)
        self.action_block = int(action_block)
        self.action_key = action_key
        self.proprio_key = proprio_key
        self.goal_proprio_key = goal_proprio_key
        # StandardScaler stats (mean/scale) for un-normalizing; set at eval
        # time via set_scalers (unknown at hydra-instantiation time).
        self._proprio_mean: torch.Tensor | None = None
        self._proprio_scale: torch.Tensor | None = None
        self._action_mean: torch.Tensor | None = None
        self._action_scale: torch.Tensor | None = None

    def set_scalers(self, proprio_scaler, action_scaler) -> None:
        """Wire in the fitted ``StandardScaler``s (``sklearn``) for un-norm.

        ``proprio_scaler`` spans the 16-D proprio layout; ``action_scaler``
        spans the 3-D base action ``[base_x, base_y, base_yaw]``.
        """
        self._proprio_mean = torch.as_tensor(
            proprio_scaler.mean_, dtype=torch.float32
        )
        self._proprio_scale = torch.as_tensor(
            proprio_scaler.scale_, dtype=torch.float32
        )
        self._action_mean = torch.as_tensor(
            action_scaler.mean_, dtype=torch.float32
        )
        self._action_scale = torch.as_tensor(
            action_scaler.scale_, dtype=torch.float32
        )

    @staticmethod
    def _yaw_from_quat_xyzw(quat: torch.Tensor) -> torch.Tensor:
        """Yaw (rotation about +z) from a scalar-last ``(x, y, z, w)`` quat."""
        x = quat[..., 0]
        y = quat[..., 1]
        z = quat[..., 2]
        w = quat[..., 3]
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    @staticmethod
    def _pose_now(t: torch.Tensor) -> torch.Tensor:
        """Take the current (last-history) step from ``(B, S, T, D)`` or pass
        ``(B, S, D)`` through."""
        return t[:, :, -1, :] if t.ndim == 4 else t

    def forward(self, info_dict: dict) -> torch.Tensor:
        if self._action_mean is None:
            raise RuntimeError(
                'BasePoseCost scalers are not set; call set_scalers('
                'proprio_scaler, action_scaler) before planning (the eval '
                'script wires the fitted StandardScalers in).'
            )
        actions = info_dict[self.action_key]  # (B, S, H, A) z-scored
        proprio = info_dict[self.proprio_key]  # (B, S, T, 16) z-scored
        goal = info_dict[self.goal_proprio_key]  # (B, S, T, 16) z-scored

        device, dtype = actions.device, actions.dtype
        a_mean = self._action_mean.to(device=device, dtype=dtype)
        a_scale = self._action_scale.to(device=device, dtype=dtype)
        p_mean = self._proprio_mean.to(device=device, dtype=dtype)
        p_scale = self._proprio_scale.to(device=device, dtype=dtype)

        B, S, H, A = actions.shape
        sub = A // self.action_block  # 3 (base x/y/yaw)
        # un-normalize -> raw velocity commands, temporal order, clamp like env
        raw = actions.reshape(B, S, H, self.action_block, sub)
        raw = raw * a_scale + a_mean
        raw = raw.clamp(-1.0, 1.0)
        raw = raw.reshape(B, S, H * self.action_block, sub)

        cur = self._pose_now(proprio) * p_scale + p_mean  # (B, S, 16)
        gl = self._pose_now(goal) * p_scale + p_mean  # (B, S, 16)

        X = cur[..., 0]
        Y = cur[..., 1]
        TH = self._yaw_from_quat_xyzw(cur[..., 3:7])
        gx, gy = gl[..., 0], gl[..., 1]
        g_yaw = self._yaw_from_quat_xyzw(gl[..., 3:7])

        # dead-reckon the base pose over the planned sub-steps (body frame)
        for t in range(raw.shape[2]):
            ax = raw[:, :, t, 0]
            ay = raw[:, :, t, 1]
            ayaw = raw[:, :, t, 2]
            cos_th, sin_th = torch.cos(TH), torch.sin(TH)
            X = X + self.s_xy * (ax * cos_th - ay * sin_th)
            Y = Y + self.s_xy * (ax * sin_th + ay * cos_th)
            TH = TH + self.s_yaw * ayaw

        xy_dist = torch.sqrt((X - gx) ** 2 + (Y - gy) ** 2 + 1e-8)
        dyaw = torch.atan2(torch.sin(TH - g_yaw), torch.cos(TH - g_yaw)).abs()
        return xy_dist + self.yaw_weight * dyaw  # (B, S)


def make_goal_mse_basepose(
    lambda_basepose: float = 3.0,
    s_xy: float = 0.03202,
    s_yaw: float = 0.06206,
    yaw_weight: float = 0.5,
    action_block: int = 5,
) -> 'WeightedSum':
    """Hybrid objective ``GoalMSE + lambda * BasePoseCost`` (diagnosis fix).

    Composes the existing latent ``GoalMSE`` (weight 1.0, handles terminal
    homing within ~1.5 m where it is strong) with a :class:`BasePoseCost`
    weighted by ``lambda_basepose`` (supplies the far-range direction the
    latent lacks). ``lambda_basepose`` is chosen so the two terms are the same
    order of magnitude at ~2 m: the frozen-DINOv3 meanpatch ``GoalMSE``
    plateaus at ~12.3 (far-bin mean, ``stats_pretrained.json``), and
    ``lambda * (base term at 2 m ~= 2.0 m) ~= plateau/2 ~= 6.15`` gives
    ``lambda ~= 3.0``. Beyond 2 m the latent is flat while the linear base
    term keeps a constant ``lambda`` per-metre gradient, so it dominates the
    *far-range* descent direction; inside ~1.5 m the steep latent gradient
    dominates terminal homing.

    The returned ``WeightedSum`` holds the ``BasePoseCost`` at
    ``objectives[1]``; the eval script calls its ``set_scalers`` after fitting
    the ``StandardScaler``s.
    """
    return WeightedSum(
        [
            (1.0, GoalMSE()),
            (
                float(lambda_basepose),
                BasePoseCost(
                    s_xy=s_xy,
                    s_yaw=s_yaw,
                    yaw_weight=yaw_weight,
                    action_block=action_block,
                ),
            ),
        ]
    )


class StepsToGoHead(nn.Module):
    """Learned temporal-distance head ``D(z_t, z_g) -> steps-to-go``.

    VIP / search-on-replay-buffer style distance: a small MLP maps a pair of
    (projector-space) DINOv3 latents to a *normalized* temporal distance in
    ``[0, 1]`` (``= min(steps, denom) / denom``). Trained on frame pairs from
    the same demo (label = future-minus-current control steps) plus cross-demo
    negatives labelled ``1.0`` (far / unreachable), so unlike the latent
    ``GoalMSE`` — which saturates beyond ~2 m and cannot separate a wrong
    kitchen from a far-but-correct-scene frame — this is monotone in
    true steps-to-go at *all* ranges and pushes cross-scene pairs to the ceiling.

    Feature: ``concat(z_t, z_g, z_t*z_g, |z_t - z_g|)`` on per-dim standardized
    latents (``feat_mean`` / ``feat_std`` buffers travel in the state_dict, so
    the eval-time head standardizes exactly as training did). Architecture
    ``4*dim -> 512 -> 256 -> 1`` + sigmoid.

    The head is *symmetric-agnostic*: it is trained with ``z_g`` as a later
    frame (goal), so at eval ``z_g`` is the goal latent and ``z_t`` a predicted
    rollout latent — both in the ar_dino3 projector space, the space the world
    model's ``predicted_emb`` / ``goal_emb`` live in.
    """

    def __init__(
        self,
        dim: int = 384,
        hidden: tuple[int, ...] = (512, 256),
        denom: float = 500.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.denom = float(denom)
        self.dropout = float(dropout)
        layers: list[nn.Module] = []
        in_dim = 4 * self.dim
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.GELU()]
            if self.dropout > 0.0:
                layers += [nn.Dropout(self.dropout)]
            in_dim = h
        layers += [nn.Linear(in_dim, 1)]
        self.net = nn.Sequential(*layers)
        self.register_buffer('feat_mean', torch.zeros(self.dim))
        self.register_buffer('feat_std', torch.ones(self.dim))

    def featurize(self, zt: torch.Tensor, zg: torch.Tensor) -> torch.Tensor:
        mean = self.feat_mean.to(dtype=zt.dtype)
        std = self.feat_std.to(dtype=zt.dtype)
        zt = (zt - mean) / std
        zg = (zg - mean) / std
        return torch.cat([zt, zg, zt * zg, (zt - zg).abs()], dim=-1)

    def forward(self, zt: torch.Tensor, zg: torch.Tensor) -> torch.Tensor:
        """Normalized steps-to-go in ``[0, 1]`` (broadcasts over leading dims)."""
        logit = self.net(self.featurize(zt, zg)).squeeze(-1)
        return torch.sigmoid(logit)

    def steps(self, zt: torch.Tensor, zg: torch.Tensor) -> torch.Tensor:
        """Un-normalized steps-to-go (``forward * denom``)."""
        return self.forward(zt, zg) * self.denom


def load_steps_to_go_head(head_dir: str) -> StepsToGoHead:
    """Build + load a :class:`StepsToGoHead` from ``head_dir`` (weights + cfg).

    ``head_dir`` holds ``weights.pt`` (state_dict, incl. standardization
    buffers) and ``config.json`` (``dim``, ``hidden``, ``denom``). Loading is
    fully offline / no-network.
    """
    d = Path(head_dir)
    cfg = json.loads((d / 'config.json').read_text())
    arch = cfg.get('architecture', cfg)
    head = StepsToGoHead(
        dim=int(arch.get('dim', 384)),
        hidden=tuple(arch.get('hidden', (512, 256))),
        denom=float(
            arch.get('denom', cfg.get('normalization', {}).get('denom', 500.0))
        ),
        dropout=float(arch.get('dropout', 0.0)),
    )
    state = torch.load(d / 'weights.pt', map_location='cpu')
    head.load_state_dict(state)
    head.eval()
    head.requires_grad_(False)
    return head


class StepsToGoCost(nn.Module):
    """Learned steps-to-go planning cost ``D(z_pred, z_goal)``.

    Scores the world model's predicted rollout latents against the goal latent
    with the trained :class:`StepsToGoHead`, returning per-candidate cost
    ``(B, S)`` = normalized steps-to-go (lower = closer to the goal in demo
    time). This is the far-range directional signal the frozen-DINOv3
    ``GoalMSE`` lacks (``CLOSED_LOOP_DIAGNOSIS.md``): temporal distance from the
    demos is monotone at *all* ranges, so CEM gets a descent direction toward
    the goal pose rather than being captured by yaw-spin view-matching.

    Reads ``predicted_emb`` ``(B, S, T, D)`` and ``goal_emb`` ``(B, T, D)``
    (both projector-space; the head was trained in that same space). The head
    is applied to a set of predicted timesteps and aggregated:

    - ``mean_last_half`` (default): mean over the last ``ceil(T/2)`` predicted
      steps — rewards candidates whose *whole tail* approaches the goal, not
      only the final frame, damping single-step overshoot.
    - ``final``: last predicted step only (GoalMSE-style).
    - ``min``: best (closest) step over the horizon.
    - ``mean``: mean over all predicted steps.

    ``H_skip`` drops the first ``H_skip`` timesteps (the encoded history frames
    the AR rollout carries in ``predicted_emb[:, :, :history]``) so only the
    genuinely predicted future is scored; defaults to 0 (aggregation windows
    already bias to the tail).
    """

    _AGG = ('mean_last_half', 'final', 'min', 'mean')

    def __init__(
        self,
        head_dir: str,
        aggregation: str = 'mean_last_half',
        H_skip: int = 0,
        pred_key: str = 'predicted_emb',
        goal_key: str = 'goal_emb',
    ) -> None:
        super().__init__()
        if aggregation not in self._AGG:
            raise ValueError(f'aggregation={aggregation!r} not in {self._AGG}')
        self.head = load_steps_to_go_head(head_dir)
        self.aggregation = aggregation
        self.H_skip = int(H_skip)
        self.pred_key = pred_key
        self.goal_key = goal_key

    def forward(self, info_dict: dict) -> torch.Tensor:
        pred = info_dict[self.pred_key]  # (B, S, T, D)
        goal = info_dict[self.goal_key]  # (B, T, D)
        goal_final = goal[:, None, -1, :]  # (B, 1, D)

        T = pred.shape[2]
        lo = min(self.H_skip, max(T - 1, 0))
        tail = list(range(lo, T))  # post-skip predicted timesteps
        if self.aggregation == 'final':
            idx = [T - 1]
        elif self.aggregation == 'mean_last_half':
            half = -(-len(tail) // 2)  # ceil(len/2)
            idx = tail[len(tail) - half :]
        else:  # 'min' / 'mean' over the (post-skip) horizon
            idx = tail
        if not idx:
            idx = [T - 1]

        zt = pred[:, :, idx, :]  # (B, S, K, D)
        zg = goal_final[:, :, None, :].expand_as(zt)  # (B, S, K, D)
        d = self.head(
            zt.to(dtype=self.head.feat_mean.dtype),
            zg.to(dtype=self.head.feat_mean.dtype),
        )  # (B, S, K)
        d = d.to(dtype=pred.dtype)

        if self.aggregation == 'min':
            return d.min(dim=-1).values
        return d.mean(dim=-1)


def make_steps_to_go_hybrid(
    head_dir: str,
    lambda_goal_mse: float = 1.0,
    lambda_steps: float = 1.0,
    aggregation: str = 'mean_last_half',
    H_skip: int = 0,
) -> 'WeightedSum':
    """Hybrid ``lambda_goal_mse * GoalMSE + lambda_steps * StepsToGoCost``.

    Optional composition: the latent ``GoalMSE`` keeps its sharp terminal-homing
    gradient (within-1 m rho 0.83) while :class:`StepsToGoCost` supplies the
    far-range temporal-distance direction. Note the two terms are on different
    scales — ``GoalMSE`` is a squared-L2 in projector space (far-bin plateau
    ~O(10)) while ``StepsToGoCost`` is in ``[0, 1]`` — so ``lambda_steps`` must
    be scaled up (or ``lambda_goal_mse`` down) to balance them; tune per eval.
    """
    return WeightedSum(
        [
            (float(lambda_goal_mse), GoalMSE()),
            (
                float(lambda_steps),
                StepsToGoCost(
                    head_dir=head_dir,
                    aggregation=aggregation,
                    H_skip=H_skip,
                ),
            ),
        ]
    )


class WeightedSum(nn.Module):
    """Linear combination of objectives: ``sum(w * term(info_dict))``.

    Lets us assemble multi-term costs (goal distance + control penalty +
    constraints) without touching the model or the solver.
    """

    def __init__(self, terms: list[tuple[float, Objective]]) -> None:
        super().__init__()
        if not terms:
            raise ValueError('WeightedSum requires at least one term')
        self.weights = [weight for weight, _ in terms]
        self.objectives = nn.ModuleList(term for _, term in terms)

    def forward(self, info_dict: dict) -> torch.Tensor:
        total = None
        for weight, term in zip(self.weights, self.objectives):
            value = weight * term(info_dict)
            total = value if total is None else total + value
        return total
