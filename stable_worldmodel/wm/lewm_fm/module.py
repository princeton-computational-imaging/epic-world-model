import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from stable_worldmodel.wm.lewm.module import ConditionalBlock, Transformer


def _math_sdpa_kernel():
    """Context manager forcing the math SDPA kernel.

    The flash and mem-efficient kernels of
    `F.scaled_dot_product_attention` do not register a forward-mode AD
    rule, so any `torch.func.jvp` through the transformer raises
    `NotImplementedError: Trying to use forward AD with
    _scaled_dot_product_flash_attention`. The math kernel does support
    forward AD (slower, but correct). Used by `IMeanFlowPredictor.loss`
    around the JVP only — non-JVP forwards still run on flash.

    Prefers the modern `torch.nn.attention.sdpa_kernel(SDPBackend.MATH)`
    API (torch >= 2.3) and falls back to
    `torch.backends.cuda.sdp_kernel(...)` otherwise.
    """
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(SDPBackend.MATH)
    except ImportError:
        return torch.backends.cuda.sdp_kernel(  # pyright: ignore[reportDeprecated]
            enable_flash=False,
            enable_mem_efficient=False,
            enable_math=True,
        )


class SinusoidalPosEmb(nn.Module):
    """Maps scalar t in [0, 1] to a sinusoidal embedding."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        """
        t: (B,)
        returns: (B, dim)
        """
        half_dim = self.dim // 2
        device = t.device
        dtype = t.dtype

        if half_dim < 1:
            raise ValueError('SinusoidalPosEmb requires dim >= 2')

        freq_exp = torch.arange(half_dim, device=device, dtype=dtype)
        freq_exp = freq_exp / max(half_dim - 1, 1)
        freqs = torch.exp(-math.log(10000) * freq_exp)

        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)

        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))

        return emb


class FlowMatchingPredictor(nn.Module):
    """Conditional flow matching predictor over future embedding blocks."""

    #: Default integration steps for ``sample``/``sample_multi`` when the
    #: caller passes ``n_steps=None``. One-step subclasses override this.
    default_n_steps = 10

    def __init__(
        self,
        *,
        num_frames,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(input_dim),
            nn.Linear(input_dim, 4 * input_dim),
            nn.SiLU(),
            nn.Linear(4 * input_dim, input_dim),
        )

        # forward concats [history, future] of length 2H, so allocate
        # 2*num_frames positional slots.
        self.pos_embedding = nn.Parameter(
            torch.randn(1, 2 * num_frames, input_dim) * 0.02
        )
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(
            input_dim,
            hidden_dim,
            input_dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            block_class=ConditionalBlock,
        )

    def _run(self, x_t, x_hist, c, cond_emb):
        """Shared transformer pass for all predictor variants.

        x_t: (B, H, D) future-block input (noise / interpolant).
        x_hist: (B, H, D) history embeddings.
        c: (B, H, D) action embeddings, one per history token.
        cond_emb: (B, H, D) extra conditioning token added to both
            halves (e.g. a time embedding); pass zeros for none.
        returns: (B, H, D)
        """
        h = x_t.size(1)
        if h > self.num_frames:
            raise ValueError(
                f'Input sequence length {h} exceeds configured num_frames '
                f'{self.num_frames}'
            )

        # Context must come first so x_t outputs can attend to it causally.
        x_seq = torch.cat([x_hist, x_t], dim=1)
        x_seq = x_seq + self.pos_embedding[:, : 2 * h]
        x_seq = self.dropout(x_seq)

        # Action conditions the history half only; the future half gets
        # the shared conditioning embedding alone.
        cond_ctx = c + cond_emb
        cond_fut = cond_emb
        cond = torch.cat([cond_ctx, cond_fut], dim=1)

        out = self.transformer(x_seq, cond)
        return out[:, h:]

    def forward(self, x_t, x_hist, c, t):
        """
        x_t: (B, H, D)
        x_hist: (B, H, D)
        c: (B, H, D)
        t: (B,)
        returns: (B, H, D)
        """
        b, h, d = x_t.shape
        t_tok = self.time_mlp(t).unsqueeze(1).expand(b, h, d)
        return self._run(x_t, x_hist, c, t_tok)

    def loss(self, x_hist, c, x_tgt):
        """
        x_hist: (B, H, D) embeddings of the observed frames
        c: (B, H, D) embeddings of the actions for the target frames
        x_tgt: (B, H, D) target embeddings for the future frames
        returns: scalar loss
        """
        # Sample random init for predicted frames
        x_0 = torch.randn_like(x_tgt)
        t = torch.rand(x_tgt.size(0), device=x_tgt.device, dtype=x_tgt.dtype)
        t_view = t.view(-1, 1, 1)

        x_t = (1.0 - t_view) * x_0 + t_view * x_tgt
        v_target = x_tgt - x_0

        v_pred = self.forward(x_t, x_hist, c, t)
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample(self, x_hist, c, n_steps=None):
        """
        Sample a single future embedding step prediction given context.
        x_hist: (B, H, D) embeddings of the observed frames
        c: (B, H, D) embeddings of the actions for the target frames
        n_steps: Number of flow matching steps; ``None`` resolves to
            ``self.default_n_steps``.
        returns: (B, H, D) predicted embeddings for the future frames
        """
        if n_steps is None:
            n_steps = self.default_n_steps
        if n_steps <= 0:
            raise ValueError('n_steps must be positive')

        # Create future observation!
        x_t = torch.randn_like(x_hist)
        dt = 1.0 / n_steps

        for step in range(n_steps):
            t = torch.full(
                (x_hist.size(0),),
                step * dt,
                device=x_hist.device,
                dtype=x_hist.dtype,
            )
            v = self.forward(x_t, x_hist, c, t)
            x_t = x_t + dt * v

        return x_t

    @torch.no_grad()
    def sample_multi(self, x_hist, c, n_samples: int, n_steps=None):
        """
        Draw n_samples stochastic predictions in one batched forward pass.

        x_hist: (B, H, D)
        c: (B, H, D)
        n_steps: forwarded to ``sample``; ``None`` resolves to
            ``self.default_n_steps``.
        returns: (B, n_samples, H, D)
        """
        if n_samples <= 0:
            raise ValueError('n_samples must be positive')

        b = x_hist.size(0)
        x_tiled = x_hist.repeat_interleave(n_samples, dim=0)
        c_tiled = c.repeat_interleave(n_samples, dim=0)
        z = self.sample(x_tiled, c_tiled, n_steps=n_steps)
        return rearrange(z, '(b k) h d -> b k h d', b=b, k=n_samples)


class IMeanFlowPredictor(FlowMatchingPredictor):
    """One-step predictor trained with the iMeanFlow / PixelMeanFlow
    objective.

    Network parameterizes the AVERAGE velocity ``u(z_t, r, t)`` over the
    interval ``[r, t]``. Trained via the MeanFlow identity

        v(z_t, t) = u(z_t, r, t) + (t - r) * du/dt,

    where ``du/dt = ∂_z u · v + ∂_t u`` is computed with a single
    forward-mode JVP. Improved-MeanFlow ("i" prefix) feeds the network's
    own predicted ``v`` (taken at ``r = t``) as the JVP tangent on z,
    avoiding the target leakage of the original MeanFlow loss.

    Convention for ``(t, r)`` follows the parent ``FlowMatchingPredictor``
    (``t = 0`` is pure noise, ``t = 1`` is data). Inference is one Euler
    step from t=0 to t=1: ``x_pred = x_0 + u(x_0, r=0, t=1)``.

    Paper: https://ar5iv.labs.arxiv.org/html/2512.02012 (iMeanFlow),
           https://ar5iv.labs.arxiv.org/html/2601.22158 (pMF).
    Official JAX: https://github.com/Lyy-iiis/imeanflow
    Official PyTorch (inference): https://github.com/Lyy-iiis/pMF/tree/torch
    """

    #: canonical 1-NFE iMeanFlow inference
    default_n_steps = 1

    def __init__(
        self,
        *,
        num_frames,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
        p_mean=-0.4,
        p_std=1.0,
        data_proportion=0.5,
        norm_p=1.0,
        norm_eps=0.01,
        aux_v_weight=1.0,
        use_adp_loss=True,
    ):
        super().__init__(
            num_frames=num_frames,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dim_head=dim_head,
            dropout=dropout,
            emb_dropout=emb_dropout,
        )
        # Auxiliary embedding for h = t - r. Mirrors the time_mlp arch
        # so r and (t-r) are conditioned on the same scale.
        self.h_mlp = nn.Sequential(
            SinusoidalPosEmb(input_dim),
            nn.Linear(input_dim, 4 * input_dim),
            nn.SiLU(),
            nn.Linear(4 * input_dim, input_dim),
        )

        self.p_mean = p_mean
        self.p_std = p_std
        if not 0.0 <= data_proportion <= 1.0:
            raise ValueError('data_proportion must be in [0, 1]')
        self.data_proportion = data_proportion
        self.norm_p = norm_p
        self.norm_eps = norm_eps
        self.aux_v_weight = aux_v_weight
        self.use_adp_loss = use_adp_loss

    def forward(self, x_t, x_hist, c, t, r):
        """
        x_t: (B, H, D) interpolated state z_t = (1-t)*x_0 + t*x_tgt.
        x_hist: (B, H, D) history embeddings.
        c: (B, H, D) action embeddings, one per history token.
        t: (B,) flow-matching time in [0, 1]; t=0 noise, t=1 data.
        r: (B,) flow-matching anchor time in [0, 1] with r <= t.
        returns: (B, H, D) predicted average velocity u(z_t, r, t).
        """
        b, h, d = x_t.shape
        t_emb = self.time_mlp(t)
        h_emb = self.h_mlp(t - r)
        cond_emb = (t_emb + h_emb).unsqueeze(1).expand(b, h, d)
        return self._run(x_t, x_hist, c, cond_emb)

    def _sample_t_r(self, b, device, dtype):
        """Sample (t, r) with r <= t. A `data_proportion` fraction of
        samples is forced to r=t (pure flow-matching regime, encourages
        the network to behave correctly in the instantaneous-velocity
        limit)."""
        u_t = torch.randn(b, device=device, dtype=dtype)
        u_r = torch.randn(b, device=device, dtype=dtype)
        t = torch.sigmoid(u_t * self.p_std + self.p_mean)
        r = torch.sigmoid(u_r * self.p_std + self.p_mean)
        t, r = torch.maximum(t, r), torch.minimum(t, r)

        if self.data_proportion > 0.0:
            n_fm = int(b * self.data_proportion)
            if n_fm > 0:
                fm_mask = torch.zeros(b, device=device, dtype=torch.bool)
                fm_mask[:n_fm] = True
                # randomize which samples land in the FM regime
                fm_mask = fm_mask[torch.randperm(b, device=device)]
                r = torch.where(fm_mask, t, r)
        return t, r

    def _adp_loss(self, sq_err):
        """Reduce ``sq_err`` (B, H, D) -> scalar.

        Default form (paper):
            ``per_sample = sq_err.flatten(1).sum(1)``
            ``loss = (per_sample / sg((per_sample + eps)^p)).mean()``
        This is bounded in [0, 1] for ``p=1`` and acts as a gradient-
        shaping reweighter: low-loss samples get gradient boost, high-
        loss samples get gradient damped. The displayed loss value is
        therefore *not* a magnitude readout — it asymptotes to 1 at
        init and decays toward 0 as the model converges, so
        encoder-collapse and convergence look identical on the curve.

        Setting ``self.use_adp_loss=False`` falls back to plain MSE
        (mean over all elements). Useful for diagnosis: if the loss
        reads non-zero with plain MSE but ~zero with adp, the issue is
        the adp reweighter; if both read zero, the issue is upstream
        (encoder collapse, JVP returning zeros, etc.).
        """
        if not self.use_adp_loss:
            return sq_err.mean()
        per_sample = sq_err.flatten(1).sum(dim=1)
        adp_wt = (per_sample + self.norm_eps) ** self.norm_p
        return (per_sample / adp_wt.detach()).mean()

    def loss(self, x_hist, c, x_tgt):
        """
        x_hist: (B, H, D) observed-frame embeddings.
        c: (B, H, D) action embeddings.
        x_tgt: (B, H, D) ground-truth future embeddings (data, t=1).
        returns: scalar loss.
        """
        from torch.func import jvp

        b = x_tgt.size(0)
        t, r = self._sample_t_r(b, x_tgt.device, x_tgt.dtype)
        t_view = t.view(-1, 1, 1)

        x_0 = torch.randn_like(x_tgt)
        z_t = (1.0 - t_view) * x_0 + t_view * x_tgt
        v_target = x_tgt - x_0  # FM velocity: noise -> data

        # Predicted instantaneous velocity (r=t collapses u to v).
        v_c = self.forward(z_t, x_hist, c, t, t)

        # JVP gives u(z_t, r, t) and du/dt = ∂_z u · v + ∂_t u in one
        # forward pass. Tangent on r is 0 (r is fixed); tangent on t is
        # 1 (unit time progression); tangent on z is the predicted
        # instantaneous velocity v_c (detached so the JVP doesn't leak
        # gradient back through the v branch).
        def u_fn(zt_, r_, t_):
            return self.forward(zt_, x_hist, c, t_, r_)

        primals = (z_t, r, t)
        tangents = (
            v_c.detach(),
            torch.zeros_like(r),
            torch.ones_like(t),
        )
        # The flash and mem-efficient SDPA backends raise
        # NotImplementedError under torch.func.jvp (no forward-AD rule
        # registered); fall back to the math kernel for the JVP only.
        with _math_sdpa_kernel():
            u, dudt = jvp(u_fn, primals, tangents)

        # Stop-grad on dudt yields the iMeanFlow loss; gradient flows
        # only through u and via z_t -> u.
        V = u + (t - r).view(-1, 1, 1) * dudt.detach()

        sq_u = (V - v_target) ** 2
        sq_v = (v_c - v_target) ** 2

        loss_u = self._adp_loss(sq_u)
        loss_v = self._adp_loss(sq_v)

        # Stash raw element-wise MSEs so the trainer can log them
        # alongside the (possibly adp-reweighted) headline loss. Useful
        # when use_adp_loss=True since `loss_u`/`loss_v` then asymptote
        # to ~1 and don't reflect convergence; the raw values do.
        self._last_loss_aux = {
            'imf_raw_u_loss': sq_u.mean().detach(),
            'imf_raw_v_loss': sq_v.mean().detach(),
        }

        return loss_u + self.aux_v_weight * loss_v

    @torch.no_grad()
    def sample(self, x_hist, c, n_steps=None):
        """Multi-step Euler from t=0 (noise) to t=1 (data). For
        ``n_steps=1`` (the default) this collapses to
        ``x_pred = x_0 + u(x_0, 0, 1)``, the canonical 1-NFE iMeanFlow
        inference. ``n_steps`` larger than 1 falls back to a uniform-grid
        Euler integrator over the average-velocity field.
        """
        if n_steps is None:
            n_steps = self.default_n_steps
        if n_steps <= 0:
            raise ValueError('n_steps must be positive')

        b = x_hist.size(0)
        device = x_hist.device
        dtype = x_hist.dtype

        x = torch.randn_like(x_hist)
        t_grid = torch.linspace(
            0.0, 1.0, n_steps + 1, device=device, dtype=dtype
        )
        for i in range(n_steps):
            r = t_grid[i].expand(b)
            t = t_grid[i + 1].expand(b)
            u = self.forward(x, x_hist, c, t, r)
            x = x + (t - r).view(-1, 1, 1) * u
        return x


class DriftingPredictor(FlowMatchingPredictor):
    """One-step predictor trained with a drift-field objective.

    Replaces the flow-matching objective with a kernel-based drift field
    V = (attraction toward real targets) + (repulsion from other generated
    samples). The stop-gradient loss ||pred - sg(pred + V)||^2 yields a
    -V * d(pred)/dtheta update, so pred moves in the drift direction.
    Inference is a single forward pass. Reference:
    https://ar5iv.labs.arxiv.org/html/2602.04770
    """

    #: one-step generation; ``sample`` ignores n_steps entirely
    default_n_steps = 1

    def __init__(
        self,
        *,
        num_frames,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
        taus=(0.02, 0.05, 0.2),
    ):
        super().__init__(
            num_frames=num_frames,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dim_head=dim_head,
            dropout=dropout,
            emb_dropout=emb_dropout,
        )
        # Drifting is one-step (no flow-matching time conditioning), so
        # the parent's time_mlp would never receive gradients. Drop it
        # so DDP's default unused-parameter check does not fire.
        del self.time_mlp
        self.taus = tuple(taus)

    def forward(self, x_t, x_hist, c):
        """
        x_t: (B, H, D) generator input (Gaussian noise).
        x_hist: (B, H, D) history embeddings.
        c: (B, H, D) action embeddings, one per history token.
        returns: (B, H, D) predicted future embeddings.
        """
        # Drifting is one-step and has no time conditioning, so the
        # shared conditioning embedding is zero: actions condition the
        # history half only, future tokens get a null conditioning.
        return self._run(x_t, x_hist, c, torch.zeros_like(c))

    @staticmethod
    def _drift_field(x, y_pos, taus):
        """Cross-weighted Sinkhorn-normalized drift field.

        Mirrors lambertae/drifting/drift_loss.py (paper Alg. 2 /
        Appendix A.1):
        - distances are scaled by their batch mean so kernel taus are
          dimensionless (Sec A.6),
        - affinity is the geometric mean of row- and column-softmax
          (Sinkhorn-like bidirectional normalization),
        - positives are weighted by the row-sum of negative affinities
          and vice versa (cross-weighting),
        - per-tau force is unit-normalized before summing across taus.

        Also returns a small diagnostics dict (d_mean and per-tau
        pre-normalization force norm) used to inform tau choice.
        """
        n_self = x.size(0)
        targets = torch.cat([x, y_pos], dim=0)

        d = torch.cdist(x, targets, p=2)
        self_mask = torch.zeros_like(d, dtype=torch.bool)
        self_mask[:, :n_self] = torch.eye(
            n_self, dtype=torch.bool, device=x.device
        )

        d_mean = d.mean()
        scale = d_mean.clamp_min(1e-3)
        d_normed = (d / scale).masked_fill(self_mask, 1e6)

        v = torch.zeros_like(x)
        diagnostics = {'drift_d_mean': d_mean.detach()}
        for tau in taus:
            logits = -d_normed / tau
            a_row = F.softmax(logits, dim=-1)
            a_col = F.softmax(logits, dim=-2)
            a = (a_row * a_col).clamp_min(1e-6).sqrt()

            a_neg, a_pos = a[:, :n_self], a[:, n_self:]
            sum_pos = a_pos.sum(-1, keepdim=True)
            sum_neg = a_neg.sum(-1, keepdim=True)
            coeff = torch.cat([-a_neg * sum_pos, a_pos * sum_neg], dim=-1)
            force = coeff @ targets - coeff.sum(-1, keepdim=True) * x

            force_norm = force.pow(2).mean().clamp_min(1e-8).sqrt()
            diagnostics[f'drift_force_norm_tau{tau:g}'] = force_norm.detach()
            v = v + force / force_norm
        return v, diagnostics

    def drift_loss(self, x_hist, c, x_tgt):
        """
        x_hist: (B, H, D) observed-frame embeddings.
        c: (B, H, D) action embeddings.
        x_tgt: (B, H, D) ground-truth future embeddings.
        returns: scalar loss.
        """
        x_0 = torch.randn_like(x_tgt)
        x_pred = self.forward(x_0, x_hist, c)

        # Each (batch, frame) pair becomes a sample in the kernel.
        x_pred = rearrange(x_pred, 'b h d -> (b h) d')
        y_pos = rearrange(x_tgt, 'b h d -> (b h) d')

        with torch.no_grad():
            v, drift_aux = self._drift_field(x_pred, y_pos, self.taus)
            x_drifted = x_pred + v

        # Stash kernel diagnostics so the training forward can merge
        # them into the wandb log dict (mirrors iMF's _last_loss_aux
        # flow).
        self._last_loss_aux = drift_aux

        return F.mse_loss(x_pred, x_drifted)

    def loss(self, x_hist, c, x_tgt):
        return self.drift_loss(x_hist, c, x_tgt)

    @torch.no_grad()
    def sample(self, x_hist, c, n_steps=None):
        """One-step generation; n_steps is accepted for API
        compatibility."""
        del n_steps
        x_0 = torch.randn_like(x_hist)
        return self.forward(x_0, x_hist, c)


__all__ = [
    'SinusoidalPosEmb',
    'FlowMatchingPredictor',
    'DriftingPredictor',
    'IMeanFlowPredictor',
]
