from einops import rearrange

from stable_worldmodel.wm.lewm import LeWM


class LeWM_FM(LeWM):
    """Flow-matching LeWM variant.

    Implements the same ``Dynamics`` surface as :class:`LeWM`
    (``encode``/``rollout``) but replaces the deterministic next-step
    prediction with the stochastic ``sample`` of a flow-matching-style
    predictor (:class:`FlowMatchingPredictor`, :class:`IMeanFlowPredictor`,
    :class:`DriftingPredictor` — see ``.module``). Training losses live on
    the predictors (``predictor.loss``); planning cost is composed
    externally via ``ShootingCostEvaluator(model, objective)``.

    Args:
        n_flow_steps: Euler integration steps used by ``predict`` at
            rollout time. Use 10 (default) for ``FlowMatchingPredictor``;
            one-step predictors (iMeanFlow, Drifting) should be run
            with 1.
        n_flow_samples: Default number of independent noise draws per
            action candidate in ``rollout``. When > 1, the draws are
            folded into the sample axis, so ``info['predicted_emb']``
            keeps the ``(B, S, T, dim)`` contract with an S that is
            ``n_candidates * n_flow_samples`` (sample-major, draw-minor
            ordering; recover draws with
            ``rearrange(pred, 'b (s k) t d -> b s k t d', k=k)``).
    """

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
        n_flow_steps: int = 10,
        n_flow_samples: int = 1,
        **kwargs,
    ):
        super().__init__(
            encoder=encoder,
            predictor=predictor,
            action_encoder=action_encoder,
            projector=projector,
            pred_proj=pred_proj,
            **kwargs,
        )
        self.n_flow_steps = int(n_flow_steps)
        self.n_flow_samples = int(n_flow_samples)

    def predict(self, emb, act_emb, n_flow_steps=None):
        """Predict future embedding block by integrating the flow.

        emb: (B, T, D)
        act_emb: (B, T, D)
        """
        n_steps = self.n_flow_steps
        if n_flow_steps is not None:
            n_steps = n_flow_steps

        preds = self.predictor.sample(emb, act_emb, n_steps=n_steps)
        # Mirror LeWM.predict: pred_proj acts per token, so fold the
        # time axis into the batch. Identity by default (no-op).
        preds = self.pred_proj(rearrange(preds, 'b t d -> (b t) d'))
        return rearrange(preds, '(b t) d -> b t d', b=emb.size(0))

    @staticmethod
    def _repeat_action_candidates(action_candidates, n_samples):
        """Interleave each candidate ``n_samples`` times along S.

        (B, S, T, A) -> (B, S * n_samples, T, A), sample-major.
        """
        expanded = action_candidates.unsqueeze(2).expand(
            *action_candidates.shape[:2],
            n_samples,
            *action_candidates.shape[2:],
        )
        return rearrange(expanded, 'b s k t a -> b (s k) t a')

    def rollout(
        self,
        info,
        action_sequence,
        history_size: int = None,
        n_samples: int = None,
    ):
        """Stochastic rollout; see :meth:`LeWM.rollout` for the contract.

        With ``n_samples`` (default ``self.n_flow_samples``) > 1, each
        action candidate is rolled out under that many independent noise
        draws by expanding the candidate axis, matching the batched
        ``predictor.sample_multi`` evaluation. ``info['predicted_emb']``
        stays ``(B, S, T, dim)``.
        """
        k = self.n_flow_samples if n_samples is None else int(n_samples)
        if k > 1:
            action_sequence = self._repeat_action_candidates(
                action_sequence, k
            )
            emb = info.get('emb')
            if emb is not None and emb.size(1) != action_sequence.size(1):
                # expand a cached (B, S, H, D) embedding to (B, S*k, H, D)
                info['emb'] = emb.repeat_interleave(k, dim=1)
        return super().rollout(info, action_sequence, history_size)


__all__ = ['LeWM_FM']
