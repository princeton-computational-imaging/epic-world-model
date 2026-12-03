"""Callbacks for CEM and iCEM solvers."""

from typing import Any

import torch
from loguru import logger as logging

from .common import Callback


class EliteCostRecorder(Callback):
    """Per-step elite cost stats (mean, min, max), per env."""

    def compute(self, **state: Any) -> dict[str, float | list[float]]:
        v: torch.Tensor = state['topk_vals'].detach()
        return {
            'mean': self._reduce(v.mean(dim=1)),
            'min': self._reduce(v.min(dim=1).values),
            'max': self._reduce(v.max(dim=1).values),
        }


class VarNormRecorder(Callback):
    """Per-step mean variance of the action distribution (per env)."""

    def compute(self, **state: Any) -> float | list[float]:
        var: torch.Tensor = state['var']
        per_env = var.detach().flatten(1).mean(dim=-1)
        return self._reduce(per_env)


class MeanShiftRecorder(Callback):
    """Per-step L2 distance between consecutive distribution means (per env)."""

    def compute(self, **state: Any) -> float | list[float] | None:
        prev_mean: torch.Tensor | None = state.get('prev_mean')
        if prev_mean is None:
            return None
        mean: torch.Tensor = state['mean']
        per_env = (mean - prev_mean).detach().flatten(1).norm(dim=-1)
        return self._reduce(per_env)


class EliteSpreadRecorder(Callback):
    """Per-step within-elite std (diversity of the top-k elites, per env)."""

    def compute(self, **state: Any) -> float | list[float]:
        topk_candidates: torch.Tensor = state['topk_candidates']
        per_env = topk_candidates.detach().std(dim=1).flatten(1).mean(dim=-1)
        return self._reduce(per_env)


class LatentAnalysisCallback(Callback):
    """Capture latent-space planning diagnostics for offline analysis.

    Ports the pre-migration ``dev``-branch latent-analysis capture into a
    solver-attached callback. On ``dev`` this was patched directly onto the
    solver (``CEMSolver._last_latent_analysis``, stashed on the final CEM
    iteration) and onto the world model (``LeWM_FM._latent_analysis_enabled``
    / ``LeWM_FM._last_latent_analysis``, stashed inside
    ``LeWM_FM._get_exploration_cost``). Neither the solver nor the world
    model carries any analysis state anymore; this callback owns it, reset
    on every ``solve()`` call via ``reset()``.

    Capture-key inventory vs. dev's stash
    --------------------------------------
    Reachable from this callback's per-iteration state (the ``**state``
    passed to ``cb(...)`` in ``CEMSolver.solve``), captured by default only
    on the final CEM iteration:

    - ``topk_inds``       -- indices of the elite/topk action candidates
                             (dev solver-level stash: ``topk_inds``)
    - ``costs``           -- full-population per-candidate cost
                             (dev solver-level stash: ``costs``; this is
                             also the same quantity as dev's objective-level
                             ``cost`` -- both are the total per-candidate
                             cost fed into topk selection)
    - ``topk_vals``       -- the elite candidates' costs
    - ``topk_candidates`` -- the elite/final action candidates themselves
    - ``mean``            -- updated CEM mean after this iteration's topk
                             update (dev solver-level stash: ``mean``)

    NOT reachable from this callback's scope -- these lived inside
    ``LeWM_FM._get_exploration_cost``, i.e. inside the objective/evaluator,
    and are never part of the state a ``CEMSolver`` callback is invoked
    with:

    - ``final``               -- predicted final embeddings per candidate
                                  (the "predicted embeddings" of the
                                  elite/final action candidates)
    - ``goal_cost_per_sample`` -- per-noise-sample goal cost
    - ``disagreement``         -- cross-sample disagreement/variance cost
    - ``z_goal``               -- encoded goal embedding

    Seam: if the ``cost`` object given to this callback (the same
    ``Costable``/evaluator passed to the solver) exposes a
    ``_last_analysis`` mapping, its entries are merged into the capture
    verbatim. When the evaluator itself publishes nothing, the callback
    falls back to ``self.cost.objective._last_analysis`` -- the stash an
    ``ExplorationCost(capture_analysis=True)`` wrapped in a plain
    ``ShootingCostEvaluator`` writes. This lets an evaluator (or its
    objective) publish exactly the objective-internal items above without
    this callback needing any knowledge of the objective's internal cost
    terms. The dependency is duck-typed via ``getattr(..., '_last_analysis',
    None)`` -- no hard coupling to any evaluator implementation, or
    requirement that one even be present. If a ``cost`` was wired but
    neither probe yields a stash, a warning is logged once per callback
    instance (typically the objective lacks ``capture_analysis=True``).

    Args:
        cost: The ``Costable`` passed to the solver, kept only so this
            callback can probe it for a ``_last_analysis`` seam. Optional;
            when omitted (or when it exposes no ``_last_analysis``), only
            the solver-reachable keys above are captured.
        final_only: When ``True`` (default, matching dev's semantics),
            only the final CEM iteration is captured. When ``False``, every
            iteration is captured, overwriting ``last_analysis`` each time
            (so after ``solve()`` completes it still reflects the last
            iteration processed).
        n_steps: Optional total iteration count (``CEMSolver.n_steps``),
            used only to detect the final iteration cheaply via
            ``step == n_steps - 1``. When omitted, this callback still
            ends up capturing only the final iteration's data (since
            ``last_analysis`` is overwritten every call and the final call
            is necessarily last), it just does the capture work on every
            iteration instead of skipping non-final ones.
    """

    def __init__(
        self,
        cost: Any = None,
        final_only: bool = True,
        n_steps: int | None = None,
    ) -> None:
        super().__init__()
        self.cost = cost
        self.final_only = final_only
        self.n_steps = n_steps
        self.last_analysis: dict[str, Any] | None = None
        self._warned_missing_seam = False

    def reset(self) -> None:
        super().reset()
        self.last_analysis = None

    def _is_captured_step(self, step: int) -> bool:
        if not self.final_only or self.n_steps is None:
            return True
        return step == self.n_steps - 1

    def compute(self, **state: Any) -> dict[str, Any] | None:
        step = state.get('step')
        if step is None or not self._is_captured_step(step):
            return None

        analysis: dict[str, Any] = {
            'topk_inds': state['topk_inds'].detach().cpu(),
            'costs': state['costs'].detach().cpu(),
            'topk_vals': state['topk_vals'].detach().cpu(),
            'topk_candidates': state['topk_candidates'].detach().cpu(),
            'mean': state['mean'].detach().cpu(),
        }

        seam = getattr(self.cost, '_last_analysis', None)
        if seam is None:
            # Fallback: a plain evaluator (e.g. ShootingCostEvaluator)
            # does not re-expose the stash its objective publishes.
            seam = getattr(
                getattr(self.cost, 'objective', None),
                '_last_analysis',
                None,
            )
        if (
            seam is None
            and self.cost is not None
            and not self._warned_missing_seam
        ):
            self._warned_missing_seam = True
            logging.warning(
                'LatentAnalysisCallback: cost '
                f'{type(self.cost).__name__} publishes no '
                '_last_analysis stash (neither itself nor via its '
                '.objective); objective-level capture keys (final, '
                'goal_cost_per_sample, disagreement, cost, z_goal) '
                'are unavailable. Construct the objective with '
                'capture_analysis=True to publish them.'
            )
        if isinstance(seam, dict):
            for k, v in seam.items():
                analysis[k] = v.detach().cpu() if torch.is_tensor(v) else v

        self.last_analysis = analysis
        return analysis
