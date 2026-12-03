"""Compose a world model with a pluggable objective into a ``Costable``.

``ShootingCostEvaluator`` is the *single-shooting* cost strategy: it rolls the
dynamics out over the full action sequence in one shot, then scores the
resulting trajectory. It splits the world model's monolithic ``get_cost`` into
its three concerns — goal **encode**, dynamics **rollout**, and the
**objective** — letting the objective be swapped freely. Because it exposes
``criterion`` and ``get_cost``, the unmodified solvers consume it exactly like
a world model. The ``Dynamics`` and ``Objective`` protocols it composes live in
:mod:`stable_worldmodel.protocols`.


"""

from collections.abc import Callable

import torch

from stable_worldmodel.planning.objective import ExplorationCost
from stable_worldmodel.protocols import Dynamics, Objective


def default_goal_encode(model: Dynamics, info_dict: dict) -> torch.Tensor:
    """Encode the goal embedding from an ``info_dict``.

    Behavior-preserving extraction of the goal-encoding branch in
    ``LeWM.get_cost``. Override via ``ShootingCostEvaluator(encode_goal=...)`` for
    models that construct their goal differently.
    """
    assert 'goal' in info_dict, 'goal not in info_dict'

    goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
    goal['pixels'] = goal['goal']

    for k in info_dict:
        if k.startswith('goal_'):
            goal[k[len('goal_') :]] = goal.pop(k)

    goal.pop('action')
    goal = model.encode(goal)
    return goal['emb']


class ShootingCostEvaluator(torch.nn.Module):
    """Single-shooting adapter that makes ``(model, objective)`` a ``Costable``.

    Subclasses ``torch.nn.Module`` and registers the world model as a submodule,
    so ``parameters()`` reaches the real model and solvers (CEM/GD) infer the
    candidate dtype from it instead of falling back to float32.

    The actor warm-start tail-fill — a solver calling ``model.get_action`` for
    ``Actionable`` models such as tdmpc2 — is not forwarded through the wrapper;
    it is moot for the ``LeWM``-style models this targets. Add ``get_action``
    delegation if an ``Actionable`` model is ever wrapped.

    Args:
        model: World model providing ``encode``/``rollout`` (the ``Dynamics``
            surface). Registered as a submodule so ``parameters()`` reaches it.
        objective: The cost to apply to the rolled-out ``info_dict``.
        constraints: Optional ``Objective`` terms reused as constraints, each
            returning ``(B, S)`` under the ``LagrangianSolver`` convention
            that a term is satisfied when ``<= 0``. When given,
            ``get_constraints`` is exposed and stacks them into ``(B, S, C)``;
            otherwise the attribute is absent, so a solver probing for it sees
            no constraints.
        encode_goal: Optional ``fn(model, info_dict) -> goal_emb`` to override
            the default goal encoding. Set to ``None`` on the call to skip goal
            encoding entirely (e.g. when the caller pre-populates ``goal_emb``).
    """

    def __init__(
        self,
        model: Dynamics,
        objective: Objective,
        constraints: list[Objective] | None = None,
        encode_goal: Callable[[Dynamics, dict], torch.Tensor]
        | None = default_goal_encode,
    ) -> None:
        super().__init__()
        self.model = model
        self.objective = objective
        self.constraints = constraints
        self.encode_goal = encode_goal
        if constraints:
            self.get_constraints = self._get_constraints

    def _rollout(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> dict:
        """Encode goal (if needed) and roll out candidates into ``info_dict``.

        Shared by ``get_cost`` and ``get_constraints``: the solver calls those
        on separate ``info_dict`` copies, so each must encode + roll out itself.
        """
        if self.encode_goal is not None and 'goal_emb' not in info_dict:
            info_dict['goal_emb'] = self.encode_goal(self.model, info_dict)

        info_dict = self.model.rollout(info_dict, action_candidates)
        info_dict['action_candidates'] = action_candidates
        return info_dict

    def criterion(
        self,
        info_dict: dict,
        action_candidates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score an already-rolled-out ``info_dict`` with the objective."""
        if action_candidates is not None:
            info_dict['action_candidates'] = action_candidates
        return self.objective(info_dict)

    def get_cost(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        """Encode goal (if needed), roll out candidates, then score them."""
        info_dict = self._rollout(info_dict, action_candidates)
        return self.objective(info_dict)

    def _get_constraints(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        """Roll out candidates and stack constraint terms into ``(B, S, C)``.

        Bound to ``get_constraints`` in ``__init__`` only when constraints are
        configured. Follows the ``LagrangianSolver`` contract: ``g_i <= 0``
        means constraint ``i`` is satisfied.
        """
        info_dict = self._rollout(info_dict, action_candidates)
        return torch.stack(
            [term(info_dict) for term in self.constraints], dim=-1
        )


class ExploringCostEvaluator(ShootingCostEvaluator):
    """Shooting evaluator that scores K stochastic rollout draws.

    Exploration-aware variant of :class:`ShootingCostEvaluator` for
    stochastic models such as ``LeWM_FM``: each candidate is rolled out
    under ``n_samples`` independent noise draws via
    ``model.rollout(..., n_samples=k)`` — the S*K fold dev's
    ``LeWM_FM._sample_candidate_rollouts`` performed inline — and the
    folded ``(B, S * k, T, dim)`` trajectories are scored with an
    :class:`~stable_worldmodel.planning.objective.ExplorationCost`
    (goal-cost mean over draws minus weighted disagreement).

    Args:
        model: Stochastic world model whose ``rollout`` accepts an
            ``n_samples`` keyword (e.g. ``LeWM_FM``).
        n_samples: Independent noise draws per candidate (default
            1). Leave unset (``None``) to derive it from ``objective``
            when one is given; when both are set explicitly they must
            agree, otherwise ``__init__`` raises a ``ValueError``.
        disagreement_weight: Weight of the disagreement bonus (default 0.0).
        disagreement_signal: ``'final_var'`` (default) or
            ``'pairwise_dist'``.
        normalize: ``'zscore'`` (default) or ``'none'``.
        objective: Optional override; when given, the exploration
            arguments above are ignored except for ``n_samples``, which
            still controls the rollout fold. It is derived from the
            objective's ``n_samples`` when left unset, and validated
            against it (``ValueError`` on mismatch) when set — the
            evaluator folds K draws into the sample axis and the
            objective unfolds the same K, so they must agree.
        capture_analysis: Forwarded to the built :class:`ExplorationCost`
            (ignored when ``objective`` is given); the objective's
            ``_last_analysis`` stash is re-exposed on this evaluator so
            ``LatentAnalysisCallback`` can harvest it from the solver's
            ``cost`` object.
        constraints, encode_goal: As in :class:`ShootingCostEvaluator`.
    """

    def __init__(
        self,
        model: Dynamics,
        n_samples: int | None = None,
        disagreement_weight: float = 0.0,
        disagreement_signal: str = 'final_var',
        normalize: str = 'zscore',
        objective: Objective | None = None,
        capture_analysis: bool = False,
        constraints: list[Objective] | None = None,
        encode_goal: Callable[[Dynamics, dict], torch.Tensor]
        | None = default_goal_encode,
    ) -> None:
        if objective is None:
            objective = ExplorationCost(
                n_samples=1 if n_samples is None else n_samples,
                disagreement_weight=disagreement_weight,
                disagreement_signal=disagreement_signal,
                normalize=normalize,
                capture_analysis=capture_analysis,
            )

        obj_n_samples = getattr(objective, 'n_samples', None)
        if n_samples is None:
            n_samples = 1 if obj_n_samples is None else obj_n_samples
        elif obj_n_samples is not None and int(obj_n_samples) != int(
            n_samples
        ):
            raise ValueError(
                f'ExploringCostEvaluator(n_samples={n_samples}) '
                f'disagrees with objective.n_samples={obj_n_samples}: '
                'the evaluator folds K draws into the sample axis via '
                'model.rollout(..., n_samples=K) and the objective '
                'unfolds the same K, so a mismatch silently mis-shapes '
                'the unfold. Pass one consistent value, or leave the '
                "evaluator's n_samples unset to derive it from the "
                'objective.'
            )

        super().__init__(model, objective, constraints, encode_goal)
        self.n_samples = int(n_samples)

    @property
    def _last_analysis(self) -> dict | None:
        """Latent-analysis stash published by the objective, if any."""
        return getattr(self.objective, '_last_analysis', None)

    def _rollout(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> dict:
        """As the base ``_rollout``, but with ``n_samples`` noise draws.

        Verbatim copy of ``ShootingCostEvaluator._rollout`` plus the
        ``n_samples`` kwarg — keep in sync with the base implementation.

        The model folds the draws into the sample axis, so
        ``predicted_emb`` comes back ``(B, S * n_samples, T, dim)``;
        ``action_candidates`` keeps its original ``(B, S, ...)`` shape.
        """
        if self.encode_goal is not None and 'goal_emb' not in info_dict:
            info_dict['goal_emb'] = self.encode_goal(self.model, info_dict)

        info_dict = self.model.rollout(
            info_dict, action_candidates, n_samples=self.n_samples
        )
        info_dict['action_candidates'] = action_candidates
        return info_dict
