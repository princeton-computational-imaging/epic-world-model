from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torchvision import tv_tensors

from stable_worldmodel.planning.solver import Solver
from stable_worldmodel.protocols import Actionable, Transformable

#: Signature of a :class:`WorldModelPolicy` replan hook:
#: ``cb(policy, env_idx, info_dict, outputs)``. ``env_idx`` lists the env
#: indices that just replanned; ``info_dict`` is the preprocessed info
#: sliced to those envs (row ``r`` <-> ``env_idx[r]``); ``outputs`` is the
#: solver's return dict (``outputs['actions']`` is ``(len(env_idx),
#: horizon, action_dim)`` in the solver's normalized action space).
ReplanCallback = Callable[['WorldModelPolicy', list, dict, dict], None]

#: ``info_dict`` keys a rollout writes the imagined latents to, in lookup
#: order: ``predicted_emb`` for the CLS family (LeWM / LeWM_FM / PLDM),
#: ``predicted_pixels_emb`` for PreJEPA's patch-token pixel slice
#: (``predicted_pixels_embed`` is the pre-migration spelling).
IMAGINED_LATENT_KEYS = (
    'predicted_emb',
    'predicted_pixels_emb',
    'predicted_pixels_embed',
)


@dataclass(frozen=True)
class PlanConfig:
    """Configuration for the MPC planning loop.

    Attributes:
        horizon: Planning horizon in number of steps.
        receding_horizon: Number of steps to execute before re-planning.
        history_len: Number of past observations to consider.
        action_block: Number of times each action is repeated (frameskip).
        warm_start: Whether to use the previous plan to initialize the next one.
    """

    horizon: int
    receding_horizon: int
    history_len: int = 1
    action_block: int = 1
    warm_start: bool = True

    @property
    def plan_len(self) -> int:
        """Total plan length in environment steps."""
        return self.horizon * self.action_block


class BasePolicy:
    """Base class for agent policies.

    Attributes:
        env: The environment the policy is associated with.
        type: A string identifier for the policy type.
    """

    env: Any
    type: str

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the base policy.

        Args:
            **kwargs: Additional configuration parameters.
        """
        self.env = None
        self.type = 'base'
        for arg, value in kwargs.items():
            setattr(self, arg, value)

    def get_action(self, obs: Any, **kwargs: Any) -> np.ndarray:
        """Get action from the policy given the observation.

        Args:
            obs: The current observation from the environment.
            **kwargs: Additional parameters for action selection.

        Returns:
            Selected action as a numpy array.

        Raises:
            NotImplementedError: If not implemented by a subclass.
        """
        raise NotImplementedError

    def set_env(self, env: Any) -> None:
        """Associate this policy with an environment.

        Args:
            env: The environment to associate.
        """
        self.env = env

    def _prepare_info(self, info_dict: dict) -> dict[str, torch.Tensor]:
        """Pre-process and transform observations.

        Applies preprocessing (via `self.process`) and transformations (via `self.transform`)
        to observation data. Used by subclasses like FeedForwardPolicy and WorldModelPolicy.
        Returns a new dict; the input is not mutated.

        Args:
            info_dict: Raw observation dictionary from the environment.

        Returns:
            A dictionary of processed tensors.

        Raises:
            ValueError: If an expected numpy array is missing for processing.
        """
        out = {}
        for k, v in info_dict.items():
            is_numpy = isinstance(v, (np.ndarray | np.generic))

            if hasattr(self, 'process') and k in self.process:
                if not is_numpy:
                    raise ValueError(
                        f"Expected numpy array for key '{k}' in process, got {type(v)}"
                    )

                # flatten extra dimensions if needed
                shape = v.shape
                if len(shape) > 2:
                    v = v.reshape(-1, *shape[2:])

                # process and reshape back
                v = self.process[k].transform(v)
                v = v.reshape(shape)

            # collapse env and time dimensions for transform (e, t, ...) -> (e * t, ...)
            # then restore after transform
            if hasattr(self, 'transform') and k in self.transform:
                shape = None
                if is_numpy or torch.is_tensor(v):
                    if v.ndim > 2:
                        shape = v.shape
                        v = v.reshape(-1, *shape[2:])
                if k.startswith('pixels') or k.startswith('goal'):
                    # permute channel first for transform
                    if is_numpy:
                        v = np.transpose(v, (0, 3, 1, 2))
                    else:
                        v = v.permute(0, 3, 1, 2)
                v = torch.stack(
                    [self.transform[k](tv_tensors.Image(x)) for x in v]
                )
                is_numpy = isinstance(v, (np.ndarray | np.generic))

                if shape is not None:
                    v = v.reshape(*shape[:2], *v.shape[1:])

            if is_numpy and v.dtype.kind not in 'USO':
                v = torch.from_numpy(v)

            out[k] = v

        return out


class RandomPolicy(BasePolicy):
    """Policy that samples random actions from the action space."""

    def __init__(self, seed: int | None = None, **kwargs: Any) -> None:
        """Initialize the random policy.

        Args:
            seed: Random seed applied to the action space when the environment
                is attached. If None, the action space uses its own default RNG,
                making action sampling non-deterministic across runs.
            **kwargs: Additional configuration parameters.
        """
        super().__init__(**kwargs)
        self.type = 'random'
        self.seed = seed

    def get_action(self, obs: Any, **kwargs: Any) -> np.ndarray:
        """Get a random action from the environment's action space.

        Args:
            obs: The current observation (ignored).
            **kwargs: Additional parameters (ignored).

        Returns:
            A randomly sampled action.
        """
        return self.env.action_space.sample()

    def set_env(self, env: Any) -> None:
        super().set_env(env)
        if self.seed is not None:
            self._set_seed(self.seed)

    def _set_seed(self, seed: int) -> None:
        if self.env is not None:
            self.env.action_space.seed(seed)


class ExpertPolicy(BasePolicy):
    """Policy using expert demonstrations or heuristics."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the expert policy.

        Args:
            **kwargs: Additional configuration parameters.
        """
        super().__init__(**kwargs)
        self.type = 'expert'

    def get_action(
        self, obs: Any, goal_obs: Any, **kwargs: Any
    ) -> np.ndarray | None:
        """Get action from the expert policy.

        Args:
            obs: The current observation.
            goal_obs: The goal observation.
            **kwargs: Additional parameters.

        Returns:
            The expert action, or None if not available.
        """
        # Implement expert policy logic here
        pass


class FeedForwardPolicy(BasePolicy):
    """Feed-Forward Policy using a neural network model.

    Actions are computed via a single forward pass through the model.
    Useful for imitation learning policies like Goal-Conditioned Behavioral Cloning (GCBC).

    Attributes:
        model: Neural network model implementing the Actionable protocol.
        process: Dictionary of data preprocessors for specific keys.
        transform: Dictionary of tensor transformations (e.g., image transforms).
    """

    def __init__(
        self,
        model: Actionable,
        process: dict[str, Transformable] | None = None,
        transform: dict[str, Callable[[torch.Tensor], torch.Tensor]]
        | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the feed-forward policy.

        Args:
            model: Neural network model with a `get_action` method.
            process: Dictionary of data preprocessors for specific keys.
            transform: Dictionary of tensor transformations (e.g., image transforms).
            **kwargs: Additional configuration parameters.
        """
        super().__init__(**kwargs)
        self.type = 'feed_forward'
        self.model = model.eval()
        self.process = process or {}
        self.transform = transform or {}

    def get_action(self, info_dict: dict, **kwargs: Any) -> np.ndarray:
        """Get action via a forward pass through the neural network model.

        Args:
            info_dict: Current state information containing at minimum a 'goal' key.
            **kwargs: Additional parameters (unused).

        Returns:
            The selected action as a numpy array.

        Raises:
            AssertionError: If environment not set or 'goal' not in info_dict.
        """
        assert hasattr(self, 'env'), 'Environment not set for the policy'
        assert 'goal' in info_dict, "'goal' must be provided in info_dict"

        # Prepare the info dict (transforms and normalizes inputs)
        info_dict = self._prepare_info(info_dict)

        # Add goal_pixels key for GCBC model
        if 'goal' in info_dict:
            info_dict['goal_pixels'] = info_dict['goal']

        # Move all tensors to the model's device
        device = next(self.model.parameters()).device
        for k, v in info_dict.items():
            if torch.is_tensor(v):
                info_dict[k] = v.to(device)

        # Get action from model
        with torch.no_grad():
            action = self.model.get_action(info_dict)

        # Convert to numpy
        if torch.is_tensor(action):
            action = action.cpu().detach().numpy()

        # post-process action
        if 'action' in self.process:
            action = self.process['action'].inverse_transform(action)

        return action


class WorldModelPolicy(BasePolicy):
    """Policy using a world model and planning solver for action selection."""

    def __init__(
        self,
        solver: Solver,
        config: PlanConfig,
        process: dict[str, Transformable] | None = None,
        transform: dict[str, Callable[[torch.Tensor], torch.Tensor]]
        | None = None,
        replan_callbacks: list[ReplanCallback] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the world model policy.

        Args:
            solver: The planning solver to use.
            config: MPC planning configuration.
            process: Dictionary of data preprocessors for specific keys.
            transform: Dictionary of tensor transformations (e.g., image transforms).
            replan_callbacks: Optional hooks invoked after every solver call
                as ``cb(policy, env_idx, info_dict, outputs)`` (see
                :data:`ReplanCallback`). Used e.g. by ``eval_wm.py`` to
                decode the imagined rollout of each new plan. Can also be
                appended to ``policy.replan_callbacks`` after construction.
            **kwargs: Additional configuration parameters.
        """
        super().__init__(**kwargs)

        self.type = 'world_model'
        self.cfg = config
        self.solver = solver
        self.process = process or {}
        self.transform = transform or {}
        self.replan_callbacks: list[ReplanCallback] = list(
            replan_callbacks or []
        )
        self._action_buffer: list[deque[torch.Tensor]] | None = None
        self._next_init: torch.Tensor | None = None
        # Per-env count of env resets seen via ``_needs_flush`` (episodic
        # auto-reset). Lets replan hooks tell episodes of one env apart.
        self.episode_counts: np.ndarray | None = None

    @property
    def flatten_receding_horizon(self) -> int:
        """Receding horizon in environment steps (with frameskip)."""
        return self.cfg.receding_horizon * self.cfg.action_block

    def set_env(self, env: Any) -> None:
        """Configure the policy and solver for the given environment.

        Args:
            env: The environment to associate with the policy.
        """
        self.env = env
        n_envs = getattr(env, 'num_envs', 1)
        self.solver.configure(
            action_space=env.action_space, n_envs=n_envs, config=self.cfg
        )
        self._action_buffer = [
            deque(maxlen=self.flatten_receding_horizon) for _ in range(n_envs)
        ]
        self.episode_counts = np.zeros(n_envs, dtype=np.int64)

        assert isinstance(self.solver, Solver), (
            'Solver must implement the Solver protocol'
        )

    def get_action(self, info_dict: dict, **kwargs: Any) -> np.ndarray:
        """Get action via planning with the world model.

        Args:
            info_dict: Current state information from the environment.
            **kwargs: Additional parameters for planning.

        Returns:
            The selected action(s) as a numpy array.
        """
        assert hasattr(self, 'env'), 'Environment not set for the policy'

        info_dict = self._prepare_info(info_dict)
        n_envs = self.env.num_envs

        needs_flush = info_dict.pop('_needs_flush', None)
        if needs_flush is not None:
            for i in range(n_envs):
                if needs_flush[i]:
                    self._action_buffer[i].clear()
                    if self._next_init is not None:
                        self._next_init[i] = 0
                    if self.episode_counts is not None:
                        self.episode_counts[i] += 1

        terminated = info_dict.get('terminated')
        dead = (
            np.asarray(terminated, dtype=bool)
            if terminated is not None
            else np.zeros(n_envs, dtype=bool)
        )

        replan_idx = [
            i
            for i in range(n_envs)
            if len(self._action_buffer[i]) == 0 and not dead[i]
        ]

        if replan_idx:
            idx_tensor = torch.as_tensor(replan_idx, dtype=torch.long)
            sliced = {}
            for k, v in info_dict.items():
                if torch.is_tensor(v):
                    sliced[k] = v[idx_tensor]
                elif isinstance(v, np.ndarray):
                    sliced[k] = v[replan_idx]
                elif isinstance(v, list):
                    sliced[k] = [v[i] for i in replan_idx]
                else:
                    sliced[k] = v

            sliced_init = (
                self._next_init[idx_tensor]
                if self._next_init is not None
                else None
            )

            outputs = self.solver(sliced, init_action=sliced_init)

            for cb in self.replan_callbacks:
                cb(self, replan_idx, sliced, outputs)

            actions = outputs['actions']
            keep_horizon = self.cfg.receding_horizon
            plan = actions[:, :keep_horizon]
            rest = actions[:, keep_horizon:]

            if self.cfg.warm_start and rest.shape[1] > 0:
                if self._next_init is None:
                    self._next_init = torch.zeros(
                        n_envs, rest.shape[1], rest.shape[2], dtype=rest.dtype
                    )
                self._next_init[idx_tensor] = rest
            elif not self.cfg.warm_start:
                self._next_init = None

            plan = plan.reshape(
                len(replan_idx), self.flatten_receding_horizon, -1
            )

            for row, env_i in enumerate(replan_idx):
                self._action_buffer[env_i].extend(plan[row])

        single_shape = self.env.single_action_space.shape
        is_discrete = 'Discrete' in type(self.env.single_action_space).__name__

        action = torch.full(
            (n_envs, *single_shape),
            fill_value=0 if is_discrete else float('nan'),
            dtype=torch.long if is_discrete else torch.float32,
        )

        for i in range(n_envs):
            if not dead[i]:
                action[i] = self._action_buffer[i].popleft()

        action = action.reshape(*self.env.action_space.shape)
        action = action.numpy()

        if 'action' in self.process:
            action = self.process['action'].inverse_transform(action)

        return action

    @torch.inference_mode()
    def imagine(
        self,
        info_dict: dict,
        actions: torch.Tensor,
        latent_keys: tuple[str, ...] = IMAGINED_LATENT_KEYS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll the world model out once along ``actions`` and score it.

        Re-runs the solver's cost (``self.solver.cost``, e.g. a
        ``ShootingCostEvaluator``) on a single candidate per env, so the
        imagined trajectory comes from exactly the same encode / rollout /
        objective path the planner optimized. Stochastic models (LeWM_FM)
        draw fresh noise on every call, so repeated calls give different
        realizations; deterministic families return identical rollouts.

        Args:
            info_dict: Preprocessed info, ``(B, ...)`` per tensor (as passed
                to the solver / a :data:`ReplanCallback`).
            actions: ``(B, horizon, action_dim)`` plan in the solver's
                normalized action space (``outputs['actions']``).
            latent_keys: Keys to look the imagined latents up under, first
                match wins (see :data:`IMAGINED_LATENT_KEYS`).

        Returns:
            ``(latents, costs)``: ``latents`` is ``(B, T, ...)`` on CPU
            (``T`` includes the history frames), ``costs`` is ``(B,)``.
            When the model folds several noise draws into the sample axis
            (``n_flow_samples > 1``), the first draw is returned.

        Raises:
            AttributeError: If the solver exposes no ``cost``.
            KeyError: If the rollout wrote none of ``latent_keys``.
        """
        cost_fn = getattr(self.solver, 'cost', None)
        if cost_fn is None or not hasattr(cost_fn, 'get_cost'):
            raise AttributeError(
                f'{type(self.solver).__name__} exposes no `cost` with '
                '`get_cost`; cannot imagine rollouts.'
            )

        param = None
        if isinstance(cost_fn, torch.nn.Module):
            param = next(cost_fn.parameters(), None)
        device = param.device if param is not None else torch.device('cpu')
        dtype = (
            param.dtype
            if param is not None and param.is_floating_point()
            else torch.float32
        )

        # Add an S=1 candidate axis, mirroring the solvers' expansion.
        expanded = {}
        for k, v in info_dict.items():
            if torch.is_tensor(v):
                v = v.to(
                    device=device,
                    dtype=dtype if v.is_floating_point() else None,
                ).unsqueeze(1)
            elif isinstance(v, np.ndarray):
                v = v[:, None, ...]
            expanded[k] = v
        candidates = torch.as_tensor(actions).to(device=device, dtype=dtype)
        candidates = candidates.unsqueeze(1)  # (B, 1, H, A)

        # PreJEPA caches its initial embedding keyed on the state, already
        # expanded to the solver's sample count; a cache hit here would
        # hand a (B, num_samples, ...) embedding to this S=1 rollout. Hide
        # the cache for the duration of the call and restore it after.
        model = getattr(cost_fn, 'model', None)
        cache = getattr(model, '_init_cached_info', None)
        if cache is not None:
            del model._init_cached_info
        try:
            costs = cost_fn.get_cost(expanded, candidates)
        finally:
            if cache is not None:
                model._init_cached_info = cache

        key = next((k for k in latent_keys if k in expanded), None)
        if key is None:
            raise KeyError(
                f'none of {latent_keys} in info_dict after get_cost; '
                f'got keys {sorted(expanded)}'
            )
        # (B, S*K, T, ...) -> first candidate / first noise draw.
        latents = expanded[key][:, 0].detach().float().cpu()
        costs = costs.reshape(costs.shape[0], -1)[:, 0]
        return latents, costs.detach().float().cpu()


# Alias for backward compatibility and type hinting
Policy = BasePolicy
