"""Discrete-action wrappers for continuous-action planners.

This module is fork-specific (POMDP discrete-action envs). Keeping it
in its own file avoids touching the upstream-managed
``wrapper/default.py`` and ``wrapper/visual.py``, so future merges from
upstream stay clean.
"""

import gymnasium as gym
import numpy as np


class SimplexRelaxedDiscrete(gym.ActionWrapper):
    """Expose a Discrete(K) env as Box(K) for continuous planners.

    The eval-time planner samples a length-K float vector per timestep;
    this wrapper argmaxes it to a discrete int before forwarding to the
    inner env. Pairs with the dataloader-side one-hot transform in the
    LeWM/LeWM-FM trainers so the action_encoder consumes identically
    shaped tensors at train and eval time.
    """

    def __init__(self, env: gym.Env):
        """Initialize the wrapper.

        Args:
            env: The environment to wrap. Its action space must be
                ``gym.spaces.Discrete``.

        Raises:
            TypeError: If the wrapped env's action space is not Discrete.
        """
        super().__init__(env)
        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise TypeError(
                'SimplexRelaxedDiscrete expects Discrete; got '
                f'{type(env.action_space).__name__}'
            )
        self.n = int(env.action_space.n)
        self.action_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.n,),
            dtype=np.float32,
        )

    def action(self, a):
        """Map a simplex/box action to the discrete action it represents.

        Args:
            a: A length-``n`` array-like of floats.

        Returns:
            The index of the largest entry in ``a``, as a plain int.
        """
        return int(np.asarray(a).argmax())


def make_simplex_relaxed_labmaze(**kwargs) -> gym.Env:
    """Gymnasium entry point for the simplex-relaxed LabMaze env.

    Imports the underlying env lazily so this module stays import-clean
    even before ``stable_worldmodel.envs.labmaze`` exists.
    """
    from stable_worldmodel.envs.labmaze.env import LabMazeEnv

    return SimplexRelaxedDiscrete(LabMazeEnv(**kwargs))
