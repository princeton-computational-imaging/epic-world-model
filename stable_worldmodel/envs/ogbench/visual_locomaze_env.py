"""OGBench visual locomaze environments matching the dataset-collection config.

Wraps :class:`MazeEnv` for ``ob_type='pixels'`` evaluation, mirroring the
config used by OGBench's ``visual-{loco}maze-{size}-v0`` registrations:

- ``ob_type='pixels'``, 64x64, ``camera_name='back'``,
  ``render_mode='rgb_array'``
- ``floor.pixel_encoding=1`` pinned (matches dataset collection)

Stock ``ant.xml`` and ``humanoid.xml`` already define a ``back`` camera on the
torso; only ``point.xml`` needs a custom XML that adds one
(``visual_point_maze/point.xml``).

Also exposes two convenience helpers used by the eval callable mechanism
(``World.evaluate_from_dataset``) for datasets that store qpos/qvel
concatenated as a single ``proprio`` column.
"""

import os

import numpy as np
from ogbench.locomaze import point as _ogb_point

from stable_worldmodel.envs.ogbench.maze_env import MazeEnv


_CUSTOM_POINT_XML = os.path.join(
    os.path.dirname(__file__), 'visual_point_maze', 'point.xml'
)


class VisualLocoMazeEnv(MazeEnv):
    """Shared visual-eval wrapper for OGBench locomaze envs.

    Pins the dataset-collection visual config and mirrors proprio helpers
    onto the unwrapped base env so they are reachable through
    ``env.unwrapped`` from the SWM evaluation pipeline.
    """

    def __init__(
        self,
        loco_env_type,
        maze_env_type='maze',
        maze_type='medium',
        ob_type='pixels',
        render_mode='rgb_array',
        width=64,
        height=64,
        camera_name='back',
        **kwargs,
    ):
        super().__init__(
            loco_env_type=loco_env_type,
            maze_env_type=maze_env_type,
            maze_type=maze_type,
            ob_type=ob_type,
            render_mode=render_mode,
            width=width,
            height=height,
            camera_name=camera_name,
            **kwargs,
        )

        # OGBench applies a position-encoding gradient to the floor texture
        # at construction time for pixel observations — the dataset was
        # collected with that gradient on. MazeEnv's floor.pixel_encoding
        # variation defaults to 0, which would trigger a recompile on first
        # reset and wipe the gradient. Pin the init value to 1 so the default
        # state matches what the dataset was collected with.
        if ob_type == 'pixels':
            pe = self.variation_space['floor']['pixel_encoding']
            pe.set_init_value(1)
            pe.set_value(1)

        # World.evaluate_from_dataset's `callables` flow resolves methods
        # via `env.unwrapped`, which walks past gym.Wrapper subclasses
        # (this class and MazeEnv) straight to the base OGBench env.
        # Mirror the helpers onto the base env so they are discoverable —
        # same pattern MazeEnv uses for `variation_space`.
        self.env.unwrapped.set_state_from_proprio = self.set_state_from_proprio
        self.env.unwrapped.set_goal_from_proprio = self.set_goal_from_proprio

        # 'point' -> 'VisualPointMaze', 'ant' -> 'VisualAntMaze', ...
        # (overrides MazeEnv's '<Loco>Maze' tag).
        self.env_name = f'Visual{loco_env_type.capitalize()}Maze'

    def set_state_from_proprio(self, proprio):
        proprio = np.asarray(proprio)
        nq = self.env.model.nq
        self.set_state(proprio[:nq], proprio[nq:])

    def set_goal_from_proprio(self, goal_proprio):
        goal_proprio = np.asarray(goal_proprio)
        self.env.unwrapped.set_goal(goal_xy=goal_proprio[:2])


class VisualPointMazeEnv(VisualLocoMazeEnv):
    """MazeEnv variant matching the visual dataset-collection config.

    OGBench's stock ``point.xml`` has no cameras, so a custom XML adding a
    ``back`` camera on the torso is required. ``MazeEnv.__init__`` reads the
    XML via ``self.xml_file`` (a class attribute on ``PointEnv``) and ignores
    any ``xml_file`` kwarg forwarded through ``super().__init__``. We
    temporarily override ``PointEnv.xml_file`` around construction (restored
    via ``try/finally``) so a failed construction doesn't leak the override
    onto sibling envs.
    """

    def __init__(
        self,
        loco_env_type='point',
        maze_type='medium',
        xml_file=None,
        **kwargs,
    ):
        xml_file = xml_file or _CUSTOM_POINT_XML

        original_xml_file = _ogb_point.PointEnv.xml_file
        _ogb_point.PointEnv.xml_file = xml_file
        try:
            super().__init__(
                loco_env_type=loco_env_type,
                maze_type=maze_type,
                **kwargs,
            )
        finally:
            _ogb_point.PointEnv.xml_file = original_xml_file
