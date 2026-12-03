import pytest


pytest.importorskip('ogbench')

import numpy as np  # noqa: E402


_GL_TOKENS = (
    'gladloadgl',
    'glfw',
    'egl',
    'osmesa',
    'opengl',
    'display',
    'x11',
)


def _visual_render_available() -> bool:
    """Probe whether mujoco can render these envs.

    The OGBench visual envs render via mujoco/GL; in a headless environment
    without an EGL/OSMESA backend (e.g. CI without ``MUJOCO_GL`` set) that
    raises a GL error. Probe once so the whole module skips (rather than
    fails) when no GL backend is available, while still surfacing genuine
    non-GL errors from the real tests.
    """
    try:
        # Import inside the guard: `import mujoco` can raise a GL error at
        # import time when MUJOCO_GL points at an unavailable backend
        # (e.g. egl without libEGL), not just at render time.
        from stable_worldmodel.envs.ogbench.visual_locomaze_env import (
            VisualPointMazeEnv,
        )

        env = VisualPointMazeEnv(maze_type='medium')
        try:
            env.reset()
        finally:
            env.close()
    except Exception as exc:  # noqa: BLE001
        if any(tok in str(exc).lower() for tok in _GL_TOKENS):
            return False
        # Non-GL failure: let the real tests run and surface it.
        return True
    return True


if not _visual_render_available():
    pytest.skip(
        'no headless GL backend for mujoco visual envs '
        '(set MUJOCO_GL=egl or osmesa to run them)',
        allow_module_level=True,
    )


def test_visual_point_maze_smoke():
    from stable_worldmodel.envs.ogbench.visual_locomaze_env import (
        VisualPointMazeEnv,
    )

    env = VisualPointMazeEnv(maze_type='medium')
    try:
        obs, info = env.reset()
        assert obs.shape == (64, 64, 3), (
            f'Expected (64, 64, 3) pixel obs, got {obs.shape}'
        )
        assert obs.dtype == np.uint8

        for _ in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (64, 64, 3)
            if terminated or truncated:
                break
    finally:
        env.close()


def test_visual_ant_maze_smoke():
    from stable_worldmodel.envs.ogbench.visual_locomaze_env import (
        VisualLocoMazeEnv,
    )

    env = VisualLocoMazeEnv(loco_env_type='ant', maze_type='medium')
    try:
        obs, info = env.reset()
        assert obs.shape == (64, 64, 3)

        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (64, 64, 3)
    finally:
        env.close()


def test_visual_scene_smoke():
    from stable_worldmodel.envs.ogbench.visual_scene_env import (
        VisualSceneEnv,
    )

    env = VisualSceneEnv()
    try:
        obs, info = env.reset()
        assert obs.shape == (224, 224, 3)

        for _ in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (224, 224, 3)
            if terminated or truncated:
                break
    finally:
        env.close()
