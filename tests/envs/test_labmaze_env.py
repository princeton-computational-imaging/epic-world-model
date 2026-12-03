"""Tests for the swm/LabMaze-* envs and BFS expert."""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.envs import registration

import stable_worldmodel as swm
from stable_worldmodel.envs.labmaze.env import LabMazeEnv
from stable_worldmodel.envs.labmaze.expert_policy import BFSLabMazePolicy


@pytest.fixture(scope='module')
def labmaze_env():
    env = LabMazeEnv(height=11, width=11, max_rooms=4)
    yield env
    env.close()


def test_env_is_registered():
    assert 'swm/LabMaze-v0' in registration.registry
    assert 'swm/LabMaze-Large-v0' in registration.registry
    assert 'swm/LabMaze-v0' in swm.envs.WORLDS
    assert 'swm/LabMaze-v0' in swm.envs.DISCRETE_WORLDS


def test_reset_returns_pixels_and_grid(labmaze_env):
    obs, info = labmaze_env.reset(seed=0)
    assert obs.shape == (96, 96, 3)
    assert obs.dtype == np.uint8
    # Grid is the labmaze entity grid (height, width).
    assert labmaze_env.grid.shape == (11, 11)
    assert info['env_name'] == 'LabMaze'
    assert info['proprio'].shape == (5,)
    assert info['proprio'].dtype == np.float32
    assert info['goal_proprio'].shape == (2,)
    assert info['goal'].shape == (96, 96, 3)


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        LabMazeEnv(height=10, width=11)  # even height
    with pytest.raises(ValueError):
        LabMazeEnv(height=11, width=3)  # too small width


def test_terminates_when_at_goal(labmaze_env):
    labmaze_env.reset(seed=42)
    # Force agent on top of the goal cell — must terminate next step.
    g = labmaze_env.goal_pos
    labmaze_env._agent_pos = np.array(
        [g[0] + 0.5, g[1] + 0.5], dtype=np.float64
    )
    obs, reward, term, trunc, info = labmaze_env.step(0)  # noop
    assert term and reward == 1.0


def test_walls_block_movement(labmaze_env):
    labmaze_env.reset(seed=7)
    # Find a wall-adjacent free cell and step into it.
    grid = labmaze_env.grid
    for y, x in np.argwhere(~grid):
        for h_idx in range(4):
            wy = y + (-1, 0, 1, 0)[h_idx]
            wx = x + (0, 1, 0, -1)[h_idx]
            if (
                0 <= wy < grid.shape[0]
                and 0 <= wx < grid.shape[1]
                and grid[wy, wx]
            ):
                labmaze_env._agent_pos = np.array(
                    [y + 0.5, x + 0.5], dtype=np.float64
                )
                labmaze_env._heading_idx = h_idx
                # forward should be blocked
                labmaze_env.step(1)
                pos = labmaze_env.agent_pos
                assert abs(pos[0] - (y + 0.5)) < 1e-6
                assert abs(pos[1] - (x + 0.5)) < 1e-6
                return
    pytest.skip('No wall-adjacent free cell in this layout.')


def test_set_state_from_proprio_round_trip(labmaze_env):
    labmaze_env.reset(seed=11)
    grid = labmaze_env.grid
    free = np.argwhere(~grid)
    target_y, target_x = free[len(free) // 2]
    labmaze_env.set_state_from_proprio(
        np.array([target_y + 0.5, target_x + 0.5, 2, 0, 0])
    )
    assert int(labmaze_env.agent_pos[0]) == int(target_y)
    assert int(labmaze_env.agent_pos[1]) == int(target_x)
    assert labmaze_env.heading_idx == 2


def test_reset_seed_is_deterministic():
    """``reset(seed=N)`` must fully determine the maze and observation.

    Regression test: the default ``maze.seed`` variation used to be
    resampled with an unseeded RNG *after* the gym seed was baked into
    the variation space, so two ``reset(seed=0)`` calls produced
    different mazes.
    """

    def rollout(seed):
        env = LabMazeEnv()
        obs, info = env.reset(seed=seed)
        grid = env.grid.copy()
        proprio = info['proprio'].copy()
        env.close()
        return obs, grid, proprio

    obs_a, grid_a, proprio_a = rollout(0)
    obs_b, grid_b, proprio_b = rollout(0)
    np.testing.assert_array_equal(grid_a, grid_b)
    np.testing.assert_array_equal(obs_a, obs_b)
    np.testing.assert_array_equal(proprio_a, proprio_b)

    # Different seeds -> different mazes.
    _, grid_c, _ = rollout(1)
    assert not np.array_equal(grid_a, grid_c)

    # Unseeded resets must still resample the layout (default
    # variation behavior unchanged).
    env = LabMazeEnv()
    grids = []
    for _ in range(3):
        env.reset()
        grids.append(env.grid.copy())
    env.close()
    assert not all(np.array_equal(grids[0], g) for g in grids[1:])


def test_variation_resamples_layout():
    env = LabMazeEnv()
    env.reset(seed=0, options={'variation': ['maze.seed']})
    grid_a = env.grid.copy()
    env.reset(seed=1, options={'variation': ['maze.seed']})
    grid_b = env.grid.copy()
    # With different rng_seed we expect a different layout (the maze
    # generator is deterministic given the seed).
    assert not np.array_equal(grid_a, grid_b)
    env.close()


def test_bfs_policy_solves_short_episodes():
    """BFS expert should reach the goal within the episode budget."""
    env = LabMazeEnv()
    policy = BFSLabMazePolicy(action_noise_p=0.0, seed=0)
    # Skip the .spec check by bypassing set_env — wire env directly so the
    # policy can read env.grid and env.unwrapped.
    policy.env = env
    policy._cache = [None]

    obs, info = env.reset(seed=42)
    proprio_batch = info['proprio'][None, None]  # (1 env, 1 history)
    term = False
    for _ in range(200):
        action = int(policy.get_action({'proprio': proprio_batch})[0])
        obs, r, term, trunc, info = env.step(action)
        proprio_batch = info['proprio'][None, None]
        if term:
            break
    env.close()
    assert term, 'BFS expert failed to reach the goal'


def test_world_collect_dataset_smoke(tmp_path):
    world = swm.World(
        'swm/LabMaze-v0',
        num_envs=2,
        image_shape=(96, 96),
        max_episode_steps=100,
    )
    world.set_policy(BFSLabMazePolicy(action_noise_p=0.0, seed=0))
    h5_path = tmp_path / 'datasets' / 'labmaze' / 'test_smoke.h5'
    world.collect(
        h5_path,
        episodes=2,
        seed=12345,
        format='hdf5',
        options={'variation': ['maze.seed']},
    )
    import h5py

    assert h5_path.exists()
    with h5py.File(h5_path, 'r') as f:
        assert 'pixels' in f
        assert 'goal' in f
        assert 'action' in f
        assert 'proprio' in f
        assert f['ep_offset'].shape[0] == 2
    world.envs.close()


def test_evaluate_from_dataset_replays_variation(tmp_path):
    """Dataset-replay eval must replay the recorded ``variation.*`` factors.

    Regression for the discrete-env eval path. LabMaze datasets carry no
    ``seed`` column but do record ``variation.maze.seed`` + the visual
    colors. Without replaying them, ``World._evaluate_from_dataset`` reset
    to a *random* maze and ``set_state_from_proprio`` teleported the agent
    into a wall (``AssertionError: cannot place the agent inside a wall``).
    The fix replays every ``variation.*`` column through per-env reset
    options. This also exercises the ``proprio``/``goal_proprio`` name
    collision guard: the env's native 2-dim ``goal_proprio`` info buffer
    must survive the dataset's 5-dim ``proprio[-1]`` -> ``goal_proprio``
    rename.
    """
    # Collect BFS episodes recording every variation factor. Sampled
    # mazes can spawn the agent next to the goal, giving episodes too
    # short for the eval's init/goal window (an episode of length L has
    # L-1 action rows, and _extract_init_goal slices
    # ``goal_offset + 1 <= L - 2 + 1`` of them), so collect a few and
    # pick two that are long enough.
    collector = swm.World(
        'swm/LabMaze-v0',
        num_envs=2,
        image_shape=(96, 96),
        max_episode_steps=200,
    )
    collector.set_policy(BFSLabMazePolicy(action_noise_p=0.0, seed=0))
    h5_path = tmp_path / 'datasets' / 'labmaze' / 'replay_smoke.h5'
    collector.collect(
        h5_path,
        episodes=6,
        seed=7,
        format='hdf5',
        options={'variation': ['all']},
    )
    collector.envs.close()

    ds = swm.data.load_dataset(str(h5_path), keys_to_cache=['proprio'])
    var_cols = [c for c in ds.column_names if c.startswith('variation.')]
    assert 'variation.maze.seed' in var_cols
    assert any(c.startswith('variation.visual.') for c in var_cols)

    col = 'episode_idx' if 'episode_idx' in ds.column_names else 'ep_idx'
    ep_idx = ds.get_col_data(col)
    step_idx = ds.get_col_data('step_idx')
    length_by_ep = {
        int(e): int(step_idx[ep_idx == e].max()) + 1 for e in np.unique(ep_idx)
    }
    eps = sorted(e for e, ln in length_by_ep.items() if ln >= 4)[:2]
    assert len(eps) == 2, (
        f'need 2 episodes of length >= 4, got lengths {length_by_ep}'
    )
    lengths = [length_by_ep[e] for e in eps]
    start_steps = [0, 0]
    goal_offset = min(lengths) - 2

    world = swm.World(
        'swm/LabMaze-v0',
        num_envs=2,
        image_shape=(96, 96),
        max_episode_steps=200,
    )
    world.set_policy(swm.policy.RandomPolicy(seed=0))
    callables = [
        {
            'method': 'set_state_from_proprio',
            'args': {'proprio': {'value': 'proprio'}},
        },
        {
            'method': 'set_goal_from_proprio',
            'args': {'goal_proprio': {'value': 'goal_proprio'}},
        },
    ]

    # Must complete without the wall-placement AssertionError.
    results = world.evaluate(
        dataset=ds,
        episodes_idx=eps,
        start_steps=start_steps,
        goal_offset=goal_offset,
        eval_budget=4,
        callables=callables,
    )
    assert 'success_rate' in results

    # Shape-guard: the env's native 2-dim goal_proprio survives the
    # 5-dim proprio[-1] -> goal_proprio rename (never clobbered to 5-dim).
    assert world.infos['goal_proprio'].shape[-1] == 2

    # The replayed maze must equal the maze generated from the recorded
    # maze.seed for each episode (labmaze is deterministic in the seed).
    chunk = ds.load_chunk(
        np.asarray(eps),
        np.asarray(start_steps),
        np.asarray(start_steps) + 1,
    )
    for i, ep in enumerate(chunk):
        maze_seed = int(np.asarray(ep['variation.maze.seed']).reshape(-1)[0])
        ref = LabMazeEnv()
        ref.reset(
            options={
                'variation': ['maze.seed'],
                'variation_values': {'maze.seed': maze_seed},
            }
        )
        replayed = world.envs.envs[i].unwrapped.grid
        np.testing.assert_array_equal(replayed, ref.grid)
        ref.close()

    world.envs.close()


def test_simplex_relaxed_discrete_wrapper():
    """Box-relaxed action space + a valid step through the wrapper."""
    from stable_worldmodel.wrapper.discrete import SimplexRelaxedDiscrete

    env = SimplexRelaxedDiscrete(LabMazeEnv(height=11, width=11))
    assert isinstance(env.action_space, gym.spaces.Box)
    assert env.action_space.shape == (5,)

    obs, info = env.reset(seed=0)
    action = env.action_space.sample()
    obs, reward, term, trunc, info = env.step(action)
    assert obs.shape == (96, 96, 3)
    env.close()
