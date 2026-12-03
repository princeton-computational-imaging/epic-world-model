"""Tests for the swm/CarRacing-v0 wrapper and heuristic policy."""

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.envs.car_racing.env import CarRacingEnv
from stable_worldmodel.envs.car_racing.expert_policy import (
    HeuristicCarRacingPolicy,
)


@pytest.fixture(scope='module')
def car_racing_env():
    env = CarRacingEnv()
    yield env
    env.close()


def test_env_is_registered():
    assert 'swm/CarRacing-v0' in swm.envs.WORLDS
    assert 'swm/CarRacing-Discrete-v0' in swm.envs.WORLDS
    assert 'swm/CarRacing-Discrete-v0' in swm.envs.DISCRETE_WORLDS


def test_reset_returns_pixels(car_racing_env):
    obs, info = car_racing_env.reset(seed=0)
    assert obs.shape == (96, 96, 3)
    assert obs.dtype == np.uint8
    assert info['env_name'] == 'CarRacing'
    assert info['proprio'].shape == (13,)
    assert info['proprio'].dtype == np.float32
    # `state` is an alias of `proprio`.
    np.testing.assert_array_equal(info['proprio'], info['state'])


def test_step_returns_pixels_and_proprio(car_racing_env):
    car_racing_env.reset(seed=1)
    action = np.array([0.0, 0.5, 0.0], dtype=np.float32)
    obs, reward, terminated, truncated, info = car_racing_env.step(action)
    assert obs.shape == (96, 96, 3)
    assert isinstance(reward, float)
    assert info['proprio'].shape == (13,)
    assert info['track_id'] >= 0


def test_variation_space_keys(car_racing_env):
    keys = set(car_racing_env.variation_space.names())
    assert keys == {
        'visual.bg_color',
        'visual.grass_color',
        'visual.road_color',
        'track.seed',
    }


def test_variation_overrides_colors(car_racing_env):
    desired_bg = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    car_racing_env.reset(
        seed=2,
        options={
            'variation': ['visual.bg_color'],
            'variation_values': {'visual.bg_color': desired_bg},
        },
    )
    np.testing.assert_allclose(
        car_racing_env.env.unwrapped.bg_color, desired_bg
    )


def test_set_state_from_proprio_round_trip(car_racing_env):
    car_racing_env.reset(seed=3)
    target = np.zeros(13, dtype=np.float32)
    target[0] = 100.0
    target[1] = -50.0
    target[2] = 0.5  # angle
    car_racing_env.set_state_from_proprio(target)
    car = car_racing_env.env.unwrapped.car
    assert abs(car.hull.position[0] - 100.0) < 1e-3
    assert abs(car.hull.position[1] - (-50.0)) < 1e-3
    assert abs(car.hull.angle - 0.5) < 1e-3


def test_discrete_action_space_via_register():
    env = gym.make('swm/CarRacing-Discrete-v0')
    assert isinstance(env.action_space, gym.spaces.Discrete)
    assert env.action_space.n == 5
    env.close()


def test_heuristic_policy_emits_valid_actions():
    env = CarRacingEnv()
    obs, info = env.reset(seed=4)

    # Patch in a fake set_env target with the right shape.
    class _FakeEnv:
        spec = type('_S', (), {'id': 'swm/CarRacing-v0'})()
        action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

    policy = HeuristicCarRacingPolicy(seed=0)
    policy.set_env(_FakeEnv())
    # Build a minimal `infos` dict mimicking the World wrapper output.
    pixels_batch = obs[None, None]  # (n_envs=1, history=1, H, W, C)
    actions = policy.get_action({'pixels': pixels_batch})
    assert actions.shape == (1, 3)
    assert (actions[:, 0] >= -1.0).all() and (actions[:, 0] <= 1.0).all()
    assert (actions[:, 1:] >= 0.0).all() and (actions[:, 1:] <= 1.0).all()
    env.close()


def test_world_collect_roundtrip(tmp_path):
    world = swm.World(
        'swm/CarRacing-v0',
        num_envs=2,
        image_shape=(96, 96),
        max_episode_steps=20,
        verbose=0,
    )
    world.set_policy(HeuristicCarRacingPolicy(seed=0))

    out = tmp_path / 'car_racing_collected'
    world.collect(out, episodes=2, seed=5, format='folder', progress=False)
    world.envs.close()

    assert (out / 'ep_len.npz').exists()
    assert (out / 'pixels').is_dir()
    assert (out / 'proprio.npz').exists()

    ds = swm.data.load_dataset(
        str(out), cache_dir=str(tmp_path), folder_keys=['pixels']
    )
    assert len(ds.lengths) == 2
