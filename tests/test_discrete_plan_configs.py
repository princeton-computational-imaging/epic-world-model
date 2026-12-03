"""Regression guards for the discrete-env MPC plan configs.

Covers Fixes 2 & 3 of the discrete dataset-replay eval repair:

  * ``action_block: 1`` — these envs train with ``frameskip: 1``, so the
    checkpoint's action encoder expects ``num_actions`` per plan step;
    ``action_block > 1`` feeds a wider tensor and mismatches the encoder
    channels (RuntimeError).
  * ``dataset.keys_to_cache`` must not include ``action`` — the cached
    discrete ``action`` column is 1-D int64, which builds a StandardScaler
    whose ``inverse_transform`` breaks ``WorldModelPolicy.get_action``
    (``ValueError: Expected 2D array``).
"""

from pathlib import Path

import pytest
import yaml

_CONFIG_DIR = (
    Path(__file__).resolve().parents[1] / 'scripts' / 'plan' / 'config'
)

_DISCRETE_PLAN_CONFIGS = [
    'labmaze.yaml',
    'labmaze_simplex.yaml',
    'labmaze_large_far_uniform.yaml',
    'labmaze_large_far_uniform_simplex.yaml',
]


@pytest.mark.parametrize('name', _DISCRETE_PLAN_CONFIGS)
def test_action_block_is_one(name):
    cfg = yaml.safe_load((_CONFIG_DIR / name).read_text())
    assert cfg['plan_config']['action_block'] == 1


@pytest.mark.parametrize('name', _DISCRETE_PLAN_CONFIGS)
def test_action_not_cached(name):
    cfg = yaml.safe_load((_CONFIG_DIR / name).read_text())
    keys = list(cfg['dataset']['keys_to_cache'])
    assert 'action' not in keys
    assert 'proprio' in keys
