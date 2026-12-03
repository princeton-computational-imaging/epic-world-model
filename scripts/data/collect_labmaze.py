"""Collect a LabMaze dataset using the BFS shortest-path expert.

Default config: ``scripts/data/config/labmaze.yaml``. Override fields via
Hydra, e.g. for the larger preset::

    python scripts/data/collect_labmaze.py env_name=swm/LabMaze-Large-v0 \
        dataset_name=labmaze/bfs_large_v0 num_traj=2000

Each shard is written with the ``hdf5`` format to
``<cache_dir or $STABLEWM_HOME>/datasets/<dataset_name>/shard_<i>.h5``.
Every ``info`` column becomes a dataset column (``pixels``, ``goal``,
``action``, ``proprio``, ``state``, ``goal_proprio``, ...) alongside the
``ep_len``/``ep_offset`` episode metadata. Merge shards afterwards with
``swm merge <dataset_name>/shard_0 <dataset_name>/shard_1 ... -o
<dataset_name>/combined -f hdf5`` and preview with ``swm preview``.
"""

import hydra
from _common import collect_shards
from loguru import logger as logging

from stable_worldmodel.envs.labmaze import BFSLabMazePolicy


@hydra.main(version_base=None, config_path='./config', config_name='labmaze')
def run(cfg):
    policy = BFSLabMazePolicy(
        action_noise_p=cfg.policy.action_noise_p,
        seed=cfg.seed,
    )
    collect_shards(cfg, policy)
    logging.success(' 🎉🎉🎉 Completed LabMaze data collection 🎉🎉🎉')


if __name__ == '__main__':
    run()
