"""Collect a CarRacing dataset using the heuristic vision policy.

Default config: ``scripts/data/config/car_racing.yaml``. Override any field
via Hydra, e.g. to dump only 100 episodes for a smoke test::

    python scripts/data/collect_car_racing.py num_traj=100 num_shards=1

Each shard is written with the ``hdf5`` format to
``<cache_dir or $STABLEWM_HOME>/datasets/<dataset_name>/shard_<i>.h5``.
Every ``info`` column becomes a dataset column (``pixels``, ``action``,
``proprio``, ``state``, ``reward``, ``terminated``, ``truncated``, ...)
alongside the ``ep_len``/``ep_offset`` episode metadata. Merge shards
afterwards with ``swm merge`` and preview with ``swm preview``.
"""

import hydra
from _common import collect_shards
from hydra.utils import instantiate
from loguru import logger as logging


@hydra.main(
    version_base=None, config_path='./config', config_name='car_racing'
)
def run(cfg):
    policy = instantiate(cfg.policy, seed=cfg.seed)
    collect_shards(cfg, policy)
    logging.success(' 🎉🎉🎉 Completed CarRacing data collection 🎉🎉🎉')


if __name__ == '__main__':
    run()
