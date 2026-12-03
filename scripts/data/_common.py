"""Shared helpers for the ``collect_*`` data-collection scripts."""

import numpy as np
from loguru import logger as logging
from omegaconf import OmegaConf

import stable_worldmodel as swm


def shard_episode_counts(num_traj: int, num_shards: int) -> list[int]:
    """Distribute ``num_traj`` episodes over at most ``num_shards`` shards.

    The totals always sum to exactly ``num_traj``: the last shard absorbs
    the remainder, and when ``num_traj < num_shards`` fewer shards are
    produced (one episode each) instead of over-collecting.
    """
    if num_traj <= 0:
        return []
    num_shards = max(min(num_shards, num_traj), 1)
    base = num_traj // num_shards
    counts = [base] * num_shards
    counts[-1] += num_traj - base * num_shards
    return counts


def collect_shards(cfg, policy) -> None:
    """Run the shared shard-collection loop for a collector script.

    Builds the world from ``cfg.env_name``/``cfg.world``, attaches
    ``policy``, and writes ``hdf5`` shards to
    ``<cache_dir>/datasets/<cfg.dataset_name>/shard_<i>.h5``. Uses
    ``cfg.seed`` for the per-shard collection seeds and honours the
    optional ``cfg.options`` reset options.
    """
    options = cfg.get('options')
    options = OmegaConf.to_object(options) if options is not None else None

    world = swm.World(cfg.env_name, **cfg.world)
    world.set_policy(policy)

    rng = np.random.default_rng(cfg.seed)
    counts = shard_episode_counts(int(cfg.num_traj), int(cfg.num_shards))
    logging.info(
        f'Collecting {sum(counts)} episodes over {len(counts)} shard(s); '
        f'episodes per shard: {counts}'
    )
    datasets_dir = swm.data.utils.get_cache_dir(
        cfg.cache_dir, sub_folder='datasets'
    )

    for shard_idx, episodes in enumerate(counts):
        shard_path = datasets_dir / cfg.dataset_name / f'shard_{shard_idx}.h5'
        world.collect(
            path=shard_path,
            episodes=episodes,
            seed=int(rng.integers(0, 1_000_000)),
            format='hdf5',
            options=options,
        )
