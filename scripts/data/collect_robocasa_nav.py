"""Collect a RoboCasa NavigateKitchen dataset using the greedy base
waypoint expert.

Default config: ``scripts/data/config/robocasa_nav_kitchen.yaml``.
Override fields via Hydra, e.g. to target the held-out pretrain split
of the sim env once registered::

    python scripts/data/collect_robocasa_nav.py \
        env_name=swm/RoboCasaNavigateKitchenPretrain-v0 \
        dataset_name=robocasa_nav_kitchen/pretrain_expert_v0

Format asymmetry — read this before pointing a training/eval config at
this dataset. Shards from this script are written by
``_common.collect_shards`` with the swm-**native** ``hdf5`` format:
flat, per-column arrays plus ``ep_len``/``ep_offset`` episode
metadata, auto-detected (or ``format=hdf5`` explicitly). This is a
*different* on-disk layout from the external cosmos/GR00T RoboCasa
demo files consumed via the ``robocasa_hdf5`` reader
(``stable_worldmodel/data/formats/robocasa_hdf5.py``): those store
episodes as per-demo ``data/demo_<i>`` HDF5 groups with JPEG-encoded
frames and carry no ``ep_len`` key. ``RoboCasaHDF5.detect()``
explicitly declines any file containing ``ep_len``, so it never
misclaims shards collected here — and the native ``hdf5`` reader is
never the right choice for the cosmos/GR00T demo files. Point each
dataset at its own reader/format.

Every ``info`` column becomes a dataset column (``pixels``, ``goal``,
``action``, ``proprio``, ``state``, ``goal_proprio``, ``success``,
...) alongside the ``ep_len``/``ep_offset`` episode metadata. The
``options.variation: [rng_seed]`` setting in the config is required so
each episode's sim layout seed is recorded as a ``variation.rng_seed``
column — without it the collected episodes cannot be replayed via
``world.evaluate``'s dataset-driven mode.

Requirements: the dedicated robocasa venv (Python 3.11 — see
``docs/guides/robocasa.md``; NOT the main ``stable-worldmodel`` venv, the
robosuite/robocasa/mujoco pins would poison the main resolution),
``MUJOCO_GL=egl`` / ``PYOPENGL_PLATFORM=egl`` for headless rendering,
and a GPU node (EGL needs ``/dev/dri``). RoboCasa sims are heavy —
GB-scale memory plus one EGL context per env, in a single-process
``EnvPool`` — so scale collection throughput via more SLURM array jobs
/ ``num_shards``, not ``world.num_envs``.

Example (smoke test: 4 episodes over 2 shards, 1 env)::

    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python \
        scripts/data/collect_robocasa_nav.py \
        num_traj=4 num_shards=2 world.num_envs=1

Each shard is written to
``<cache_dir or $STABLEWM_HOME>/datasets/<dataset_name>/shard_<i>.h5``.
Merge shards afterwards, e.g. for the default 4-shard config::

    swm merge robocasa_nav_kitchen/expert_v0/shard_0 \
        robocasa_nav_kitchen/expert_v0/shard_1 \
        robocasa_nav_kitchen/expert_v0/shard_2 \
        robocasa_nav_kitchen/expert_v0/shard_3 \
        -o robocasa_nav_kitchen/expert_v0/combined -f hdf5

(``swm merge <sources...> (2 or more) -o/--output <name>
[-f/--dest-format <fmt>] [--overwrite] [--mode error|overwrite|append]``
— renumbers episodes from every source into one contiguous range and
defaults ``--dest-format`` to the first source's detected format; pass
``-f hdf5`` explicitly since these are native-hdf5 shards.) Preview
the result with ``swm preview``.

Note: ``NavigateKitchenExpertPolicy`` is a greedy base waypoint driver
with no obstacle avoidance — it drives straight for the target
fixture's approach pose and does not route around counters/islands, so
a fraction of episodes will fail (stall, collide, or time out) instead
of reaching ``success``. That only lowers the success-labeled fraction
of the collected data; it is expected, not a bug to chase here.
"""

import hydra
from _common import collect_shards
from loguru import logger as logging

from stable_worldmodel.envs.robocasa_kitchen import (
    NavigateKitchenExpertPolicy,
)


@hydra.main(
    version_base=None,
    config_path='./config',
    config_name='robocasa_nav_kitchen',
)
def run(cfg):
    policy = NavigateKitchenExpertPolicy(
        pos_tol=cfg.policy.pos_tol,
        align_tol=cfg.policy.align_tol,
        fwd_gain=cfg.policy.fwd_gain,
        turn_gain=cfg.policy.turn_gain,
        action_noise_p=cfg.policy.action_noise_p,
        seed=cfg.seed,
    )
    collect_shards(cfg, policy)
    logging.success(
        ' 🎉🎉🎉 Completed RoboCasa NavigateKitchen data collection 🎉🎉🎉'
    )


if __name__ == '__main__':
    run()
