"""Filter an HDF5 dataset to keep only "good" episodes.

Drops episodes whose last-step reward is below ``--min-final-reward``
(default -50, which catches CarRacing's -100 death penalty). Optionally
also drops episodes whose cumulative reward is below ``--min-cumulative``.

There is no ``swm`` CLI equivalent for reward-based episode filtering, so
this script stays as a standalone tool (unlike ``merge_shards``, whose job
is covered by ``swm merge``).

Usage::

    python scripts/data/filter_dataset.py <dataset_name> [--out NAME]
        [--min-final-reward -50] [--min-cumulative -inf]

``<dataset_name>`` is a path relative to ``$STABLEWM_HOME/datasets`` (or
absolute) pointing at the source ``.h5`` file. Default output is
``<source_stem>_filtered.h5`` next to the input.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
from loguru import logger as logging

from stable_worldmodel.data.utils import get_cache_dir


# Per-row episode-index aliases that must be re-numbered globally when
# episodes are dropped. ``episode_idx`` is the canonical column name;
# ``ep_idx`` is kept for datasets from older collection pipelines.
_EPISODE_IDX_ALIASES = ('episode_idx', 'ep_idx')


def _resolve_path(name: str) -> Path:
    p = Path(name)
    if not p.suffix:
        p = p.with_suffix('.h5')
    if not p.is_absolute():
        p = get_cache_dir(sub_folder='datasets') / p
    if not p.is_file():
        raise FileNotFoundError(f'expected an .h5 file, got {p}')
    return p


def _make_dataset(
    out: h5py.File, name: str, sample: h5py.Dataset, total_rows: int
):
    shape = (total_rows,) + sample.shape[1:]
    if sample.ndim >= 2:
        chunks = (min(100, total_rows or 1),) + sample.shape[1:]
        comp = hdf5plugin.Blosc(
            cname='lz4', clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE
        )
        return out.create_dataset(
            name,
            shape=shape,
            dtype=sample.dtype,
            chunks=chunks,
            compression=comp,
        )
    chunks = (min(1000, total_rows or 1),) + sample.shape[1:]
    return out.create_dataset(
        name, shape=shape, dtype=sample.dtype, chunks=chunks
    )


def filter_dataset(
    src: Path,
    dst: Path,
    min_final_reward: float,
    min_cumulative: float,
) -> Path:
    if dst.exists():
        raise FileExistsError(f'{dst} already exists; remove it first')

    with h5py.File(src, 'r') as f:
        ep_len = f['ep_len'][:]
        ep_off = f['ep_offset'][:]
        reward = f['reward'][:]
        n_eps = len(ep_len)

        last_reward = np.array(
            [reward[ep_off[i] + ep_len[i] - 1] for i in range(n_eps)]
        )
        cum_reward = np.array(
            [
                np.nansum(reward[ep_off[i] : ep_off[i] + ep_len[i]])
                for i in range(n_eps)
            ]
        )

        keep = (last_reward > min_final_reward) & (
            cum_reward >= min_cumulative
        )
        dropped = ~keep
        kept_idx = np.where(keep)[0]

        kept_eps = len(kept_idx)
        kept_rows = int(ep_len[keep].sum())
        pct = 100 * kept_eps / n_eps
        logging.info(
            f'keeping {kept_eps}/{n_eps} eps ({pct:.1f}%) — {kept_rows} rows'
        )
        logging.info(
            f'  dropped {dropped.sum()} eps: '
            f'{(last_reward <= min_final_reward).sum()} for last_reward '
            f'<= {min_final_reward}, '
            f'{(cum_reward < min_cumulative).sum()} for cumulative '
            f'< {min_cumulative}'
        )
        if kept_eps == 0:
            raise RuntimeError(
                'filter dropped every episode — refusing to write empty file'
            )

        per_step_cols = [
            k for k in f.keys() if k not in ('ep_len', 'ep_offset')
        ]

        with h5py.File(dst, 'w', libver='latest') as out:
            ds = {
                k: _make_dataset(out, k, f[k], kept_rows)
                for k in per_step_cols
            }
            ep_len_out = out.create_dataset(
                'ep_len', shape=(kept_eps,), dtype=np.int32
            )
            ep_off_out = out.create_dataset(
                'ep_offset', shape=(kept_eps,), dtype=np.int64
            )

            row_ptr = 0
            for new_ep, src_ep in enumerate(kept_idx):
                lo = int(ep_off[src_ep])
                hi = lo + int(ep_len[src_ep])
                n = hi - lo
                for k, dset in ds.items():
                    if k in _EPISODE_IDX_ALIASES:
                        dset[row_ptr : row_ptr + n] = new_ep  # re-index
                    else:
                        dset[row_ptr : row_ptr + n] = f[k][lo:hi]
                ep_len_out[new_ep] = n
                ep_off_out[new_ep] = row_ptr
                row_ptr += n

    logging.success(f'wrote {dst} ({kept_eps} eps / {kept_rows} rows)')
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    ap.add_argument(
        'dataset_name',
        help='path to source .h5, e.g. car_racing/heuristic_v0/combined',
    )
    ap.add_argument(
        '--out',
        default=None,
        help='output name (default: <stem>_filtered.h5 next to source)',
    )
    ap.add_argument(
        '--min-final-reward',
        type=float,
        default=-50.0,
        help='drop eps whose last-step reward <= this '
        '(default: -50, catches -100 death penalty)',
    )
    ap.add_argument(
        '--min-cumulative',
        type=float,
        default=float('-inf'),
        help='drop eps whose cumulative reward < this '
        '(default: -inf, no filter)',
    )
    args = ap.parse_args()

    src = _resolve_path(args.dataset_name)
    if args.out:
        dst = Path(args.out)
        if not dst.is_absolute():
            dst = src.parent / dst
        if not dst.suffix:
            dst = dst.with_suffix('.h5')
    else:
        dst = src.with_name(f'{src.stem}_filtered.h5')

    filter_dataset(src, dst, args.min_final_reward, args.min_cumulative)


if __name__ == '__main__':
    main()
