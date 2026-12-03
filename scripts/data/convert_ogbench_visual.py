"""Convert OGBench visual .npz datasets (pointmaze, antmaze, ...) to HDF5.

Works on any OGBench .npz with keys
``observations, actions, terminals, qpos, qvel``. Action and proprio
dimensions are inferred from the arrays. The written file carries the
canonical SWM columns (``pixels``, ``action``, ``proprio``) plus
``ep_len``/``ep_offset`` episode metadata (from which ``episode_idx`` and
``step_idx`` are synthesized at load time), so it loads directly through
``swm.data.load_dataset``.

Usage::

    python scripts/data/convert_ogbench_visual.py \
        data/visual-antmaze-giant-navigate-v0.npz \
        --name visual_antmaze/visual_giant_navigate_train

    python scripts/data/convert_ogbench_visual.py \
        data/visual-antmaze-giant-navigate-v0-val.npz \
        --name visual_antmaze/visual_giant_navigate_val \
        --export-video 2

    python scripts/data/convert_ogbench_visual.py \
        data/visual-pointmaze-medium-navigate-v0.npz \
        --name visual_pointmaze/visual_medium_navigate_train
"""

import argparse
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
from loguru import logger as logging

from stable_worldmodel.data.utils import get_cache_dir


def convert(npz_path: str, name: str, cache_dir: str | None = None) -> Path:
    """Convert an OGBench visual .npz file to HDF5.

    Args:
        npz_path: Path to the source .npz file.
        name: Dataset name (e.g. 'visual_antmaze/visual_giant_navigate').
        cache_dir: Override for the cache directory.

    Returns:
        Path to the written .h5 file.
    """
    logging.info(f'Loading {npz_path}')
    data = np.load(npz_path)

    obs = data['observations']
    act = data['actions'].copy()
    qpos = data['qpos']
    qvel = data['qvel']
    terminals = data['terminals']

    # Episode boundaries
    term_indices = np.where(terminals)[0]
    if len(term_indices) == 0:
        raise ValueError(
            f'{npz_path} contains no terminal steps: cannot infer episode '
            'boundaries. Expected a "terminals" array with at least one '
            'nonzero entry.'
        )
    ep_ends = term_indices + 1
    ep_starts = np.concatenate([[0], term_indices[:-1] + 1])
    ep_lengths = (ep_ends - ep_starts).astype(np.int32)
    ep_offsets = np.concatenate([[0], np.cumsum(ep_lengths[:-1])]).astype(
        np.int64
    )

    num_eps = len(ep_lengths)
    total_steps = int(ep_lengths.sum())
    logging.info(
        f'{num_eps} episodes, {total_steps} total steps, '
        f'ep_len range [{ep_lengths.min()}, {ep_lengths.max()}]'
    )

    # Set last action of each episode to NaN (repo convention)
    act[term_indices] = np.nan

    # Concatenate qpos and qvel into proprio
    proprio = np.concatenate([qpos, qvel], axis=-1)

    # Write HDF5
    datasets_dir = get_cache_dir(cache_dir, sub_folder='datasets')
    h5_path = datasets_dir / f'{name}.h5'
    h5_path.parent.mkdir(parents=True, exist_ok=True)

    logging.info(f'Writing {h5_path}')
    blosc = hdf5plugin.Blosc(
        cname='lz4', clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE
    )
    with h5py.File(
        str(h5_path),
        'w',
        libver='latest',
        fs_strategy='page',
        fs_page_size=4 * 1024 * 1024,
    ) as f:
        f.create_dataset(
            'pixels',
            data=obs[:total_steps],
            dtype=np.uint8,
            chunks=(min(100, total_steps),) + obs.shape[1:],
            **blosc,
        )
        f.create_dataset(
            'action',
            data=act[:total_steps],
            dtype=np.float32,
            chunks=(min(1000, total_steps), act.shape[1]),
        )
        f.create_dataset(
            'proprio',
            data=proprio[:total_steps],
            dtype=np.float32,
            chunks=(min(1000, total_steps), proprio.shape[1]),
        )
        f.create_dataset('ep_len', data=ep_lengths)
        f.create_dataset('ep_offset', data=ep_offsets)

    size_gb = h5_path.stat().st_size / 1e9
    logging.info(f'Done — wrote {h5_path} ({size_gb:.2f} GB)')
    return h5_path


def export_video(
    npz_path: str, num_episodes: int = 2, output_dir: str = 'data'
) -> list[Path]:
    """Export episode videos from an OGBench visual .npz file.

    Args:
        npz_path: Path to the source .npz file.
        num_episodes: Number of episodes to export.
        output_dir: Directory to save the videos.

    Returns:
        List of paths to the exported video files.
    """
    import imageio.v3 as iio
    from PIL import Image

    logging.info(f'Exporting {num_episodes} video(s) from {npz_path}')
    data = np.load(npz_path)
    obs = data['observations']
    terminals = np.where(data['terminals'])[0]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(npz_path).stem

    paths = []
    for ep_idx in range(min(num_episodes, len(terminals))):
        ep_start = 0 if ep_idx == 0 else terminals[ep_idx - 1] + 1
        ep_end = terminals[ep_idx] + 1
        frames = obs[ep_start:ep_end]

        # Upscale for visibility (64x64 → 256x256)
        upscaled = []
        for frame in frames[::2]:  # subsample for shorter video
            img = Image.fromarray(frame).resize((256, 256), Image.NEAREST)
            upscaled.append(np.array(img))

        out_path = out_dir / f'{stem}_ep{ep_idx}.mp4'
        iio.imwrite(str(out_path), np.stack(upscaled), fps=30)
        logging.info(f'Saved {out_path} ({len(upscaled)} frames)')
        paths.append(out_path)

    return paths


def main():
    parser = argparse.ArgumentParser(
        description='Convert OGBench visual .npz to HDF5'
    )
    parser.add_argument('npz_path', help='Path to the .npz file')
    parser.add_argument(
        '--name',
        required=True,
        help=(
            'Dataset name (e.g. visual_antmaze/visual_giant_navigate_train)'
        ),
    )
    parser.add_argument(
        '--cache-dir',
        default=None,
        help='Override cache directory',
    )
    parser.add_argument(
        '--export-video',
        type=int,
        default=0,
        metavar='N',
        help='Export N episode videos alongside conversion',
    )
    args = parser.parse_args()

    convert(args.npz_path, args.name, args.cache_dir)

    if args.export_video > 0:
        export_video(args.npz_path, args.export_video)


if __name__ == '__main__':
    main()
