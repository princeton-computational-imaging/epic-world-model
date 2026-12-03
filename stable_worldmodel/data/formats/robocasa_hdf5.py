"""RoboCasa HDF5 format: read-only reader for GR00T/cosmos-style RoboCasa
demonstration files (``data/demo_<i>`` groups, JPEG-encoded camera streams).

This is a *different* on-disk layout from the native
:mod:`stable_worldmodel.data.formats.hdf5` format: episodes live in
per-demo groups instead of flat ``ep_len``/``ep_offset``-indexed columns,
and pixel observations are stored as per-frame JPEG bytes rather than raw
arrays. There is no writer — these files are produced by an external
conversion pipeline and only ever read here.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from loguru import logger as logging
from PIL import Image
from torchvision.io import ImageReadMode, decode_jpeg

from stable_worldmodel.data.dataset import Dataset
from stable_worldmodel.data.format import Format, register_format


class RoboCasaHDF5Dataset(Dataset):
    """Dataset loading from a RoboCasa-style demo HDF5 file.

    Episodes are stored as ``data/demo_<i>`` groups (each with an
    ``actions``, ``robot_states``, and ``obs/{camera}_rgb_jpeg`` dataset,
    plus a ``task_description`` group attribute) rather than the native
    format's flat, ``ep_len``/``ep_offset``-indexed columns. The file
    handle is opened lazily per-worker, so DataLoader multiprocessing is
    supported.

    Args:
        path: Path to the ``.h5``/``.hdf5`` file.
        camera: Short camera name (e.g. ``'robot0_agentview_left'``),
            resolved to the HDF5 key ``obs/{camera}_rgb_jpeg``.
        action_dims: ``None`` loads all 12 action dims; an ``int`` keeps
            the first ``k`` dims (``actions[:, :k]``); a list of ints
            selects those dims (``actions[:, dims]``).
        keys_to_load: Columns exposed by ``__getitem__``/``load_episode``.
            Defaults to ``['pixels', 'action', 'proprio']``.
        keys_to_cache: Columns to eagerly materialize into a flat,
            in-memory array spanning all episodes.
        frameskip: Stride between observation samples.
        num_steps: Number of observation steps per sample.
        transform: Optional dict-in / dict-out transform applied per
            sample.
    """

    def __init__(
        self,
        path: str | Path,
        camera: str = 'robot0_agentview_left',
        action_dims: int | list[int] | None = None,
        keys_to_load: list[str] | None = None,
        keys_to_cache: list[str] | None = None,
        frameskip: int = 1,
        num_steps: int = 1,
        transform: Callable[[dict], dict] | None = None,
    ) -> None:
        self.h5_path = Path(path)
        self.camera = camera
        self.action_dims = action_dims
        self._keys = keys_to_load or ['pixels', 'action', 'proprio']
        self.h5_file: h5py.File | None = None
        self._cache: dict[str, np.ndarray] = {}
        self._flat_cache: dict[str, np.ndarray] = {}

        with self._open_h5() as f:
            num_demos = self._read_num_demos(f)

            lengths = np.empty(num_demos, dtype=np.int64)
            task_descriptions: list[str] = []
            available_cameras: list[str] = []

            for i in range(num_demos):
                grp = f[f'data/demo_{i}']
                lengths[i] = grp['actions'].shape[0]
                task_descriptions.append(
                    self._decode_str(grp.attrs.get('task_description', ''))
                )
                if i == 0:
                    available_cameras = [
                        k[: -len('_rgb_jpeg')]
                        for k in grp['obs'].keys()
                        if k.endswith('_rgb_jpeg')
                    ]

            if camera not in available_cameras:
                raise ValueError(
                    f'camera {camera!r} not found in {self.h5_path}; '
                    f'available cameras: {sorted(available_cameras)}'
                )

            self._task_descriptions = np.array(task_descriptions, dtype=object)

            offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(
                np.int64
            )

            for key in keys_to_cache or []:
                self._cache[key] = self._build_flat_column(f, key, num_demos)
                logging.info(f"Cached '{key}' from '{self.h5_path}'")

        super().__init__(lengths, offsets, frameskip, num_steps, transform)

    # -- setup helpers -----------------------------------------------

    @staticmethod
    def _decode_str(val) -> str:
        return val.decode() if isinstance(val, bytes) else val

    @classmethod
    def _read_num_demos(cls, f: h5py.File) -> int:
        if 'num_demos' in f.attrs:
            return int(cls._decode_str(f.attrs['num_demos']))
        return sum(1 for k in f['data'].keys() if k.startswith('demo_'))

    def _build_flat_column(
        self, f: h5py.File, key: str, num_demos: int
    ) -> np.ndarray:
        if key == 'action':
            parts = [
                self._select_action_dims(f[f'data/demo_{i}/actions'][:])
                for i in range(num_demos)
            ]
        elif key == 'proprio':
            parts = [
                f[f'data/demo_{i}/robot_states'][:] for i in range(num_demos)
            ]
        else:
            raise NotImplementedError(
                f"caching column '{key}' is not supported; only "
                "'action'/'proprio' can be cached"
            )
        return np.concatenate(parts, axis=0)

    def _select_action_dims(self, actions: np.ndarray) -> np.ndarray:
        if self.action_dims is None:
            return actions
        if isinstance(self.action_dims, int):
            return actions[:, : self.action_dims]
        return actions[:, self.action_dims]

    # -- lazy per-worker file handle -----------------------------------

    def _open_h5(self) -> h5py.File:
        return h5py.File(
            self.h5_path, 'r', swmr=True, rdcc_nbytes=256 * 1024 * 1024
        )

    def _open(self) -> None:
        if self.h5_file is None:
            self.h5_file = self._open_h5()

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state['h5_file'] = None
        return state

    @property
    def column_names(self) -> list[str]:
        return list(self._keys)

    # -- slice loading --------------------------------------------------

    def _decode_jpegs(self, jpeg_bytes: np.ndarray) -> torch.Tensor:
        # Hot path (per-sample, per-worker) — the JPEG decode is this
        # dataloader's CPU bottleneck. torchvision's libjpeg-turbo decoder
        # is ~1.4x faster than PIL->numpy here and returns a CHW uint8
        # tensor directly (no numpy roundtrip / permute). Output is
        # byte-identical to the previous PIL path (both use libjpeg-turbo;
        # verified max abs pixel diff 0 on the NavigateKitchen frames).
        # `ImageReadMode.RGB` guarantees 3 channels, matching the old
        # `np.asarray(Image.open(...))` RGB behavior.
        frames = [
            decode_jpeg(
                torch.frombuffer(bytearray(b), dtype=torch.uint8),
                mode=ImageReadMode.RGB,
            )
            for b in jpeg_bytes
        ]
        return torch.stack(frames, dim=0)

    def _load_slice(self, ep_idx: int, start: int, end: int) -> dict:
        self._open()
        grp = self.h5_file[f'data/demo_{ep_idx}']
        steps: dict = {}

        for col in self._keys:
            if col in self._cache:
                g_start = self.offsets[ep_idx] + start
                g_end = self.offsets[ep_idx] + end
                data = self._cache[col][g_start:g_end]
                if col != 'action':
                    data = data[:: self.frameskip]
                steps[col] = torch.from_numpy(data)
                continue

            if col == 'pixels':
                jpeg_bytes = grp[f'obs/{self.camera}_rgb_jpeg'][start:end]
                jpeg_bytes = jpeg_bytes[:: self.frameskip]
                steps[col] = self._decode_jpegs(jpeg_bytes)
            elif col == 'action':
                data = grp['actions'][start:end]
                data = self._select_action_dims(data)
                steps[col] = torch.from_numpy(
                    np.ascontiguousarray(data, dtype=np.float32)
                )
            elif col == 'proprio':
                data = grp['robot_states'][start:end][:: self.frameskip]
                steps[col] = torch.from_numpy(
                    np.ascontiguousarray(data, dtype=np.float32)
                )
            elif col == 'task_description':
                steps[col] = self._task_descriptions[ep_idx]
            elif col in ('episode_idx', 'ep_idx'):
                n = len(range(start, end, self.frameskip))
                steps[col] = torch.full((n,), ep_idx, dtype=torch.int64)
            elif col == 'step_idx':
                steps[col] = torch.arange(
                    start, end, self.frameskip, dtype=torch.int64
                )
            else:
                raise KeyError(f"column '{col}' not found in {self.h5_path}")

        return self.transform(steps) if self.transform else steps

    # -- column-level access ---------------------------------------------

    def get_col_data(self, col: str) -> np.ndarray:
        if col in self._cache:
            return self._cache[col]
        if col in self._flat_cache:
            return self._flat_cache[col]

        if col in ('action', 'proprio'):
            self._open()
            num_demos = len(self.lengths)
            data = self._build_flat_column(self.h5_file, col, num_demos)
            self._flat_cache[col] = data
            return data

        if col in ('episode_idx', 'ep_idx'):
            data = np.repeat(
                np.arange(len(self.lengths), dtype=np.int64), self.lengths
            )
            self._flat_cache[col] = data
            return data

        if col == 'step_idx':
            data = np.concatenate(
                [np.arange(int(n), dtype=np.int64) for n in self.lengths]
            )
            self._flat_cache[col] = data
            return data

        if col == 'task_description':
            data = np.repeat(self._task_descriptions, self.lengths)
            self._flat_cache[col] = data
            return data

        if col == 'pixels':
            raise NotImplementedError(
                'pixels are JPEG-encoded; flat loading/caching not supported'
            )

        raise KeyError(f"column '{col}' not found in {self.h5_path}")

    def get_dim(self, col: str) -> int:
        data = self.get_col_data(col)
        return int(np.prod(data.shape[1:])) if data.ndim > 1 else 1

    def get_row_data(self, row_idx: int | list[int]) -> dict:
        self._open()
        rows = [row_idx] if isinstance(row_idx, int) else list(row_idx)

        out_rows: list[dict] = []
        for row in rows:
            ep_idx = int(np.searchsorted(self.offsets, row, side='right') - 1)
            local_idx = row - int(self.offsets[ep_idx])
            grp = self.h5_file[f'data/demo_{ep_idx}']

            row_out = {}
            for col in self._keys:
                if col == 'pixels':
                    jpeg = grp[f'obs/{self.camera}_rgb_jpeg'][local_idx]
                    row_out[col] = np.asarray(Image.open(io.BytesIO(jpeg)))
                elif col == 'action':
                    data = grp['actions'][local_idx]
                    row_out[col] = self._select_action_dims(data[None, :])[0]
                elif col == 'proprio':
                    row_out[col] = grp['robot_states'][local_idx]
                elif col == 'task_description':
                    row_out[col] = self._task_descriptions[ep_idx]
                elif col in ('episode_idx', 'ep_idx'):
                    row_out[col] = ep_idx
                elif col == 'step_idx':
                    row_out[col] = local_idx
                else:
                    raise KeyError(
                        f"column '{col}' not found in {self.h5_path}"
                    )
            out_rows.append(row_out)

        if isinstance(row_idx, int):
            return out_rows[0]
        return {k: np.stack([r[k] for r in out_rows]) for k in out_rows[0]}

    # `merge_col` is intentionally not overridden — inherits the base
    # class's `NotImplementedError` (read-only format, no writer).


@register_format
class RoboCasaHDF5(Format):
    name = 'robocasa_hdf5'

    @classmethod
    def detect(cls, path) -> bool:
        try:
            p = Path(path)
            if p.is_dir():
                candidates = sorted(p.glob('*.h5')) + sorted(p.glob('*.hdf5'))
                if len(candidates) != 1:
                    return False
                p = candidates[0]
            elif p.suffix not in ('.h5', '.hdf5'):
                return False

            if not p.is_file():
                return False

            with h5py.File(p, 'r') as f:
                if 'ep_len' in f:
                    return False
                return 'data' in f and 'demo_0' in f['data']
        except Exception:
            return False

    @classmethod
    def open_reader(cls, path, **kwargs) -> RoboCasaHDF5Dataset:
        p = Path(path)
        if p.is_dir():
            files = sorted(p.glob('*.h5')) + sorted(p.glob('*.hdf5'))
            if not files:
                raise FileNotFoundError(f'No .h5/.hdf5 file in {p}')
            if len(files) > 1:
                raise ValueError(
                    f'Ambiguous dataset: multiple HDF5 files in {p}. '
                    'Pass the file directly.'
                )
            p = files[0]
        return RoboCasaHDF5Dataset(path=p, **kwargs)


__all__ = ['RoboCasaHDF5', 'RoboCasaHDF5Dataset']
