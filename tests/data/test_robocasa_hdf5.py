"""Tests for the read-only `robocasa_hdf5` format reader.

RoboCasa demo files (GR00T/cosmos-style conversion) use a different
on-disk layout from the native `hdf5` format: per-demo `data/demo_<i>`
groups with JPEG-encoded camera streams, instead of flat
`ep_len`/`ep_offset`-indexed columns. These tests build a tiny synthetic
fixture matching that layout and exercise detection, window shapes,
camera/action-dims selection, caching, pickling, and episode loading.
"""

from __future__ import annotations

import io
import pickle

import h5py
import numpy as np
import pytest
import torch
from PIL import Image

import stable_worldmodel as swm
from stable_worldmodel.data import HDF5Dataset
from stable_worldmodel.data.formats.robocasa_hdf5 import (
    RoboCasaHDF5,
    RoboCasaHDF5Dataset,
)


CAMERAS = ('robot0_agentview_left', 'robot0_agentview_right')
EP_LENGTHS = (12, 15, 11)


def _make_jpeg(rng: np.random.Generator, size: int = 8) -> bytes:
    arr = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format='JPEG')
    return buf.getvalue()


@pytest.fixture
def robocasa_h5_file(tmp_path):
    """Build a tiny synthetic RoboCasa-style demo HDF5 file: root attr
    `num_demos`, per-demo `data/demo_<i>` groups with a `task_description`
    attr, `actions (T,12)`, `robot_states (T,16)`, and two JPEG-encoded
    camera streams (real JPEG bytes via PIL).

    Frames are stored as a vlen-``uint8`` object dataset (each element a
    1-D ``uint8`` array of raw JPEG bytes) — this matches the dtype used
    by the real RoboCasa cosmos/GR00T conversion files (verified by
    inspecting one directly: ``h5py.check_vlen_dtype(ds.dtype) ==
    np.uint8``, and ``ds[i]`` returns a ``numpy.ndarray``, not
    ``bytes``). A vlen-``bytes`` string dtype (``h5py.special_dtype(vlen=
    bytes)``) cannot round-trip real JPEG payloads: h5py's string
    converter rejects embedded NUL bytes, which JPEG payloads routinely
    contain.
    """
    path = tmp_path / 'navigate_kitchen.hdf5'
    rng = np.random.default_rng(0)
    dt = h5py.special_dtype(vlen=np.dtype('uint8'))

    with h5py.File(path, 'w') as f:
        f.attrs['num_demos'] = str(len(EP_LENGTHS))
        data_grp = f.create_group('data')
        for i, length in enumerate(EP_LENGTHS):
            grp = data_grp.create_group(f'demo_{i}')
            grp.attrs['task_description'] = f'Navigate to fixture {i}.'
            grp.create_dataset(
                'actions',
                data=rng.standard_normal((length, 12)).astype(np.float32),
            )
            grp.create_dataset(
                'robot_states',
                data=rng.standard_normal((length, 16)).astype(np.float32),
            )
            obs_grp = grp.create_group('obs')
            for cam in CAMERAS:
                jpegs = np.array(
                    [
                        np.frombuffer(_make_jpeg(rng), dtype=np.uint8)
                        for _ in range(length)
                    ],
                    dtype=object,
                )
                obs_grp.create_dataset(f'{cam}_rgb_jpeg', data=jpegs, dtype=dt)

    return path


@pytest.fixture
def native_h5_file(tmp_path):
    """A minimal swm-native flat HDF5 file (top-level `ep_len`/`ep_offset`)
    used to confirm `robocasa_hdf5.detect` declines it and the format
    registration-order change doesn't regress native HDF5 resolution.
    """
    path = tmp_path / 'native.h5'
    rng = np.random.default_rng(1)
    with h5py.File(path, 'w') as f:
        f.create_dataset('ep_len', data=np.array([4, 6]))
        f.create_dataset('ep_offset', data=np.array([0, 4]))
        f.create_dataset(
            'action', data=rng.standard_normal((10, 2)).astype(np.float32)
        )
    return path


# ─── detect / registration ordering ────────────────────────────────────────


class TestDetect:
    def test_detects_robocasa_fixture(self, robocasa_h5_file):
        assert RoboCasaHDF5.detect(robocasa_h5_file) is True

    def test_rejects_native_flat_file(self, native_h5_file):
        assert RoboCasaHDF5.detect(native_h5_file) is False

    def test_detect_rejects_missing_data_group(self, tmp_path):
        path = tmp_path / 'empty.h5'
        with h5py.File(path, 'w') as f:
            f.create_dataset('nothing', data=np.zeros(3))
        assert RoboCasaHDF5.detect(path) is False

    def test_detect_never_raises_on_garbage(self, tmp_path):
        path = tmp_path / 'garbage.h5'
        path.write_bytes(b'not an hdf5 file')
        assert RoboCasaHDF5.detect(path) is False

    def test_load_dataset_autodetects_robocasa(self, robocasa_h5_file):
        ds = swm.data.load_dataset(str(robocasa_h5_file))
        assert isinstance(ds, RoboCasaHDF5Dataset)

    def test_load_dataset_autodetects_native(self, native_h5_file):
        ds = swm.data.load_dataset(str(native_h5_file))
        assert isinstance(ds, HDF5Dataset)


# ─── windows / shapes ───────────────────────────────────────────────────────


class TestWindows:
    def test_shapes_with_num_steps_and_frameskip(self, robocasa_h5_file):
        ds = RoboCasaHDF5Dataset(
            path=robocasa_h5_file, num_steps=3, frameskip=2
        )
        item = ds[0]
        assert item['pixels'].shape == (3, 3, 8, 8)
        assert item['pixels'].dtype == torch.uint8
        assert item['action'].shape == (3, 2 * 12)
        assert item['proprio'].shape == (3, 16)

    def test_clip_count_matches_span(self, robocasa_h5_file):
        ds = RoboCasaHDF5Dataset(
            path=robocasa_h5_file, num_steps=3, frameskip=2
        )
        span = 3 * 2
        expected = sum(max(0, t - span + 1) for t in EP_LENGTHS)
        assert len(ds) == expected


# ─── camera selection ───────────────────────────────────────────────────────


class TestCamera:
    def test_alternate_camera(self, robocasa_h5_file):
        ds = RoboCasaHDF5Dataset(
            path=robocasa_h5_file, camera='robot0_agentview_right'
        )
        item = ds[0]
        assert item['pixels'].shape == (1, 3, 8, 8)

    def test_bogus_camera_raises(self, robocasa_h5_file):
        with pytest.raises(ValueError, match='available cameras'):
            RoboCasaHDF5Dataset(path=robocasa_h5_file, camera='does_not_exist')


# ─── action_dims ────────────────────────────────────────────────────────────


class TestActionDims:
    def test_int_slice(self, robocasa_h5_file):
        ds = RoboCasaHDF5Dataset(path=robocasa_h5_file, action_dims=7)
        item = ds[0]
        assert item['action'].shape == (1, 7)
        assert ds.get_dim('action') == 7

    def test_list_slice(self, robocasa_h5_file):
        ds = RoboCasaHDF5Dataset(
            path=robocasa_h5_file, action_dims=[0, 1, 2, 11]
        )
        item = ds[0]
        assert item['action'].shape == (1, 4)
        assert ds.get_dim('action') == 4


# ─── caching / column data ──────────────────────────────────────────────────


class TestColumnData:
    def test_cached_action_and_proprio(self, robocasa_h5_file):
        ds = RoboCasaHDF5Dataset(
            path=robocasa_h5_file, keys_to_cache=['action', 'proprio']
        )
        total = sum(EP_LENGTHS)
        assert ds.get_col_data('action').shape == (total, 12)
        assert ds.get_col_data('proprio').shape == (total, 16)

    def test_synthesized_episode_and_step_idx(self, robocasa_h5_file):
        ds = RoboCasaHDF5Dataset(path=robocasa_h5_file)

        expected_ep = np.repeat(np.arange(len(EP_LENGTHS)), EP_LENGTHS)
        expected_step = np.concatenate([np.arange(t) for t in EP_LENGTHS])

        np.testing.assert_array_equal(
            ds.get_col_data('episode_idx'), expected_ep
        )
        np.testing.assert_array_equal(
            ds.get_col_data('step_idx'), expected_step
        )
        # Legacy alias.
        np.testing.assert_array_equal(ds.get_col_data('ep_idx'), expected_ep)

    def test_pixels_col_data_raises(self, robocasa_h5_file):
        ds = RoboCasaHDF5Dataset(path=robocasa_h5_file)
        with pytest.raises(NotImplementedError):
            ds.get_col_data('pixels')

    def test_unknown_column_raises(self, robocasa_h5_file):
        ds = RoboCasaHDF5Dataset(path=robocasa_h5_file)
        with pytest.raises(KeyError):
            ds.get_col_data('does_not_exist')


# ─── pickling / worker safety ───────────────────────────────────────────────


class TestPickle:
    def test_roundtrip_then_getitem(self, robocasa_h5_file):
        ds = RoboCasaHDF5Dataset(path=robocasa_h5_file)
        ds[0]  # opens the lazy file handle
        assert ds.h5_file is not None

        restored = pickle.loads(pickle.dumps(ds))
        assert restored.h5_file is None  # not carried across pickling

        item = restored[0]
        assert 'pixels' in item


# ─── episode loading / task_description ─────────────────────────────────────


class TestEpisodeLoading:
    def test_load_episode_full_length(self, robocasa_h5_file):
        ds = RoboCasaHDF5Dataset(path=robocasa_h5_file)
        ep1 = ds.load_episode(1)
        assert ep1['action'].shape[0] == EP_LENGTHS[1]
        assert ep1['proprio'].shape[0] == EP_LENGTHS[1]
        assert ep1['pixels'].shape[0] == EP_LENGTHS[1]

    def test_task_description_requires_explicit_request(
        self, robocasa_h5_file
    ):
        ds = RoboCasaHDF5Dataset(
            path=robocasa_h5_file,
            keys_to_load=['action', 'task_description'],
        )
        item = ds[0]
        assert item['task_description'] == 'Navigate to fixture 0.'
        assert (
            'task_description'
            not in RoboCasaHDF5Dataset(path=robocasa_h5_file).column_names
        )
