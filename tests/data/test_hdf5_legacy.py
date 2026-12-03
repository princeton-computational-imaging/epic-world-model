"""Tests for HDF5Dataset's handling of legacy datasets that predate the
`episode_idx`/`step_idx` columns — e.g. `labmaze/bfs_v0/combined.h5`,
written by the old collection pipeline before those columns existed.

Legacy files only carry `ep_len`/`ep_offset` metadata plus arbitrary data
columns (observation, action, ...). `HDF5Dataset` must still be loadable via
`swm.data.load_dataset` and iterable for training, and must be able to
synthesize `episode_idx`/`ep_idx`/`step_idx` on demand from `ep_len`/
`ep_offset` rather than raising a bare h5py `KeyError`.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.data import HDF5Dataset


@pytest.fixture
def legacy_h5_file(tmp_path):
    """Build a tiny synthetic legacy `.h5` file: `ep_len`/`ep_offset`
    metadata and data columns only — no `episode_idx`/`ep_idx`/`step_idx`.
    """
    h5_path = tmp_path / 'combined.h5'

    ep_lengths = [3, 5]
    ep_offsets = [0, 3]
    total_steps = sum(ep_lengths)

    with h5py.File(h5_path, 'w') as f:
        f.create_dataset('ep_len', data=np.array(ep_lengths))
        f.create_dataset('ep_offset', data=np.array(ep_offsets))
        f.create_dataset(
            'observation',
            data=np.random.rand(total_steps, 4).astype(np.float32),
        )
        f.create_dataset(
            'action', data=np.random.rand(total_steps, 2).astype(np.float32)
        )

    return h5_path


def test_load_dataset_loads_legacy_file(legacy_h5_file):
    """swm.data.load_dataset must load a legacy file lacking index cols."""
    dataset = swm.data.load_dataset(str(legacy_h5_file))

    assert isinstance(dataset, HDF5Dataset)
    assert list(dataset.lengths) == [3, 5]
    assert set(dataset.column_names) == {'observation', 'action'}


def test_legacy_dataset_is_iterable(legacy_h5_file):
    """The dataset must remain iterable for training even without the
    explicit index columns."""
    dataset = swm.data.load_dataset(str(legacy_h5_file))

    assert len(dataset) > 0
    sample = dataset[0]
    assert 'observation' in sample
    assert 'action' in sample


@pytest.mark.parametrize('alias', ['episode_idx', 'ep_idx'])
def test_get_col_data_synthesizes_episode_idx(legacy_h5_file, alias):
    dataset = HDF5Dataset(path=legacy_h5_file)

    episode_idx = dataset.get_col_data(alias)

    np.testing.assert_array_equal(
        episode_idx, np.array([0, 0, 0, 1, 1, 1, 1, 1])
    )


def test_get_col_data_synthesizes_step_idx(legacy_h5_file):
    dataset = HDF5Dataset(path=legacy_h5_file)

    step_idx = dataset.get_col_data('step_idx')

    np.testing.assert_array_equal(step_idx, np.array([0, 1, 2, 0, 1, 2, 3, 4]))


def test_get_col_data_unknown_column_raises(legacy_h5_file):
    dataset = HDF5Dataset(path=legacy_h5_file)

    with pytest.raises(KeyError):
        dataset.get_col_data('does_not_exist')


def test_get_row_data_returns_synthesized_indices(legacy_h5_file):
    """When explicitly requested via `keys_to_load`, `get_row_data` must
    return the synthesized episode/step indices alongside real columns."""
    dataset = HDF5Dataset(
        path=legacy_h5_file,
        keys_to_load=['observation', 'episode_idx', 'step_idx'],
    )

    row = dataset.get_row_data([0, 3, 4])

    np.testing.assert_array_equal(row['episode_idx'], np.array([0, 1, 1]))
    np.testing.assert_array_equal(row['step_idx'], np.array([0, 0, 1]))
    assert row['observation'].shape == (3, 4)


def test_get_row_data_unknown_column_raises(legacy_h5_file):
    """A key that is neither stored in the file nor synthesizable must
    raise a KeyError instead of being silently omitted."""
    dataset = HDF5Dataset(
        path=legacy_h5_file,
        keys_to_load=['observation', 'does_not_exist'],
    )

    with pytest.raises(KeyError, match="'does_not_exist' not found"):
        dataset.get_row_data([0, 1])


def test_get_row_data_serves_merged_columns_from_cache(legacy_h5_file):
    """Merged (cache-only) columns must be returned by `get_row_data`,
    not mistaken for unknown columns."""
    dataset = HDF5Dataset(path=legacy_h5_file)
    dataset.merge_col(['observation', 'action'], 'obs_act')

    row = dataset.get_row_data([0, 3])

    assert row['obs_act'].shape == (2, 6)


def test_load_episode_works_on_legacy_dataset(legacy_h5_file):
    """`load_episode` (used by `convert`/`merge`) must work end-to-end on a
    legacy dataset, independent of the synthesized index columns."""
    dataset = HDF5Dataset(path=legacy_h5_file)

    ep0 = dataset.load_episode(0)
    ep1 = dataset.load_episode(1)

    assert ep0['observation'].shape[0] == 3
    assert ep1['observation'].shape[0] == 5
