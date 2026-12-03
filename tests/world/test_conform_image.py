"""Unit tests for ``_conform_dataset_image``."""

import numpy as np

from stable_worldmodel.world.world import _conform_dataset_image


ENV_HWC = (32, 32, 3)


def test_uint8_chw_resized_to_env_hwc():
    arr = np.random.randint(0, 255, size=(4, 3, 64, 64), dtype=np.uint8)
    out = _conform_dataset_image(arr, ENV_HWC)
    assert out.shape == (4, *ENV_HWC)
    assert out.dtype == np.uint8


def test_uint8_hwc_resized_to_env_hwc():
    arr = np.random.randint(0, 255, size=(4, 64, 64, 3), dtype=np.uint8)
    out = _conform_dataset_image(arr, ENV_HWC)
    assert out.shape == (4, *ENV_HWC)
    assert out.dtype == np.uint8


def test_matching_shape_passthrough():
    arr = np.random.randint(0, 255, size=(4, *ENV_HWC), dtype=np.uint8)
    out = _conform_dataset_image(arr, ENV_HWC)
    np.testing.assert_array_equal(out, arr)


def test_matching_chw_only_transposed():
    arr = np.random.randint(0, 255, size=(4, 3, 32, 32), dtype=np.uint8)
    out = _conform_dataset_image(arr, ENV_HWC)
    np.testing.assert_array_equal(out, np.moveaxis(arr, 1, -1))


def test_non_image_column_passthrough():
    arr = np.random.randn(4, 7).astype(np.float32)
    out = _conform_dataset_image(arr, ENV_HWC)
    assert out is arr


def test_float_image_passthrough():
    arr = np.random.rand(4, 64, 64, 3).astype(np.float32)
    out = _conform_dataset_image(arr, ENV_HWC)
    assert out is arr


def test_grayscale_passthrough():
    arr = np.random.randint(0, 255, size=(4, 64, 64, 1), dtype=np.uint8)
    out = _conform_dataset_image(arr, ENV_HWC)
    assert out is arr
