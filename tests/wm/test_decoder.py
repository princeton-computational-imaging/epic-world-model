"""Tests for the latent-to-pixel decoders.

Covers `CLSTokenDecoder` (CLS-token latents, `(B, D)` / `(B, T, D)`)
and `PatchTokenDecoder` (patch latents, `(B, P, D)` / `(B, T, P, D)`),
using tiny dims on CPU.
"""

import torch

from stable_worldmodel.wm.decoder import CLSTokenDecoder, PatchTokenDecoder

EMBED_DIM = 8
BASE_CHANNELS = 16
B, T = 2, 3
NUM_PATCHES = 4  # perfect square -> grid = 2


def test_cls_token_decoder_forward_2d():
    """(B, D) latents decode to (B, 3, img_size, img_size), values finite."""
    torch.manual_seed(0)
    img_size = 32
    decoder = CLSTokenDecoder(
        embed_dim=EMBED_DIM,
        img_size=img_size,
        base_channels=BASE_CHANNELS,
    )
    z = torch.randn(B, EMBED_DIM)
    out = decoder(z)
    assert out.shape == (B, 3, img_size, img_size)
    assert torch.isfinite(out).all()


def test_cls_token_decoder_forward_3d():
    """(B, T, D) latents decode to (B, T, 3, img_size, img_size)."""
    torch.manual_seed(0)
    img_size = 32
    decoder = CLSTokenDecoder(
        embed_dim=EMBED_DIM,
        img_size=img_size,
        base_channels=BASE_CHANNELS,
    )
    z = torch.randn(B, T, EMBED_DIM)
    out = decoder(z)
    assert out.shape == (B, T, 3, img_size, img_size)
    assert torch.isfinite(out).all()


def test_cls_token_decoder_native_resolution_skips_interpolation():
    """img_size matching the natural 7 * 2**5 output needs no resize."""
    torch.manual_seed(0)
    decoder = CLSTokenDecoder(
        embed_dim=EMBED_DIM,
        img_size=224,
        base_channels=BASE_CHANNELS,
    )
    z = torch.randn(B, EMBED_DIM)
    out = decoder(z)
    assert out.shape == (B, 3, 224, 224)
    assert torch.isfinite(out).all()


def test_patch_token_decoder_forward_3d():
    """(B, P, D) latents decode to (B, 3, img_size, img_size)."""
    torch.manual_seed(0)
    img_size = 16
    decoder = PatchTokenDecoder(
        embed_dim=EMBED_DIM,
        num_patches=NUM_PATCHES,
        img_size=img_size,
        base_channels=BASE_CHANNELS,
    )
    z = torch.randn(B, NUM_PATCHES, EMBED_DIM)
    out = decoder(z)
    assert out.shape == (B, 3, img_size, img_size)
    assert torch.isfinite(out).all()


def test_patch_token_decoder_forward_4d():
    """(B, T, P, D) latents decode to (B, T, 3, img_size, img_size)."""
    torch.manual_seed(0)
    img_size = 16
    decoder = PatchTokenDecoder(
        embed_dim=EMBED_DIM,
        num_patches=NUM_PATCHES,
        img_size=img_size,
        base_channels=BASE_CHANNELS,
    )
    z = torch.randn(B, T, NUM_PATCHES, EMBED_DIM)
    out = decoder(z)
    assert out.shape == (B, T, 3, img_size, img_size)
    assert torch.isfinite(out).all()


def test_patch_token_decoder_rejects_non_square_patch_count():
    """num_patches must be a perfect square (grid layout requirement)."""
    try:
        PatchTokenDecoder(embed_dim=EMBED_DIM, num_patches=5)
    except ValueError:
        pass
    else:
        raise AssertionError('expected ValueError for non-square patches')
