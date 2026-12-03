"""Image decoders for frozen world-model latents.

`CLSTokenDecoder` consumes `(B, D)` or `(B, T, D)` latents produced by
LeWM / LeWM_FM / PLDM (`info['emb']` — CLS-token projection).

`PatchTokenDecoder` consumes `(B, P, D)` or `(B, T, P, D)` latents
produced by PreJEPA (`info['pixels_embed']` — patch embeddings, before
the action/proprio tile concat).

Both output an image in the same ImageNet-normalized space the encoder
consumes. Denormalize at visualization time.
"""

from __future__ import annotations

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F


def _conv_block(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(in_c, out_c, kernel_size=4, stride=2, padding=1),
        nn.GroupNorm(min(8, out_c), out_c),
        nn.SiLU(),
    )


class CLSTokenDecoder(nn.Module):
    """Decode `(B, D)` or `(B, T, D)` CLS-token latents to images."""

    def __init__(
        self,
        embed_dim: int,
        img_size: int = 224,
        base_channels: int = 256,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.img_size = img_size
        self.base_channels = base_channels

        c = base_channels
        self.proj = nn.Linear(embed_dim, c * 7 * 7)
        # 7 -> 14 -> 28 -> 56 -> 112 -> 224 (5 ConvT stages)
        self.up = nn.Sequential(
            _conv_block(c, c),
            _conv_block(c, c // 2),
            _conv_block(c // 2, c // 4),
            _conv_block(c // 4, c // 8),
            nn.ConvTranspose2d(c // 8, 3, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        time_dim = z.dim() == 3
        if time_dim:
            B, T = z.shape[:2]
            z = rearrange(z, 'b t d -> (b t) d')
        x = self.proj(z).view(z.shape[0], self.base_channels, 7, 7)
        x = self.up(x)
        if x.shape[-1] != self.img_size:
            x = F.interpolate(
                x,
                size=(self.img_size, self.img_size),
                mode='bilinear',
                align_corners=False,
            )
        if time_dim:
            x = rearrange(x, '(b t) c h w -> b t c h w', b=B, t=T)
        return x


class PatchTokenDecoder(nn.Module):
    """Decode `(B, P, D)` or `(B, T, P, D)` patch latents to images."""

    def __init__(
        self,
        embed_dim: int,
        num_patches: int,
        img_size: int = 224,
        base_channels: int = 256,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patches = num_patches
        self.img_size = img_size
        self.base_channels = base_channels

        grid = int(round(num_patches**0.5))
        if grid * grid != num_patches:
            raise ValueError(
                f'num_patches={num_patches} must be a perfect square'
            )
        self.grid = grid

        c = base_channels
        self.patch_proj = nn.Conv2d(embed_dim, c, kernel_size=1)
        # grid -> grid*2^4 (e.g. 16 -> 256); interpolate down to img_size.
        self.up = nn.Sequential(
            _conv_block(c, c // 2),
            _conv_block(c // 2, c // 4),
            _conv_block(c // 4, c // 8),
            nn.ConvTranspose2d(c // 8, 3, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        time_dim = z.dim() == 4
        if time_dim:
            B, T = z.shape[:2]
            z = rearrange(z, 'b t p d -> (b t) p d')
        x = rearrange(z, 'b (h w) d -> b d h w', h=self.grid, w=self.grid)
        x = self.patch_proj(x)
        x = self.up(x)
        if x.shape[-1] != self.img_size:
            x = F.interpolate(
                x,
                size=(self.img_size, self.img_size),
                mode='bilinear',
                align_corners=False,
            )
        if time_dim:
            x = rearrange(x, '(b t) c h w -> b t c h w', b=B, t=T)
        return x


__all__ = ['CLSTokenDecoder', 'PatchTokenDecoder']
