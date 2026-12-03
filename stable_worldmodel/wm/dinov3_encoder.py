"""Frozen DINOv3-ViT-S/16 encoder for LeWM / LeWM_FM.

Replaces the trained-from-scratch ViT-tiny (CLS + projector, 192-d) with a
FROZEN pretrained DINOv3-ViT-S/16 whose latent is the MEAN over its patch
tokens (384-d). In our diagnostics, meanpatch doubles the informative radius of
the GoalMSE planning cost (r* 1->2 m; beyond-1 m rho 0.08->0.31; 2-4 m gradient
SNR 0.06->0.49). Only the dynamics/predictor + projector + action encoder are
trained on top; the DINOv3 backbone stays frozen (no grads, eval mode).

Weights
-------
By default the backbone is the official Hugging Face release,
``facebook/dinov3-vits16-pretrain-lvd1689m``, loaded with
``DINOv3ViTModel.from_pretrained``. That repository is gated: accept the
DINOv3 licence on its model page and log in (``hf auth login``) before the
first download; afterwards it is served from the local HF cache.

For offline use, ``weights_path`` (or the ``DINOV3_WEIGHTS_PATH`` environment
variable) can point to a local copy instead: either a ``save_pretrained``
directory, or Meta's original ``dinov3_vits16_pretrain_lvd1689m-*.pth``. The
``.pth`` is remapped into ``transformers.DINOv3ViTModel`` with a strict,
mechanical key map (fused qkv -> q/k/v_proj with k-bias masked out per the
checkpoint's ``bias_mask``; ls{1,2}.gamma -> layer_scale{1,2}.lambda1;
storage_tokens -> register_tokens; RoPE inv_freq recomputed by HF), with zero
missing or unexpected keys. The result is bit-identical to the Hugging Face
release.

Checkpoints
-----------
The DINOv3 licence does not allow us to redistribute the backbone, so a frozen
encoder keeps it out of ``state_dict()``: checkpoints written with this code
hold only the trained modules, and ``load_state_dict`` restores the backbone
from the pretrained weights loaded at construction. Checkpoints that do
contain the backbone still load unchanged.

Token layout of DINOv3ViTModel.last_hidden_state (transformers 5.5.3):
    index 0            -> CLS token
    index 1..1+R       -> R register tokens (R = num_register_tokens = 4)
    index 1+R..        -> patch tokens (224/16 = 14x14 = 196 patches -> 201 total)
meanpatch = last_hidden_state[:, 1+R:, :].mean(dim=1)  (matches the diagnostic).
"""

import os
from collections import OrderedDict, namedtuple

import torch
from loguru import logger as logging
from torch import nn

# Official DINOv3-ViT-S/16 release on the Hugging Face Hub (gated).
HF_MODEL_ID = 'facebook/dinov3-vits16-pretrain-lvd1689m'

# Optional local copy of the weights, taken from the DINOV3_WEIGHTS_PATH
# environment variable so instantiate() can load offline. If it is unset or
# the path is missing, the builder loads HF_MODEL_ID from the Hub (which is
# itself offline once the model is in the local HF cache).
DEFAULT_WEIGHTS_PATH = os.environ.get('DINOV3_WEIGHTS_PATH')

# encode() reads only `.last_hidden_state[:, 0]`, so we return the reduced
# latent at token position 0 in a (B, 1, H) tensor -- zero change to encode().
_EncoderOutput = namedtuple('EncoderOutput', ['last_hidden_state'])


def _load_dinov3_vits16(
    weights_path: str | None, num_register_tokens: int = 4
):
    """Load the pretrained DINOv3-ViT-S/16 as a ``DINOv3ViTModel``.

    Uses ``weights_path`` when it exists (a ``save_pretrained`` directory or
    Meta's original ``.pth``) and the official Hub release otherwise.
    """
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    if not (weights_path and os.path.exists(weights_path)):
        if weights_path and weights_path != HF_MODEL_ID:
            logging.warning(
                f'DINOv3 weights not found at {weights_path}; '
                f'loading {HF_MODEL_ID} from the Hugging Face Hub instead.'
            )
        return _from_pretrained(HF_MODEL_ID, num_register_tokens)
    if os.path.isdir(weights_path):
        return _from_pretrained(weights_path, num_register_tokens)

    src = torch.load(weights_path, map_location='cpu')
    cfg = DINOv3ViTConfig(
        hidden_size=384,
        intermediate_size=1536,
        num_hidden_layers=12,
        num_attention_heads=6,
        patch_size=16,
        image_size=224,
        num_register_tokens=num_register_tokens,
    )
    model = DINOv3ViTModel(cfg)
    H = 384
    new = {}
    new['embeddings.cls_token'] = src['cls_token']
    new['embeddings.register_tokens'] = src['storage_tokens']
    new['embeddings.mask_token'] = src['mask_token'].reshape(1, 1, H)
    new['embeddings.patch_embeddings.weight'] = src['patch_embed.proj.weight']
    new['embeddings.patch_embeddings.bias'] = src['patch_embed.proj.bias']
    new['norm.weight'] = src['norm.weight']
    new['norm.bias'] = src['norm.bias']
    for i in range(12):
        s = f'blocks.{i}.'
        d = f'model.layer.{i}.'
        new[d + 'norm1.weight'] = src[s + 'norm1.weight']
        new[d + 'norm1.bias'] = src[s + 'norm1.bias']
        qkv_w = src[s + 'attn.qkv.weight']  # (3H, H)
        qkv_b = src[s + 'attn.qkv.bias']  # (3H,)
        mask = src[s + 'attn.qkv.bias_mask']  # (3H,) zeros out k bias
        qkv_b = qkv_b * mask
        new[d + 'attention.q_proj.weight'] = qkv_w[:H]
        new[d + 'attention.k_proj.weight'] = qkv_w[H : 2 * H]
        new[d + 'attention.v_proj.weight'] = qkv_w[2 * H :]
        new[d + 'attention.q_proj.bias'] = qkv_b[:H]
        new[d + 'attention.v_proj.bias'] = qkv_b[2 * H :]
        new[d + 'attention.o_proj.weight'] = src[s + 'attn.proj.weight']
        new[d + 'attention.o_proj.bias'] = src[s + 'attn.proj.bias']
        new[d + 'layer_scale1.lambda1'] = src[s + 'ls1.gamma']
        new[d + 'norm2.weight'] = src[s + 'norm2.weight']
        new[d + 'norm2.bias'] = src[s + 'norm2.bias']
        new[d + 'mlp.up_proj.weight'] = src[s + 'mlp.fc1.weight']
        new[d + 'mlp.up_proj.bias'] = src[s + 'mlp.fc1.bias']
        new[d + 'mlp.down_proj.weight'] = src[s + 'mlp.fc2.weight']
        new[d + 'mlp.down_proj.bias'] = src[s + 'mlp.fc2.bias']
        new[d + 'layer_scale2.lambda1'] = src[s + 'ls2.gamma']
    missing, unexpected = model.load_state_dict(new, strict=False)
    # RoPE inv_freq is a computed buffer (recomputed by HF) -- the only
    # tolerable "missing" key.
    missing = [k for k in missing if 'inv_freq' not in k and 'rope' not in k]
    assert not missing, f'MISSING: {missing}'
    assert not unexpected, f'UNEXPECTED: {unexpected}'
    return model


def _from_pretrained(name_or_path: str, num_register_tokens: int = 4):
    from transformers import DINOv3ViTModel

    model = DINOv3ViTModel.from_pretrained(name_or_path)
    found = model.config.num_register_tokens
    if found != num_register_tokens:
        raise ValueError(
            f'{name_or_path} has {found} register tokens, but '
            f'num_register_tokens={num_register_tokens} was requested.'
        )
    return model


class FrozenDINOv3Encoder(nn.Module):
    """Frozen DINOv3-ViT-S/16 backbone exposing an encode()-compatible surface.

    forward(pixels, **kwargs) -> namedtuple(last_hidden_state=(B, 1, 384)) where
    position 0 holds the mean-pooled patch-token latent. Extra kwargs
    (e.g. interpolate_pos_encoding=True passed by LeWM.encode) are ignored:
    DINOv3 uses RoPE and native 224x224 frames give exactly 196 patches, so no
    positional interpolation is needed.

    When ``freeze=True`` the backbone has requires_grad=False, runs under
    no_grad, returns a detached latent, and is pinned to eval() even if
    Lightning calls .train() (belt-and-suspenders: DINOv3 is LayerNorm-based
    with dropout=0, so eval-mode freeze is clean).
    """

    def __init__(
        self,
        weights_path: str | None = DEFAULT_WEIGHTS_PATH,
        num_register_tokens: int = 4,
        reduction: str = 'meanpatch',
        freeze: bool = True,
    ):
        super().__init__()
        if reduction != 'meanpatch':
            raise ValueError(
                f"reduction={reduction!r} not supported; only 'meanpatch' "
                '(the diagnostic-selected reduction) is implemented.'
            )
        self.num_register_tokens = int(num_register_tokens)
        self.reduction = reduction
        self.freeze = bool(freeze)
        self.model = _load_dinov3_vits16(
            weights_path, self.num_register_tokens
        )
        if self.freeze:
            self.model.requires_grad_(False)
        self.model.eval()

    def train(self, mode: bool = True):
        """Keep the frozen backbone in eval mode regardless of parent .train()."""
        super().train(mode)
        if self.freeze:
            self.model.eval()
        return self

    def state_dict(self, *args, destination=None, prefix='', keep_vars=False):
        """Leave the frozen pretrained backbone out of checkpoints."""
        if not self.freeze:
            return super().state_dict(
                *args,
                destination=destination,
                prefix=prefix,
                keep_vars=keep_vars,
            )
        if destination is None:
            destination = OrderedDict()
            destination._metadata = OrderedDict()
        return destination

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # A checkpoint without the backbone keeps the pretrained weights
        # loaded at construction: hand them to the child module so strict
        # loading still succeeds.
        backbone = prefix + 'model.'
        if self.freeze and not any(k.startswith(backbone) for k in state_dict):
            for key, value in self.model.state_dict().items():
                state_dict[backbone + key] = value
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _reduce(self, last_hidden_state):
        # [CLS, register x R, patches...] -> mean over patch tokens.
        patch = last_hidden_state[:, 1 + self.num_register_tokens :, :]
        return patch.mean(dim=1)

    def forward(self, pixels, **kwargs):
        if self.freeze:
            with torch.no_grad():
                lhs = self.model(pixels).last_hidden_state
            meanpatch = self._reduce(lhs).detach()
        else:
            lhs = self.model(pixels).last_hidden_state
            meanpatch = self._reduce(lhs)
        return _EncoderOutput(last_hidden_state=meanpatch.unsqueeze(1))


def build_frozen_dinov3(
    weights_path: str | None = DEFAULT_WEIGHTS_PATH,
    num_register_tokens: int = 4,
    reduction: str = 'meanpatch',
    freeze: bool = True,
    **_ignored_vit_kwargs,
) -> nn.Module:
    """Hydra ``_target_`` factory for the frozen DINOv3 encoder.

    ``_ignored_vit_kwargs`` absorbs the from-scratch ViT knobs (size,
    patch_size, image_size, pretrained, use_mask_token) that the base
    ``lewm_fm.yaml`` / ``lewm.yaml`` ``model.encoder`` block deep-merges in
    when an experiment only overrides ``_target_``. They do not apply to the
    frozen DINOv3 backbone (fixed ViT-S/16, patch16, 224) and are dropped.
    """
    return FrozenDINOv3Encoder(
        weights_path=weights_path,
        num_register_tokens=num_register_tokens,
        reduction=reduction,
        freeze=freeze,
    )


__all__ = ['FrozenDINOv3Encoder', 'build_frozen_dinov3']
