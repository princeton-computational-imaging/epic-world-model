"""Tests for the frozen DINOv3 encoder (``wm.dinov3_encoder``).

A synthetic checkpoint in the key layout of Meta's original DINOv3-ViT-S/16
``.pth`` (random weights) is written to ``tmp_path`` so the strict remap into
``transformers.DINOv3ViTModel`` is exercised without the real weights.
"""

import pytest
import torch

pytest.importorskip('transformers')
try:
    from transformers import DINOv3ViTModel  # noqa: F401
except ImportError:  # pragma: no cover - old transformers
    pytest.skip('transformers lacks DINOv3ViTModel', allow_module_level=True)

from stable_worldmodel.wm.dinov3_encoder import (
    FrozenDINOv3Encoder,
    build_frozen_dinov3,
)

H, FF, L, R = 384, 1536, 12, 4


def _fake_checkpoint(path):
    g = torch.Generator().manual_seed(0)

    def r(*shape):
        return torch.randn(*shape, generator=g) * 0.02

    sd = {
        'cls_token': r(1, 1, H),
        'storage_tokens': r(1, R, H),
        'mask_token': r(1, H),
        'patch_embed.proj.weight': r(H, 3, 16, 16),
        'patch_embed.proj.bias': r(H),
        'rope_embed.periods': torch.ones(16, dtype=torch.bfloat16),
        'norm.weight': torch.ones(H),
        'norm.bias': torch.zeros(H),
    }
    for i in range(L):
        s = f'blocks.{i}.'
        sd[s + 'norm1.weight'] = torch.ones(H)
        sd[s + 'norm1.bias'] = torch.zeros(H)
        sd[s + 'attn.qkv.weight'] = r(3 * H, H)
        sd[s + 'attn.qkv.bias'] = r(3 * H)
        sd[s + 'attn.qkv.bias_mask'] = torch.ones(3 * H)
        sd[s + 'attn.proj.weight'] = r(H, H)
        sd[s + 'attn.proj.bias'] = r(H)
        sd[s + 'ls1.gamma'] = torch.full((H,), 1e-2)
        sd[s + 'norm2.weight'] = torch.ones(H)
        sd[s + 'norm2.bias'] = torch.zeros(H)
        sd[s + 'mlp.fc1.weight'] = r(FF, H)
        sd[s + 'mlp.fc1.bias'] = r(FF)
        sd[s + 'mlp.fc2.weight'] = r(H, FF)
        sd[s + 'mlp.fc2.bias'] = r(H)
        sd[s + 'ls2.gamma'] = torch.full((H,), 1e-2)
    torch.save(sd, path)
    return str(path)


@pytest.fixture(scope='module')
def weights(tmp_path_factory):
    return _fake_checkpoint(tmp_path_factory.mktemp('dino') / 'w.pth')


def test_output_is_meanpatch_at_position_zero(weights):
    enc = build_frozen_dinov3(weights_path=weights)
    x = torch.randn(2, 3, 224, 224)
    # kwargs from LeWM.encode must be accepted and ignored
    out = enc(x, interpolate_pos_encoding=True).last_hidden_state
    assert out.shape == (2, 1, H)
    with torch.no_grad():
        lhs = enc.model(x).last_hidden_state
    assert lhs.shape[1] == 1 + R + 14 * 14
    torch.testing.assert_close(out[:, 0], lhs[:, 1 + R :].mean(dim=1))


def test_frozen_and_stays_eval(weights):
    enc = FrozenDINOv3Encoder(weights_path=weights)
    assert not any(p.requires_grad for p in enc.parameters())
    enc.train()
    assert not enc.model.training
    out = enc(torch.randn(1, 3, 224, 224)).last_hidden_state
    assert not out.requires_grad


def test_factory_absorbs_scratch_vit_kwargs(weights):
    enc = build_frozen_dinov3(
        weights_path=weights,
        size='tiny',
        patch_size=14,
        image_size=224,
        pretrained=False,
        use_mask_token=False,
    )
    assert isinstance(enc, FrozenDINOv3Encoder)


def test_unsupported_reduction_raises(weights):
    with pytest.raises(ValueError):
        FrozenDINOv3Encoder(weights_path=weights, reduction='cls')


def test_loads_save_pretrained_directory(weights, tmp_path):
    ref = FrozenDINOv3Encoder(weights_path=weights)
    ref.model.save_pretrained(tmp_path / 'hf')
    enc = FrozenDINOv3Encoder(weights_path=str(tmp_path / 'hf'))
    x = torch.randn(1, 3, 224, 224)
    torch.testing.assert_close(
        enc(x).last_hidden_state, ref(x).last_hidden_state
    )


@pytest.mark.parametrize('path', [None, '/nonexistent/dinov3.pth'])
def test_missing_path_falls_back_to_official_hub_model(
    weights, monkeypatch, path
):
    from stable_worldmodel.wm import dinov3_encoder

    ref = FrozenDINOv3Encoder(weights_path=weights)
    requested = []

    def fake_from_pretrained(name_or_path, *args, **kwargs):
        requested.append(name_or_path)
        return ref.model

    monkeypatch.setattr(
        DINOv3ViTModel, 'from_pretrained', fake_from_pretrained
    )
    FrozenDINOv3Encoder(weights_path=path)
    assert requested == [dinov3_encoder.HF_MODEL_ID]
    assert requested == ['facebook/dinov3-vits16-pretrain-lvd1689m']


def test_register_token_mismatch_raises(weights, tmp_path):
    ref = FrozenDINOv3Encoder(weights_path=weights)
    ref.model.save_pretrained(tmp_path / 'hf')
    with pytest.raises(ValueError):
        FrozenDINOv3Encoder(
            weights_path=str(tmp_path / 'hf'), num_register_tokens=0
        )


class _Wrapper(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = torch.nn.Linear(H, 4)


def test_frozen_backbone_is_left_out_of_state_dict(weights):
    model = _Wrapper(FrozenDINOv3Encoder(weights_path=weights))
    assert set(model.state_dict()) == {'head.weight', 'head.bias'}
    assert FrozenDINOv3Encoder(weights_path=weights).state_dict() == {}


def test_checkpoint_without_backbone_loads_strictly(weights):
    src = _Wrapper(FrozenDINOv3Encoder(weights_path=weights))
    dst = _Wrapper(FrozenDINOv3Encoder(weights_path=weights))
    before = {k: v.clone() for k, v in dst.encoder.model.state_dict().items()}
    dst.load_state_dict(src.state_dict())
    torch.testing.assert_close(dst.head.weight, src.head.weight)
    for k, v in dst.encoder.model.state_dict().items():
        torch.testing.assert_close(v, before[k])


def test_checkpoint_with_backbone_still_loads(weights):
    src = _Wrapper(FrozenDINOv3Encoder(weights_path=weights))
    full = dict(src.state_dict())
    for k, v in src.encoder.model.state_dict().items():
        full['encoder.model.' + k] = torch.zeros_like(v)
    dst = _Wrapper(FrozenDINOv3Encoder(weights_path=weights))
    dst.load_state_dict(full)
    assert all(not v.any() for v in dst.encoder.model.state_dict().values())


def test_unfrozen_encoder_keeps_backbone_in_state_dict(weights):
    enc = FrozenDINOv3Encoder(weights_path=weights, freeze=False)
    assert any(k.startswith('model.') for k in enc.state_dict())
    with pytest.raises(RuntimeError):
        enc.load_state_dict({})
