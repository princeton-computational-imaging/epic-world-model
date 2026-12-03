"""Train an image decoder over a frozen pre-trained world model.

Loads any LeWM / LeWM_FM / PLDM / PreJEPA checkpoint via
`swm.wm.utils.load_pretrained`, freezes it, and trains a single image
decoder that maps the per-timestep latent back into ImageNet-normalized
pixels.

Mirrors the convention used by `scripts/train/lewm.py` (Hydra +
Lightning + `spt.Manager`); the saved decoder round-trips through
`swm.wm.utils.{save,load}_pretrained` like every other model.
"""

import os
from functools import partial
from pathlib import Path

import hydra
import imageio
import lightning as pl
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import WandbLogger
from loguru import logger as logging
from omegaconf import OmegaConf, open_dict
from stable_pretraining import data as dt
from stable_worldmodel.wm.prejepa import PreJEPA
from stable_worldmodel.wm.utils import save_pretrained
from torch.nn import functional as F


CLS_TARGET = 'stable_worldmodel.wm.decoder.CLSTokenDecoder'
PATCH_TARGET = 'stable_worldmodel.wm.decoder.PatchTokenDecoder'


def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    imagenet_stats = dt.dataset_stats.ImageNet
    to_image = dt.transforms.ToImage(
        **imagenet_stats, source=source, target=target
    )
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


class SaveDecoderCallback(Callback):
    """Save decoder weights + a self-contained model_config every epoch."""

    def __init__(self, run_name: str, cfg, epoch_interval: int = 1):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.epoch_interval = epoch_interval

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        epoch = trainer.current_epoch + 1
        is_last = epoch == trainer.max_epochs
        if epoch % self.epoch_interval == 0 or is_last:
            save_pretrained(
                pl_module.model,
                run_name=self.run_name,
                config=self.cfg,
                filename=f'weights_epoch_{epoch}.pt',
            )


def _denormalize_to_uint8(frames: torch.Tensor) -> np.ndarray:
    """`(B, 3, H, W)` ImageNet-normalized floats -> `(B, H, W, 3)` uint8."""
    mean = torch.tensor(spt.data.dataset_stats.ImageNet['mean']).view(
        1, 3, 1, 1
    )
    std = torch.tensor(spt.data.dataset_stats.ImageNet['std']).view(1, 3, 1, 1)
    out = frames.detach().cpu().float() * std + mean
    out = (out.clamp(0, 1) * 255).to(torch.uint8)
    return out.permute(0, 2, 3, 1).numpy()


class LogReconstructionsCallback(Callback):
    """Log K input/decoded image pairs at the end of each epoch.

    Picks K validation samples once at construction so reconstructions
    can be compared frame-by-frame across epochs. Always dumps a PNG to
    `<run_dir>/epoch_previews/epoch_NNN.png`; additionally logs the
    panel to wandb when `trainer.logger` is a `WandbLogger`.
    """

    def __init__(
        self,
        val_dataset,
        wm,
        is_patch: bool,
        n_samples: int = 4,
        every_n_epochs: int = 1,
        run_dir: Path | None = None,
        seed: int = 0,
    ):
        super().__init__()
        self.wm = wm
        self.is_patch = is_patch
        self.every_n_epochs = max(1, int(every_n_epochs))
        self.run_dir = Path(run_dir) if run_dir else None
        rng = torch.Generator().manual_seed(int(seed))
        n = max(1, int(n_samples))
        idx = torch.randperm(len(val_dataset), generator=rng)[:n].tolist()
        self.pixels = torch.stack(
            [val_dataset[int(i)]['pixels'] for i in idx], dim=0
        )

    @torch.no_grad()
    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        epoch = trainer.current_epoch + 1
        is_last = epoch == trainer.max_epochs
        if epoch % self.every_n_epochs != 0 and not is_last:
            return

        device = next(pl_module.model.parameters()).device
        pixels = self.pixels.to(device)
        if self.is_patch:
            info = self.wm.encode({'pixels': pixels}, target='embed')
            latent = info['pixels_embed']
        else:
            info = self.wm.encode({'pixels': pixels})
            latent = info['emb']

        was_training = pl_module.model.training
        pl_module.model.eval()
        decoded = pl_module.model(latent.to(pixels.dtype))
        if was_training:
            pl_module.model.train()

        inp = _denormalize_to_uint8(pixels.squeeze(1))
        out = _denormalize_to_uint8(decoded.squeeze(1))
        rows = [
            np.concatenate([inp[i], out[i]], axis=1)
            for i in range(inp.shape[0])
        ]
        panel = np.concatenate(rows, axis=0)

        if self.run_dir is not None:
            out_dir = self.run_dir / 'epoch_previews'
            out_dir.mkdir(parents=True, exist_ok=True)
            imageio.imwrite(out_dir / f'epoch_{epoch:03d}.png', panel)

        if isinstance(trainer.logger, WandbLogger):
            import wandb

            trainer.logger.experiment.log(
                {'recon/preview': wandb.Image(panel)},
                step=trainer.global_step,
            )


def decoder_forward(self, batch, stage, wm, is_patch):
    """Forward pass: encode pixels (frozen) -> decode -> MSE."""

    pixels = batch['pixels']  # (B, 1, 3, H, W)
    target = pixels.squeeze(1)

    with torch.no_grad():
        if is_patch:
            info = wm.encode({'pixels': pixels}, target='embed')
            latent = info['pixels_embed']  # (B, 1, P, D_pixel)
        else:
            info = wm.encode({'pixels': pixels})
            latent = info['emb']  # (B, 1, D)

    decoded = self.model(latent.to(target.dtype))  # (B, 1, 3, H, W)
    decoded = decoded.squeeze(1)

    loss = F.mse_loss(decoded, target)
    self.log_dict(
        {f'{stage}/loss': loss.detach()},
        on_step=True,
        sync_dist=True,
    )
    return {'loss': loss}


def _probe_latent(wm, is_patch: bool, img_size: int, device: torch.device):
    """Run a single dummy forward to infer latent shape."""

    dummy = torch.zeros(1, 1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        if is_patch:
            info = wm.encode({'pixels': dummy}, target='embed')
            _, _, num_patches, embed_dim = info['pixels_embed'].shape
            return {
                'num_patches': int(num_patches),
                'embed_dim': int(embed_dim),
            }
        info = wm.encode({'pixels': dummy})
        return {'embed_dim': int(info['emb'].shape[-1])}


def _build_decoder_cfg(cfg, is_patch: bool, latent_meta: dict):
    """Rewrite `cfg.model_config` so save_pretrained persists the right
    `_target_` and kwargs for `load_pretrained` round-trip."""

    base = (
        cfg.model_config.get('base_channels', 256)
        if cfg.get('model_config')
        else 256
    )
    with open_dict(cfg):
        if is_patch:
            cfg.model_config = OmegaConf.create(
                {
                    '_target_': PATCH_TARGET,
                    'embed_dim': latent_meta['embed_dim'],
                    'num_patches': latent_meta['num_patches'],
                    'img_size': cfg.img_size,
                    'base_channels': base,
                }
            )
        else:
            cfg.model_config = OmegaConf.create(
                {
                    '_target_': CLS_TARGET,
                    'embed_dim': latent_meta['embed_dim'],
                    'img_size': cfg.img_size,
                    'base_channels': base,
                }
            )


@hydra.main(version_base=None, config_path='./config', config_name='decoder')
def run(cfg):
    #########################
    ##   pre-trained WM    ##
    #########################

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    wm = swm.wm.utils.load_pretrained(
        cfg.wm_checkpoint, cache_dir=cfg.get('cache_dir')
    )
    wm = wm.to(device).eval()
    wm.requires_grad_(False)
    if hasattr(wm, 'interpolate_pos_encoding'):
        wm.interpolate_pos_encoding = True

    is_patch = isinstance(wm, PreJEPA)
    latent_meta = _probe_latent(wm, is_patch, cfg.img_size, device)
    logging.info(
        f'Detected family={"PreJEPA" if is_patch else "CLS"} '
        f'with latent meta={latent_meta}'
    )

    _build_decoder_cfg(cfg, is_patch, latent_meta)

    #########################
    ##       dataset       ##
    #########################

    dataset_cfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    dataset_name = dataset_cfg.pop('name')
    cache_dir = os.environ.get('LOCAL_DATASET_DIR', None)
    print(
        f'Loading dataset "{dataset_name}" from {"local cache: " + cache_dir if cache_dir else "default location"}'
    )
    dataset = swm.data.load_dataset(
        dataset_name,
        transform=None,
        cache_dir=cache_dir,
        num_steps=1,
        **dataset_cfg,
    )
    dataset.transform = spt.data.transforms.Compose(
        get_img_preprocessor('pixels', 'pixels', img_size=cfg.img_size),
    )

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset,
        lengths=[cfg.train_split, 1 - cfg.train_split],
        generator=rnd_gen,
    )
    train = torch.utils.data.DataLoader(
        train_set, **cfg.loader, generator=rnd_gen
    )
    val_cfg = {**cfg.loader, 'shuffle': False, 'drop_last': False}
    val = torch.utils.data.DataLoader(val_set, **val_cfg)

    ##############################
    ##       model / optim      ##
    ##############################

    decoder = hydra.utils.instantiate(cfg.model_config)

    optimizers = {
        'model_opt': {
            'modules': 'model',
            'optimizer': dict(cfg.optimizer),
            'scheduler': {'type': 'LinearWarmupCosineAnnealingLR'},
            'interval': 'epoch',
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    pl_module = spt.Module(
        model=decoder,
        forward=partial(decoder_forward, wm=wm, is_patch=is_patch),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get('subdir') or ''
    run_dir = Path(
        swm.data.utils.get_cache_dir(sub_folder='checkpoints'), run_id
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / 'config.yaml', 'w') as f:
        OmegaConf.save(cfg, f)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    save_ckpt_callback = SaveDecoderCallback(
        run_name=cfg.output_model_name,
        cfg=cfg.model_config,
        epoch_interval=int(cfg.get('save_every_n_epochs', 1)),
    )

    preview_dir = Path(
        swm.data.utils.get_cache_dir(sub_folder='checkpoints'),
        cfg.output_model_name,
    )
    recon_cb = LogReconstructionsCallback(
        val_dataset=val_set,
        wm=wm,
        is_patch=is_patch,
        n_samples=int(cfg.preview.n_samples),
        every_n_epochs=int(cfg.preview.every_n_epochs),
        run_dir=preview_dir,
        seed=cfg.seed,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[save_ckpt_callback, recon_cb],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    ckpt_path = run_dir / f'{cfg.output_model_name}_weights.ckpt'
    manager = spt.Manager(
        trainer=trainer,
        module=pl_module,
        data=data_module,
        ckpt_path=ckpt_path if ckpt_path.exists() else None,
    )

    manager()
    return


if __name__ == '__main__':
    run()
