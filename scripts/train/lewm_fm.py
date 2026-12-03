"""Flow-matching trainer for the LeWM-FM family.

Structure mirrors ``scripts/train/lewm.py`` (Hydra-instantiated model +
standard data/optim/trainer scaffolding) so upstream changes to
``lewm.py`` translate here with minimal friction. FM-specific deltas:

- the predictor class is selected at runtime from ``PREDICTOR_REGISTRY``
  via ``cfg.predictor.type`` (flow / drift / imf); the resolved
  ``_target_`` and filtered kwargs are written into ``cfg.model.predictor``
  so the saved checkpoint config re-instantiates the same subclass,
- the prediction loss lives on the predictor
  (``predictor.loss(ctx_emb, ctx_act, tgt_emb)``) instead of an MSE on
  ``model.predict``,
- 1-D integer action columns (discrete envs, e.g. LabMaze) are one-hot
  encoded via ``cfg.data.num_actions``.
"""

import inspect
import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import WandbLogger
from loguru import logger
from omegaconf import OmegaConf, open_dict
from stable_pretraining import data as dt

from stable_worldmodel.data import column_normalizer as get_column_normalizer
from stable_worldmodel.wm.lewm_fm.module import (
    DriftingPredictor,
    FlowMatchingPredictor,
    IMeanFlowPredictor,
)
from stable_worldmodel.wm.loss import SIGReg
from stable_worldmodel.wm.utils import save_pretrained


PREDICTOR_REGISTRY = {
    'flow': FlowMatchingPredictor,
    'drift': DriftingPredictor,
    'imf': IMeanFlowPredictor,
}


def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    imagenet_stats = dt.dataset_stats.ImageNet
    to_image = dt.transforms.ToImage(
        **imagenet_stats, source=source, target=target
    )
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


def get_one_hot_transform(num_classes: int, source: str, target: str):
    """One-hot a 1-D integer (Discrete) column; picklable (spawn-safe)."""
    return dt.transforms.WrapTorchTransform(
        swm.data.OneHotEncoder(num_classes), source=source, target=target
    )


class SaveCkptCallback(Callback):
    """Callback to save model checkpoint after each epoch using save_pretrained."""

    def __init__(self, run_name, cfg, epoch_interval: int = 1):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.epoch_interval = epoch_interval

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        if trainer.is_global_zero:
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._save(pl_module.model, trainer.current_epoch + 1)

            # save final epoch
            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._save(pl_module.model, trainer.current_epoch + 1)

    def _save(self, model, epoch):
        save_pretrained(
            model,
            run_name=self.run_name,
            config=self.cfg,
            filename=f'weights_epoch_{epoch}.pt',
        )


def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""

    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    lambd = cfg.loss.sigreg.weight

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch['action'] = torch.nan_to_num(batch['action'], 0.0)

    output = self.model.encode(batch)

    emb = output['emb']  # (B, T, D)
    act_emb = output['act_emb']

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]

    tgt_emb = emb[:, n_preds:]  # label

    # FM/drift/iMF predictors own their training loss.
    output['pred_loss'] = self.model.predictor.loss(ctx_emb, ctx_act, tgt_emb)
    output['sigreg_loss'] = self.sigreg(emb.transpose(0, 1))
    output['loss'] = output['pred_loss'] + lambd * output['sigreg_loss']

    # Predictors may stash extra scalar logs on `_last_loss_aux`:
    #   - iMF raw-MSE (keys end with `_loss`) ride the loss filter;
    #   - drift kernel diagnostics (`drift_d_mean`, `drift_force_norm_*`)
    #     are logged separately under their own names.
    aux = getattr(self.model.predictor, '_last_loss_aux', None) or {}

    losses_dict = {
        f'{stage}/{k}': v.detach() for k, v in output.items() if 'loss' in k
    }
    for k, v in aux.items():
        losses_dict[f'{stage}/{k}'] = v.detach() if torch.is_tensor(v) else v
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output


def resolve_predictor(cfg):
    """Resolve ``cfg.predictor.type`` against ``PREDICTOR_REGISTRY`` and
    write the resulting ``_target_`` (+ filtered extra kwargs) into
    ``cfg.model.predictor`` so ``hydra.utils.instantiate(cfg.model)``
    builds — and the saved model config re-instantiates — the right
    predictor subclass.
    """
    predictor_type = cfg.predictor.type
    if predictor_type not in PREDICTOR_REGISTRY:
        raise ValueError(
            f'Unknown predictor.type={predictor_type!r}; expected one '
            f'of {sorted(PREDICTOR_REGISTRY)}. Use scripts/train/lewm.py '
            f'for AR.'
        )
    predictor_cls = PREDICTOR_REGISTRY[predictor_type]

    # Each subclass accepts a different optional-kwarg set (taus for
    # drift, p_mean/aux_v_weight for iMF, etc.). Filter against the
    # resolved class so unrelated keys in cfg.predictor don't crash
    # construction.
    allowed = set(inspect.signature(predictor_cls).parameters)
    predictor_kwargs = {
        k: v for k, v in cfg.predictor.items() if k != 'type' and k in allowed
    }
    dropped = [k for k in cfg.predictor if k != 'type' and k not in allowed]
    if dropped:
        logger.warning(
            f'cfg.predictor keys {sorted(dropped)} are not accepted by '
            f'{predictor_cls.__name__} and will be ignored.'
        )

    with open_dict(cfg):
        cfg.model.predictor._target_ = (
            f'{predictor_cls.__module__}.{predictor_cls.__name__}'
        )
        for k, v in predictor_kwargs.items():
            cfg.model.predictor[k] = v


@hydra.main(version_base=None, config_path='./config', config_name='lewm_fm')
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop('name')
    cache_dir = os.environ.get('LOCAL_DATASET_DIR', None)
    print(
        f'Loading dataset "{dataset_name}" from {"local cache: " + cache_dir if cache_dir else "default location"}'
    )
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )
    transforms = [
        get_img_preprocessor(
            source='pixels', target='pixels', img_size=cfg.img_size
        )
    ]

    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith('pixels'):
                continue

            arr = np.asarray(dataset.get_col_data(col))
            if arr.ndim == 1 and np.issubdtype(arr.dtype, np.integer):
                # Discrete columns (e.g. LabMaze actions) are stored as
                # scalar int codes; z-score is meaningless there.
                n = cfg.data.get('num_actions')
                if n is None:
                    raise ValueError(
                        f"Column '{col}' is 1-D integer but "
                        'cfg.data.num_actions is not set; cannot '
                        'one-hot encode.'
                    )
                transforms.append(get_one_hot_transform(int(n), col, col))
                if col == 'action':
                    cfg.model.action_encoder.input_dim = (
                        cfg.data.dataset.frameskip * int(n)
                    )
            else:
                normalizer = get_column_normalizer(dataset, col, col)
                transforms.append(normalizer)
                if col == 'action':
                    cfg.model.action_encoder.input_dim = (
                        cfg.data.dataset.frameskip * dataset.get_dim('action')
                    )

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset,
        lengths=[cfg.train_split, 1 - cfg.train_split],
        generator=rnd_gen,
    )

    train = torch.utils.data.DataLoader(
        train_set,
        **cfg.loader,
        generator=rnd_gen,
    )
    val_cfg = {**cfg.loader}
    val_cfg['shuffle'] = False
    val_cfg['drop_last'] = False
    val = torch.utils.data.DataLoader(val_set, **val_cfg)

    ##############################
    ##       model / optim      ##
    ##############################

    resolve_predictor(cfg)
    world_model = hydra.utils.instantiate(cfg.model)

    if cfg.get('pretrained_model_name'):
        # Warm-start representation modules from a prior run
        # (train-save-load flow documented in wm/utils.py).
        from stable_worldmodel.wm.utils import load_pretrained

        pretrained = load_pretrained(cfg.pretrained_model_name)
        world_model.encoder.load_state_dict(pretrained.encoder.state_dict())
        world_model.projector.load_state_dict(
            pretrained.projector.state_dict()
        )
        world_model.action_encoder.load_state_dict(
            pretrained.action_encoder.state_dict()
        )

    if cfg.get('freeze_encoder', False):
        world_model.encoder.requires_grad_(False)
        world_model.projector.requires_grad_(False)
        world_model.action_encoder.requires_grad_(False)

    modules_regex = (
        r'model\.predictor' if cfg.get('freeze_encoder', False) else 'model'
    )

    total_steps = cfg.trainer.max_epochs * len(train)
    optimizers = {
        'model_opt': {
            'modules': modules_regex,
            'optimizer': dict(cfg.optimizer),
            'scheduler': {
                'type': 'LinearWarmupCosineAnnealingLR',
                'warmup_steps': max(1, int(0.01 * total_steps)),
                'max_steps': total_steps,
            },
            # warmup_steps / max_steps count optimizer steps, so the
            # scheduler must step per batch (was 'epoch': warmup never
            # finished and the cosine decay never ran).
            'interval': 'step',
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get('subdir') or ''
    run_dir = Path(
        swm.data.utils.get_cache_dir(sub_folder='checkpoints'), run_id
    )

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / 'config.yaml', 'w') as f:
        OmegaConf.save(cfg, f)

    save_ckpt_callback = SaveCkptCallback(
        run_name=cfg.output_model_name,
        cfg=cfg.model,
        epoch_interval=cfg.get('ckpt_epoch_interval', 1),
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[save_ckpt_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    ckpt_path = run_dir / f'{cfg.output_model_name}_weights.ckpt'
    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=ckpt_path if ckpt_path.exists() else None,
    )

    manager()
    return


if __name__ == '__main__':
    run()
