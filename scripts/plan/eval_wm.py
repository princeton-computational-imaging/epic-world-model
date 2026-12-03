"""Script to evaluate a World Model using MPC on a dataset of episodes."""

import os

os.environ['MUJOCO_GL'] = 'egl'

import time
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from loguru import logger as logging
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

import stable_worldmodel as swm
from stable_worldmodel.planning.solver.callbacks import (
    LatentAnalysisCallback,
)
from stable_worldmodel.plot import save_video
from stable_worldmodel.policy import IMAGINED_LATENT_KEYS


def img_transform(cfg, dtype=torch.float32):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(dtype, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def episode_col(dataset):
    """Name of the episode-index column, robust across dataset formats.

    HDF5 lists every column (including index columns) in ``column_names``,
    but the Lance reader deliberately excludes its index columns
    (``episode_idx``/``step_idx``) from ``column_names`` and only exposes
    them via ``_schema_names``. Consult both so ``episode_idx`` is found
    regardless of format.
    """
    names = set(dataset.column_names)
    names |= set(getattr(dataset, '_schema_names', ()))
    return 'episode_idx' if 'episode_idx' in names else 'ep_idx'


def get_episodes_length(dataset, episodes):
    col_name = episode_col(dataset)

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data('step_idx')
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    kwargs = {}
    # Nav-only presets restrict the solver to a subset of action dims
    # (e.g. [7, 8, 9] for RoboCasa's mobile base). The StandardScaler
    # fit below must see the same reduced dims the solver plans in, or
    # `process['action'].inverse_transform(...)` in WorldModelPolicy
    # sees the wrong feature count and eval is wrong/crashes. Only pass
    # the kwarg when set: most readers (HDF5Dataset, LanceDataset,
    # FolderDataset, LeRobotAdapter) don't accept `action_dims` and
    # have no **kwargs passthrough, so an unconditional None would
    # break them.
    # `action_dims` may be a list of indices or an int (keep the first
    # k dims) -- `OmegaConf.to_container` only accepts config nodes, so
    # scalars are passed through as-is.
    action_dims = cfg.dataset.get('action_dims')
    if action_dims is not None:
        kwargs['action_dims'] = (
            OmegaConf.to_container(action_dims)
            if OmegaConf.is_config(action_dims)
            else action_dims
        )
    dataset = swm.data.load_dataset(
        dataset_name,
        cache_dir=cfg.get('cache_dir', None),
        keys_to_cache=list(cfg.dataset.keys_to_cache),
        format=cfg.dataset.get('format'),
        **kwargs,
    )
    return dataset


def resolve_results_dir(cfg) -> Path:
    """Directory the eval videos and the results file are written to.

    ``output.dir`` (optional, undeclared in the presets so launchers can
    pass ``+output.dir=...``; ``++output.dir=...`` works either way)
    overrides the default:

    * a relative path is resolved under ``$STABLEWM_HOME/checkpoints``
      (e.g. ``+output.dir=$(dirname $DECODER)`` writes next to a
      user-owned decoder checkpoint);
    * an absolute path is used as-is (e.g. one per-run dir per eval arm,
      so concurrent evals against one checkpoint don't clobber each
      other's videos/results).

    Without it: the policy checkpoint's parent dir, or this script's dir
    for ``policy=random``.
    """
    output = cfg.get('output') or {}
    if output.get('results_dir') is not None:
        raise ValueError(
            '`output.results_dir` was renamed to `output.dir` (absolute '
            'paths are used as-is, relative ones resolve under '
            '$STABLEWM_HOME/checkpoints).'
        )
    ckpt_root = swm.data.utils.get_cache_dir(sub_folder='checkpoints')
    override = output.get('dir')
    if override:
        path = Path(str(override)).expanduser()
        return path if path.is_absolute() else ckpt_root / path
    if cfg.policy != 'random':
        return Path(ckpt_root, cfg.policy).parent
    return Path(__file__).parent


def policy_extra_args(cfg) -> dict | None:
    """Plan-time overrides of the loaded world model's construction kwargs.

    ``policy_overrides`` holds dotted keys that are forwarded to
    ``load_pretrained(..., extra_args=...)``, which patches them into the
    checkpoint's ``config.json`` before ``hydra.utils.instantiate``. E.g.

    * ``+policy_overrides.n_flow_samples=5``: K noise draws per candidate
      folded into the sample axis (LeWM_FM), unfolded by
      ``objective=exploration``;
    * ``+policy_overrides.n_flow_steps=5``: cheaper flow integration;
    * ``+policy_overrides.encoder.weights_path=...``: nested keys are
      flattened to dotted keys, so only that leaf is patched (a nested
      dict would otherwise replace the whole ``encoder`` sub-config).

    Missing / empty -> ``None`` (no override).
    """
    overrides = cfg.get('policy_overrides', None)
    if overrides is None:
        return None
    extra_args = _flatten_dotted(
        OmegaConf.to_container(overrides, resolve=True)
    )
    return extra_args or None


def _flatten_dotted(d: dict, prefix: str = '') -> dict:
    """Flatten nested dicts into ``{'a.b.c': leaf}`` (empty dicts kept)."""
    out = {}
    for key, value in d.items():
        if isinstance(value, dict) and value:
            out.update(_flatten_dotted(value, f'{prefix}{key}.'))
        else:
            out[f'{prefix}{key}'] = value
    return out


def build_cost_evaluator(model, objective):
    """Compose ``model`` and ``objective`` into the solver's cost object.

    An objective that scores ``n_samples`` > 1 stochastic draws per
    candidate (``objective=exploration``) needs the rollout to fold the
    same number of draws into the sample axis. When the model does not
    already do so, the draws are requested through
    ``ExploringCostEvaluator``, which takes the count from the objective.
    A model that folds its own draws (``+policy_overrides.n_flow_samples``)
    must use the same count as the objective.
    """
    n_samples = int(getattr(objective, 'n_samples', 1) or 1)
    model_samples = int(getattr(model, 'n_flow_samples', 1) or 1)
    if n_samples > 1 and model_samples == 1:
        return swm.planning.ExploringCostEvaluator(model, objective=objective)
    if n_samples > 1 and model_samples != n_samples:
        raise ValueError(
            f'objective.n_samples={n_samples} disagrees with the '
            f"model's n_flow_samples={model_samples}: both count the "
            'noise draws per action candidate. Drop '
            '`policy_overrides.n_flow_samples` or set it to the same '
            'value.'
        )
    return swm.planning.ShootingCostEvaluator(model, objective)


def wire_objective_scalers(objective, process: dict) -> int:
    """Hand the fitted scalers to objective terms that need metric units.

    Objective terms exposing ``set_scalers(proprio_scaler,
    action_scaler)`` (``swm.planning.BasePoseCost``, e.g. inside the
    ``goal_mse_basepose`` ``WeightedSum``) un-normalize proprio /
    goal_proprio / action candidates for kinematic base-pose integration.
    The scalers are only known after fitting on the dataset, so they are
    wired here rather than at hydra instantiation. No-op for plain latent
    objectives. Returns the number of terms wired.
    """
    modules = (
        objective.modules()
        if isinstance(objective, torch.nn.Module)
        else [objective]
    )
    n = 0
    for module in modules:
        if not callable(getattr(module, 'set_scalers', None)):
            continue
        missing = [k for k in ('proprio', 'action') if k not in process]
        if missing:
            raise ValueError(
                f'{type(module).__name__} needs fitted scalers for '
                f'{missing}; add them to dataset.keys_to_cache.'
            )
        module.set_scalers(process['proprio'], process['action'])
        n += 1
    return n


def _denormalize_to_uint8(frames: torch.Tensor) -> np.ndarray:
    """`(N, 3, H, W)` ImageNet-normalized floats -> `(N, H, W, 3)` uint8."""
    stats = spt.data.dataset_stats.ImageNet
    mean = torch.tensor(stats['mean']).view(1, 3, 1, 1)
    std = torch.tensor(stats['std']).view(1, 3, 1, 1)
    out = frames.detach().float().cpu() * std + mean
    out = (out.clamp(0, 1) * 255).to(torch.uint8)
    return out.permute(0, 2, 3, 1).numpy()


class ImaginedRolloutDecoder:
    """``WorldModelPolicy`` replan hook that decodes imagined rollouts.

    After every solver call it re-rolls the chosen plan through the
    planner's own cost (``WorldModelPolicy.imagine``) ``n_samples`` times,
    ranks the realizations by cost (lowest first), decodes their latents
    with a latent -> pixel decoder and writes one MP4 per (env, replan):
    samples side by side, one frame per latent timestep (history frames
    included). ``n_samples > 1`` only differs across samples for
    stochastic models (LeWM_FM); deterministic families repeat.

    Layout under ``out_dir``: ``env_{e}/replan_{k:04d}.mp4``, or with
    ``per_episode=True`` (episodic eval, auto-resetting envs)
    ``env_{e}/local_ep_{r:03d}/replan_{k:04d}.mp4`` where ``r`` is the
    env-local episode index (``policy.episode_counts``).

    If the policy cannot imagine (solver without ``cost``, rollout without
    a known latent key) it logs a warning once and disables itself rather
    than failing the evaluation.
    """

    def __init__(
        self,
        decoder: torch.nn.Module,
        out_dir: str | Path,
        n_samples: int = 1,
        device: str | torch.device = 'cuda',
        fps: int = 15,
        per_episode: bool = False,
        latent_keys: tuple[str, ...] = IMAGINED_LATENT_KEYS,
    ) -> None:
        self.decoder = decoder
        self.out_dir = Path(out_dir)
        self.n_samples = max(1, int(n_samples))
        self.device = torch.device(device)
        self.fps = int(fps)
        self.per_episode = per_episode
        self.latent_keys = latent_keys
        self.disabled = False
        self.n_written = 0
        self._replan_counts: dict[tuple[int, int], int] = defaultdict(int)

    def _video_path(self, policy, env: int) -> Path:
        env_dir = self.out_dir / f'env_{env}'
        local_ep = 0
        if self.per_episode and policy.episode_counts is not None:
            local_ep = int(policy.episode_counts[env])
            env_dir = env_dir / f'local_ep_{local_ep:03d}'
        k = self._replan_counts[(env, local_ep)]
        self._replan_counts[(env, local_ep)] += 1
        return env_dir / f'replan_{k:04d}.mp4'

    def __call__(self, policy, env_idx, info_dict, outputs) -> None:
        if self.disabled:
            return
        try:
            draws = [
                policy.imagine(info_dict, outputs['actions'], self.latent_keys)
                for _ in range(self.n_samples)
            ]
        except (AttributeError, KeyError) as e:
            logging.warning(f'Imagined-rollout decoding disabled: {e}')
            self.disabled = True
            return

        latents = torch.stack([lat for lat, _ in draws], dim=1)
        costs = torch.stack([c for _, c in draws], dim=1)  # (B, n)

        for row, env in enumerate(env_idx):
            picked = latents[row, costs[row].argsort()]  # (n, T, ...)
            with torch.inference_mode():
                decoded = self.decoder(picked.to(self.device))
            n, t, c, h, w = decoded.shape  # (n, T, 3, H, W)
            panel = _denormalize_to_uint8(decoded.reshape(n * t, c, h, w))
            panel = panel.reshape(n, t, h, w, c)
            frames = np.concatenate(list(panel), axis=2)  # (T, H, n*W, 3)
            save_video(self._video_path(policy, env), list(frames), self.fps)
            self.n_written += 1


def load_decoder(cfg, device: str | torch.device = 'cuda'):
    """Load the frozen ``decoder.checkpoint`` decoder, or ``None``."""
    decoder_cfg = cfg.get('decoder')
    if decoder_cfg is None or not decoder_cfg.get('checkpoint'):
        return None
    decoder = swm.wm.utils.load_pretrained(
        decoder_cfg.checkpoint, cache_dir=cfg.get('cache_dir')
    )
    decoder = decoder.to(device).eval()
    decoder.requires_grad_(False)
    logging.info(
        f'Loaded decoder ({type(decoder).__name__}) from '
        f'{decoder_cfg.checkpoint}'
    )
    return decoder


def link_rollout_videos(decoded_dir: Path, video_dir: Path, n_envs: int):
    """Symlink each env's real rollout (``env_{i}.mp4``, dataset mode)
    into ``decoded/env_{i}/rollout.mp4`` so one folder holds a scene's
    imagined and real rollouts."""
    for i in range(n_envs):
        src = video_dir / f'env_{i}.mp4'
        if not src.exists():
            continue
        env_dir = decoded_dir / f'env_{i}'
        env_dir.mkdir(parents=True, exist_ok=True)
        dst = env_dir / 'rollout.mp4'
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(os.path.relpath(src, start=env_dir))


@hydra.main(version_base=None, config_path='./config', config_name='pusht')
def run(cfg: DictConfig):
    """Run evaluation of dinowm vs random policy."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block
        <= cfg.eval.eval_budget
    ), 'Planning horizon must be smaller than or equal to eval_budget'

    # 'dataset' (default): replay recorded scenes/goals via
    # world.evaluate(dataset=...). 'episodic': env-native resets with
    # no dataset-driven start/goal sampling (see World.evaluate).
    eval_mode = cfg.eval.get('mode', 'dataset')

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    # create the transform
    img_dtype = torch.bfloat16 if cfg.get('bf16', False) else torch.float32
    transform = {
        'pixels': img_transform(cfg, img_dtype),
        'goal': img_transform(cfg, img_dtype),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    col_name = episode_col(dataset)
    ep_indices, _ = np.unique(
        stats_dataset.get_col_data(col_name), return_index=True
    )

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ['pixels']:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        # Discrete-action datasets store `action` as a 1-D index column;
        # give the scaler a 2-D (N, 1) view so the NaN filter/fit work.
        if col_data.ndim == 1:
            col_data = col_data.reshape(-1, 1)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != 'action':
            # Alias the fitted scaler onto ``goal_<col>`` so the goal
            # branch is normalized with the same statistics. Guard the
            # feature dim: some envs (LabMaze / MiniWorld) surface a native
            # ``goal_proprio`` that is narrower than ``proprio`` (2-dim vs
            # 5-dim), and attaching the wide ``proprio`` scaler there makes
            # ``StandardScaler.transform`` raise on the feature-count
            # mismatch. Skip the alias whenever the dataset already carries
            # a ``goal_<col>`` column whose feature dim differs from
            # ``col``. Dataset-only goal columns (car_racing has no native
            # ``goal_proprio``) keep the alias, so those eval paths are
            # unchanged.
            goal_col = f'goal_{col}'
            alias_ok = True
            if goal_col in stats_dataset.column_names:
                goal_data = stats_dataset.get_col_data(goal_col)
                goal_dim = 1 if goal_data.ndim == 1 else goal_data.shape[-1]
                alias_ok = goal_dim == col_data.shape[-1]
            if alias_ok:
                process[goal_col] = process[col]

    # -- run evaluation
    policy = cfg.get('policy', 'random')

    # Optional latent -> pixel decoder: decode each replan's imagined
    # rollout to MP4 (decoder.checkpoint / decoder.n_visualized_samples).
    decoder = load_decoder(cfg) if policy != 'random' else None
    if policy == 'random' and (cfg.get('decoder') or {}).get('checkpoint'):
        logging.warning(
            'decoder.checkpoint is set but policy=random; '
            'imagined-rollout decoding is disabled.'
        )

    if policy != 'random':
        extra_args = policy_extra_args(cfg)
        if extra_args:
            print(f'[eval] policy_overrides (extra_args): {extra_args}')
        model = swm.wm.utils.load_pretrained(cfg.policy, extra_args=extra_args)
        if cfg.get('bf16', False):
            model = model.to(torch.bfloat16)
        model = model.to('cuda')
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        if cfg.get('compile', False):
            encoder_attr = (
                'backbone' if hasattr(model, 'backbone') else 'encoder'
            )
            setattr(
                model,
                encoder_attr,
                torch.compile(getattr(model, encoder_attr)),
            )
            model.predictor = torch.compile(model.predictor)
        config = swm.PlanConfig(**cfg.plan_config)
        objective = hydra.utils.instantiate(cfg.objective)
        # e.g. objective=goal_mse_basepose: BasePoseCost un-normalizes
        # proprio/action with the scalers fitted above.
        wire_objective_scalers(objective, process)
        cost = build_cost_evaluator(model, objective)
        solver = hydra.utils.instantiate(cfg.solver, cost=cost)
        # Wire the runtime cost into any LatentAnalysisCallback declared
        # by the solver config (e.g. solver=cem_latent_analysis) so its
        # `_last_analysis` seam harvests this evaluator; no-op otherwise.
        for cb in getattr(solver, 'callbacks', []) or []:
            if isinstance(cb, LatentAnalysisCallback) and cb.cost is None:
                cb.cost = cost
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )

    else:
        policy = swm.policy.RandomPolicy()

    # output.dir (optional) redirects videos + results file; see
    # resolve_results_dir for relative vs absolute semantics.
    results_path = resolve_results_dir(cfg)

    if eval_mode == 'dataset':
        # sample the episodes and the starting indices
        episode_len = get_episodes_length(dataset, ep_indices)
        max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
        max_start_idx_dict = {
            ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)
        }
        # Map each dataset row’s episode_idx to its max_start_idx
        col_name = episode_col(dataset)
        max_start_per_row = np.array(
            [
                max_start_idx_dict[ep_id]
                for ep_id in dataset.get_col_data(col_name)
            ]
        )

        # remove all the lines of dataset for which dataset['step_idx'] > max_start_per_row
        valid_mask = dataset.get_col_data('step_idx') <= max_start_per_row
        valid_indices = np.nonzero(valid_mask)[0]
        print(valid_mask.sum(), 'valid starting points found for evaluation.')

        g = np.random.default_rng(cfg.seed)
        random_episode_indices = g.choice(
            len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False
        )

        # sort increasingly to avoid issues with HDF5Dataset indexing
        random_episode_indices = np.sort(valid_indices[random_episode_indices])

        print(random_episode_indices)

        # Index the full index columns directly: the Lance reader excludes
        # index columns (episode_idx/step_idx) from get_row_data, but get_col_data
        # exposes them (and both are already cached from the checks above).
        eval_episodes = dataset.get_col_data(col_name)[random_episode_indices]
        eval_start_idx = dataset.get_col_data('step_idx')[
            random_episode_indices
        ]

        if len(eval_episodes) < cfg.eval.num_eval:
            raise ValueError(
                'Not enough episodes with sufficient length for evaluation.'
            )

    world.set_policy(policy)

    results_path.mkdir(parents=True, exist_ok=True)
    print(
        f'[eval] saving videos to {results_path.resolve()} '
        '(one env_{i}.mp4 per env)'
    )

    autocast_ctx = torch.autocast(
        device_type='cuda',
        dtype=torch.bfloat16,
        enabled=cfg.get('bf16', False),
    )

    decoded_dir = results_path / 'decoded'
    rollout_decoder = None

    def attach_decoder():
        # Attached after the compile warmup so warmup replans aren't
        # decoded. Decoding time counts toward evaluation_time.
        nonlocal rollout_decoder
        if decoder is None:
            return
        rollout_decoder = ImaginedRolloutDecoder(
            decoder,
            decoded_dir,
            n_samples=cfg.decoder.get('n_visualized_samples', 1),
            device='cuda',
            per_episode=eval_mode != 'dataset',
        )
        policy.replan_callbacks.append(rollout_decoder)
        print(f'[eval] decoding imagined rollouts to {decoded_dir}')

    if eval_mode == 'dataset':
        if cfg.get('compile', False):
            print('Warming up compiled model...')
            warmup_autocast_ctx = torch.autocast(
                device_type='cuda',
                dtype=torch.bfloat16,
                enabled=cfg.get('bf16', False),
            )
            with warmup_autocast_ctx:
                n = world.num_envs
                world.evaluate(
                    dataset=dataset,
                    start_steps=eval_start_idx.tolist()[:n],
                    goal_offset=cfg.eval.goal_offset_steps,
                    eval_budget=cfg.eval.eval_budget,
                    episodes_idx=eval_episodes.tolist()[:n],
                    callables=OmegaConf.to_container(
                        cfg.eval.get('callables'), resolve=True
                    ),
                    video=results_path,
                )
            print('Warmup done.')

        attach_decoder()
        start_time = time.time()
        with autocast_ctx:
            metrics = world.evaluate(
                dataset=dataset,
                start_steps=eval_start_idx.tolist(),
                goal_offset=cfg.eval.goal_offset_steps,
                eval_budget=cfg.eval.eval_budget,
                episodes_idx=eval_episodes.tolist(),
                callables=OmegaConf.to_container(
                    cfg.eval.get('callables'), resolve=True
                ),
                video=results_path,
            )
        end_time = time.time()

    else:  # episodic: env-native resets, no dataset-driven start/goal
        if cfg.get('compile', False):
            print('Warming up compiled model...')
            warmup_autocast_ctx = torch.autocast(
                device_type='cuda',
                dtype=torch.bfloat16,
                enabled=cfg.get('bf16', False),
            )
            with warmup_autocast_ctx:
                world.evaluate(
                    episodes=world.num_envs,
                    seed=cfg.seed + 10_000,
                    video=None,
                )
            print('Warmup done.')

        attach_decoder()
        start_time = time.time()
        with autocast_ctx:
            metrics = world.evaluate(
                episodes=cfg.eval.num_eval,
                seed=cfg.seed,
                video=results_path,
            )
        end_time = time.time()

    if rollout_decoder is not None:
        policy.replan_callbacks.remove(rollout_decoder)
        print(
            f'[eval] wrote {rollout_decoder.n_written} decoded rollouts '
            f'to {decoded_dir}'
        )
        if eval_mode == 'dataset':
            link_rollout_videos(decoded_dir, results_path, world.num_envs)

    print(metrics)
    print(f'[eval] videos saved to {results_path.resolve()}')

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open('a') as f:
        f.write('\n')  # separate from previous runs

        f.write('==== CONFIG ====\n')
        f.write(OmegaConf.to_yaml(cfg))
        f.write('\n')

        f.write('==== RESULTS ====\n')
        f.write(f'metrics: {metrics}\n')
        f.write(f'evaluation_time: {end_time - start_time} seconds\n')


if __name__ == '__main__':
    run()
