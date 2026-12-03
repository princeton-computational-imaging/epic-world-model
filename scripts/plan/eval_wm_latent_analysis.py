"""Evaluate a World Model with MPC and single-case latent analysis.

Single-rollout variant of ``eval_wm.py`` that captures the CEM planner's
latent-space diagnostics for one dataset episode and renders them.

Ported from the pre-migration ``dev`` script onto the current planning
seams:

* Latent capture no longer pokes ``model._latent_analysis_enabled`` /
  ``solver._last_latent_analysis``. Instead the cost is an
  ``ExploringCostEvaluator(capture_analysis=True)`` and a
  ``LatentAnalysisCallback`` (wired via ``solver/cem_latent_analysis``)
  harvests both the solver-level elites and the evaluator seam
  (``final``, ``goal_cost_per_sample``, ``disagreement``, ``cost``,
  ``z_goal``) into a single ``cb.last_analysis`` dict after every replan.
* The rollout loop drives the policy through the public
  ``world.envs.step`` / ``world.policy.get_action`` seams (there is no
  ``world.step``); it is forced single-env (single-case analysis).

A full run needs a real trained checkpoint (GPU); the argument/Hydra
wiring is exercised on CPU by the smoke in the task scratchpad.
"""

import json
import os
from copy import deepcopy
from pathlib import Path

os.environ['MUJOCO_GL'] = 'egl'

import time

import hydra
import imageio
import numpy as np
import stable_pretraining as spt
import torch
from loguru import logger as logging
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

import stable_worldmodel as swm
from stable_worldmodel.planning import ExploringCostEvaluator
from stable_worldmodel.planning.solver.callbacks import LatentAnalysisCallback

from plot_latent_analysis import plot_latent_analysis


def img_transform(cfg):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def get_episodes_length(dataset, episodes):
    col_name = (
        'episode_idx' if 'episode_idx' in dataset.column_names else 'ep_idx'
    )

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data('step_idx')
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    dataset = swm.data.load_dataset(
        dataset_name,
        cache_dir=cfg.get('cache_dir', None),
        keys_to_cache=list(cfg.dataset.keys_to_cache),
    )
    return dataset


def resize_hwc_to_env(
    frames: np.ndarray, target_hw: tuple[int, int]
) -> np.ndarray:
    if tuple(frames.shape[-3:-1]) == target_hw:
        return frames
    tensor = torch.from_numpy(np.ascontiguousarray(frames)).float()
    tensor = tensor.movedim(-1, -3)  # (..., H, W, C) -> (..., C, H, W)
    flat = tensor.reshape(-1, *tensor.shape[-3:])
    flat = torch.nn.functional.interpolate(
        flat,
        size=target_hw,
        mode='bilinear',
        align_corners=False,
    )
    out = flat.reshape(*frames.shape[:-3], flat.shape[-3], *target_hw).movedim(
        -3, -1
    )
    return out.clamp(0, 255).to(torch.uint8).numpy()


def encode_single_frame_latent(policy, model, infos):
    return encode_pixels_latent(policy, model, infos['pixels'])


def encode_pixels_latent(policy, model, pixels):
    encode_info = {
        'pixels': pixels.copy(),
    }
    prepared = policy._prepare_info(encode_info)
    device = next(model.parameters()).device
    encoded = model.encode(
        {
            'pixels': prepared['pixels'].to(device),
        }
    )
    return encoded['emb'][:, -1, :].detach().cpu()


def extract_topk_record(analysis, z_t, env_idx=0):
    """Slice one env out of the harvested ``cb.last_analysis`` dict.

    ``analysis`` merges the solver-level elites (``topk_inds``) with the
    ExploringCostEvaluator seam (``final`` ``(B, S, K, D)``,
    ``goal_cost_per_sample`` ``(B, S, K)``, ``disagreement`` ``(B, S)``,
    ``cost`` ``(B, S)``, ``z_goal`` ``(B, D)``) — the same quantities dev
    read from ``solver._last_latent_analysis`` +
    ``model._last_latent_analysis``, now in one place.
    """
    topk_inds = analysis['topk_inds'][env_idx]
    final = analysis['final'][env_idx]
    goal_cost_per_sample = analysis['goal_cost_per_sample'][env_idx]
    disagreement = analysis['disagreement'][env_idx]
    cost = analysis['cost'][env_idx]

    return {
        'topk_inds': topk_inds.clone(),
        'pred_all_final': final.clone(),
        'goal_cost_all': goal_cost_per_sample.clone(),
        'disagreement_all': disagreement.clone(),
        'cost_total_all': cost.clone(),
        'pred_topk_final': final[topk_inds].clone(),
        'goal_cost_topk': goal_cost_per_sample[topk_inds].clone(),
        'disagreement_topk': disagreement[topk_inds].clone(),
        'cost_total_topk': cost[topk_inds].clone(),
        'z_t': z_t[env_idx].clone(),
        'z_goal': analysis['z_goal'][env_idx].clone(),
    }


def _build_evaluator(cfg, model):
    """Build an ExploringCostEvaluator with capture enabled.

    Reads exploration knobs from ``cfg.objective`` when it is an
    ``ExplorationCost`` (else the dev defaults apply); ``capture_analysis``
    is forced on so the ``LatentAnalysisCallback`` seam is populated.
    """
    objective = hydra.utils.instantiate(cfg.objective)
    return ExploringCostEvaluator(
        model,
        n_samples=int(getattr(objective, 'n_samples', 1)),
        disagreement_weight=float(
            getattr(objective, 'disagreement_weight', 0.0)
        ),
        disagreement_signal=getattr(
            objective, 'disagreement_signal', 'final_var'
        ),
        normalize=getattr(objective, 'normalize', 'zscore'),
        capture_analysis=True,
    )


def _attach_latent_callback(solver, evaluator):
    """Return the LatentAnalysisCallback on ``solver``, wiring in ``cost``.

    The ``solver/cem_latent_analysis`` config declares the callback with
    ``cost: null``; inject the runtime evaluator so its ``_last_analysis``
    seam is harvested. If no such callback is configured, attach one so
    the script still captures.
    """
    for cb in getattr(solver, 'callbacks', []):
        if isinstance(cb, LatentAnalysisCallback):
            cb.cost = evaluator
            if cb.n_steps is None:
                cb.n_steps = getattr(solver, 'n_steps', None)
            return cb

    cb = LatentAnalysisCallback(
        cost=evaluator, n_steps=getattr(solver, 'n_steps', None)
    )
    if not hasattr(solver, 'callbacks') or solver.callbacks is None:
        solver.callbacks = []
    solver.callbacks.append(cb)
    return cb


@hydra.main(version_base=None, config_path='./config', config_name='pusht')
def run(cfg: DictConfig):
    """Run single-case latent analysis for a world model evaluation."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block
        <= cfg.eval.eval_budget
    ), 'Planning horizon must be smaller than or equal to eval_budget'

    latent_cfg = cfg.get('latent_analysis')
    if latent_cfg is None or not latent_cfg.get('enabled', False):
        raise ValueError(
            'latent_analysis.enabled must be true for '
            'eval_wm_latent_analysis.py'
        )

    # single-case analysis: one env, one rollout
    cfg.world.num_envs = 1
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    transform = {
        'pixels': img_transform(cfg),
        'goal': img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset
    col_name = (
        'episode_idx' if 'episode_idx' in dataset.column_names else 'ep_idx'
    )
    ep_indices, _ = np.unique(
        stats_dataset.get_col_data(col_name), return_index=True
    )

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ['pixels']:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != 'action':
            process[f'goal_{col}'] = process[col]

    policy_name = cfg.get('policy', 'random')
    if policy_name == 'random':
        raise ValueError(
            'latent analysis requires a trained world model policy'
        )

    model = swm.wm.utils.load_pretrained(cfg.policy, cache_dir=cfg.cache_dir)
    model = model.to('cuda')
    model = model.eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True

    # cost + solver + latent-analysis capture (new planning seams)
    evaluator = _build_evaluator(cfg, model)
    config = swm.PlanConfig(**cfg.plan_config)
    solver = hydra.utils.instantiate(cfg.solver, cost=evaluator)
    latent_cb = _attach_latent_callback(solver, evaluator)
    policy = swm.policy.WorldModelPolicy(
        solver=solver, config=config, process=process, transform=transform
    )

    checkpoint_root = swm.data.utils.get_cache_dir(
        cfg.cache_dir, sub_folder='checkpoints'
    )
    results_path = Path(checkpoint_root, cfg.policy).parent

    # Reproduce the original eval sampling logic, but select a single
    # rollout from a larger sampled pool.
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {
        ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)
    }
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    valid_mask = dataset.get_col_data('step_idx') <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), 'valid starting points found for evaluation.')

    source_num_eval = int(latent_cfg.get('source_num_eval', 50))
    rollout_index = int(latent_cfg.get('rollout_index', 4))
    if source_num_eval <= rollout_index:
        raise ValueError(
            f'rollout_index={rollout_index} must be smaller than '
            f'source_num_eval={source_num_eval}'
        )
    if source_num_eval > len(valid_indices) - 1:
        raise ValueError(
            f'source_num_eval={source_num_eval} exceeds available '
            f'valid starts={len(valid_indices) - 1}'
        )

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices) - 1, size=source_num_eval, replace=False
    )
    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    sampled_episodes = dataset.get_col_data(col_name)[random_episode_indices]
    sampled_start_idx = dataset.get_col_data('step_idx')[
        random_episode_indices
    ]

    selected_episode = int(sampled_episodes[rollout_index])
    selected_start_step = int(sampled_start_idx[rollout_index])

    eval_episodes = np.array([selected_episode])
    eval_start_idx = np.array([selected_start_step])

    world.set_policy(policy)

    start_time = time.time()

    # Copied/adapted setup from world._evaluate_from_dataset(...)
    ep_idx_arr = np.array(eval_episodes)
    start_steps_arr = np.array(eval_start_idx)
    end_steps = start_steps_arr + cfg.eval.goal_offset_steps + 1
    data = dataset.load_chunk(ep_idx_arr, start_steps_arr, end_steps)
    columns = dataset.column_names

    init_step_per_env = {}
    goal_step_per_env = {}
    for col in columns:
        init_step_per_env[col] = []
        goal_step_per_env[col] = []

    for ep in data:
        for col in columns:
            if col.startswith('goal'):
                continue
            if col.startswith('pixels'):
                ep[col] = ep[col].permute(0, 2, 3, 1)

            if not isinstance(ep[col], (torch.Tensor | np.ndarray)):
                continue

            init_data = ep[col][0]
            goal_data = ep[col][-1]

            if not isinstance(init_data, (np.ndarray | torch.Tensor)):
                continue

            init_data = (
                init_data.numpy()
                if isinstance(init_data, torch.Tensor)
                else init_data
            )
            goal_data = (
                goal_data.numpy()
                if isinstance(goal_data, torch.Tensor)
                else goal_data
            )

            init_step_per_env[col].append(init_data)
            goal_step_per_env[col].append(goal_data)

    init_step = {
        k: np.stack(v) for k, v in deepcopy(init_step_per_env).items()
    }

    goal_step = {}
    for key, value in goal_step_per_env.items():
        key = 'goal' if key == 'pixels' else f'goal_{key}'
        goal_step[key] = np.stack(value)

    seeds = init_step.get('seed')
    vkey = 'variation.'
    variations_dict = {
        k.removeprefix(vkey): v
        for k, v in init_step.items()
        if k.startswith(vkey)
    }

    options = [{} for _ in range(world.num_envs)]
    if len(variations_dict) > 0:
        for i in range(world.num_envs):
            options[i]['variation'] = list(variations_dict.keys())
            options[i]['variation_values'] = {
                k: v[i] for k, v in variations_dict.items()
            }

    init_step.update(deepcopy(goal_step))
    world.reset(seed=seeds, options=options)

    callables = OmegaConf.to_container(cfg.eval.get('callables'), resolve=True)
    callables = callables or []
    for i in range(world.num_envs):
        env_unwrapped = world.envs.envs[i].unwrapped
        for spec in callables:
            method_name = spec['method']
            if not hasattr(env_unwrapped, method_name):
                continue

            method = getattr(env_unwrapped, method_name)
            args = spec.get('args', spec)
            prepared_args = {}
            for args_name, args_data in args.items():
                value = args_data.get('value', None)
                is_in_dataset = args_data.get('in_dataset', True)
                if is_in_dataset:
                    if value not in init_step:
                        continue
                    prepared_args[args_name] = deepcopy(init_step[value][i])
                else:
                    prepared_args[args_name] = args_data.get('value')
            method(**prepared_args)

    shape_prefix = world.infos['pixels'].shape[:2]
    env_pixel_shape = world.infos['pixels'].shape[-3:]
    init_step = {
        k: np.broadcast_to(v[:, None, ...], shape_prefix + v.shape[1:])
        for k, v in init_step.items()
    }
    goal_step = {
        k: np.broadcast_to(v[:, None, ...], shape_prefix + v.shape[1:])
        for k, v in goal_step.items()
    }

    world.infos.update(deepcopy(init_step))
    world.infos.update(deepcopy(goal_step))
    z_demo_final = encode_pixels_latent(
        world.policy, model, goal_step['goal']
    )[0]

    save_video = bool(cfg.output.get('save_video', True))
    target_hw = tuple(env_pixel_shape[:2])
    if save_video:
        target_frames = torch.stack([ep['pixels'] for ep in data]).numpy()
        target_frames = resize_hwc_to_env(target_frames, target_hw)
        video_frames = np.empty(
            (world.num_envs, cfg.eval.eval_budget, *env_pixel_shape),
            dtype=np.uint8,
        )

    metrics = {
        'success_rate': 0.0,
        'episode_successes': np.zeros(len(eval_episodes)),
        'seeds': seeds,
    }

    pending_records = []
    completed_records = []

    for step_idx in range(cfg.eval.eval_budget):
        if save_video:
            video_frames[:, step_idx] = resize_hwc_to_env(
                world.infos['pixels'][:, -1], target_hw
            )

        action_buffer_was_empty = len(world.policy._action_buffer[0]) == 0

        z_t_before_step = None
        if action_buffer_was_empty:
            z_t_before_step = encode_single_frame_latent(
                world.policy, model, world.infos
            )

        world.infos.update(deepcopy(goal_step))
        # public step seams (no world.step()): plan then advance the pool
        actions = world.policy.get_action(world.infos)
        (
            _,
            world.rewards,
            world.terminateds,
            world.truncateds,
            world.infos,
        ) = world.envs.step(actions)

        metrics['episode_successes'] = np.logical_or(
            metrics['episode_successes'], world.terminateds
        )

        if action_buffer_was_empty:
            analysis = latent_cb.last_analysis
            if analysis is not None and 'final' in analysis:
                target_t_record = 25 if len(pending_records) == 0 else 50
                pending_records.append(
                    {
                        'target_t': target_t_record,
                        'cem_call_idx': len(pending_records),
                        **extract_topk_record(
                            analysis, z_t_before_step, env_idx=0
                        ),
                    }
                )
                latent_cb.last_analysis = None

        env_t = step_idx + 1
        for record in pending_records:
            if 'z_exec_final' not in record and env_t == record['target_t']:
                record['z_exec_final'] = encode_single_frame_latent(
                    world.policy, model, world.infos
                )[0]
                record['z_demo_final'] = z_demo_final.clone()
                record['z_gt_final'] = z_demo_final.clone()
                record['terminated'] = bool(world.terminateds[0])
                env = world.envs.envs[0].unwrapped
                qpos_source = getattr(env, 'data', None)
                if qpos_source is None:
                    qpos_source = getattr(env, '_data', None)
                if qpos_source is not None and hasattr(qpos_source, 'qpos'):
                    record['qpos_xy'] = torch.as_tensor(
                        qpos_source.qpos[:2].copy()
                    )
                else:
                    logging.warning(
                        'No qpos on unwrapped env; logging zeros for qpos_xy.'
                    )
                    record['qpos_xy'] = torch.zeros(2)
                completed_records.append(record)

    completed_records = sorted(completed_records, key=lambda x: x['target_t'])

    if len(completed_records) != 2:
        raise RuntimeError(
            f'Expected 2 completed records, got {len(completed_records)}'
        )

    metrics['success_rate'] = (
        float(np.sum(metrics['episode_successes']))
        / len(eval_episodes)
        * 100.0
    )
    end_time = time.time()

    output_dir = (
        results_path
        / str(latent_cfg.get('output_subdir', 'latent_analysis'))
        / str(latent_cfg.get('run_name', 'single_case'))
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        output_dir / 'single_case_data.npz',
        pred_all_final=np.stack(
            [r['pred_all_final'].numpy() for r in completed_records]
        ),
        goal_cost_all=np.stack(
            [r['goal_cost_all'].numpy() for r in completed_records]
        ),
        disagreement_all=np.stack(
            [r['disagreement_all'].numpy() for r in completed_records]
        ),
        cost_total_all=np.stack(
            [r['cost_total_all'].numpy() for r in completed_records]
        ),
        pred_topk_final=np.stack(
            [r['pred_topk_final'].numpy() for r in completed_records]
        ),
        goal_cost_topk=np.stack(
            [r['goal_cost_topk'].numpy() for r in completed_records]
        ),
        disagreement_topk=np.stack(
            [r['disagreement_topk'].numpy() for r in completed_records]
        ),
        cost_total_topk=np.stack(
            [r['cost_total_topk'].numpy() for r in completed_records]
        ),
        topk_inds=np.stack(
            [r['topk_inds'].numpy() for r in completed_records]
        ),
        z_t=np.stack([r['z_t'].numpy() for r in completed_records]),
        z_goal=np.stack([r['z_goal'].numpy() for r in completed_records]),
        z_demo_final=np.stack(
            [r['z_demo_final'].numpy() for r in completed_records]
        ),
        z_exec_final=np.stack(
            [r['z_exec_final'].numpy() for r in completed_records]
        ),
        z_gt_final=np.stack(
            [r['z_gt_final'].numpy() for r in completed_records]
        ),
        qpos_xy=np.stack([r['qpos_xy'].numpy() for r in completed_records]),
        target_t=np.array([r['target_t'] for r in completed_records]),
        cem_call_idx=np.array([r['cem_call_idx'] for r in completed_records]),
        terminated=np.array([r['terminated'] for r in completed_records]),
    )

    summary = []
    for record in completed_records:
        pred = record['pred_all_final']
        z_cloud = pred.mean(dim=(0, 1))
        d_pred = z_cloud - record['z_t']
        d_gt = record['z_demo_final'] - record['z_t']
        elite_pred = record['pred_topk_final']
        elite_mean = elite_pred.mean(dim=1)
        elite_dist = torch.norm(elite_mean - record['z_demo_final'], dim=-1)
        disagreement = record['disagreement_topk'].numpy()
        elite_dist_np = elite_dist.numpy()

        # Rank-correlation without adding a new dependency.
        v_rank = np.argsort(np.argsort(disagreement))
        d_rank = np.argsort(np.argsort(-elite_dist_np))
        rho = float(np.corrcoef(v_rank, d_rank)[0, 1])

        summary.append(
            {
                'target_t': int(record['target_t']),
                'cem_call_idx': int(record['cem_call_idx']),
                'cos_align': torch.nn.functional.cosine_similarity(
                    d_pred.unsqueeze(0), d_gt.unsqueeze(0)
                ).item(),
                'dist_gt': torch.norm(z_cloud - record['z_demo_final']).item(),
                'dist_exec': torch.norm(
                    z_cloud - record['z_exec_final']
                ).item(),
                'best_of_1500': torch.norm(
                    pred.reshape(-1, pred.shape[-1]) - record['z_demo_final'],
                    dim=-1,
                )
                .min()
                .item(),
                'rho': rho,
                'terminated': bool(record['terminated']),
            }
        )

    with (output_dir / 'single_case_summary.json').open('w') as f:
        json.dump(summary, f, indent=2)

    manifest = {
        'source_num_eval': source_num_eval,
        'rollout_index': rollout_index,
        'sampled_eval_episodes': sampled_episodes.tolist(),
        'sampled_eval_start_idx': sampled_start_idx.tolist(),
        'selected_episode': selected_episode,
        'selected_start_step': selected_start_step,
        'seed': int(cfg.seed),
        'policy': str(cfg.policy),
        'eval_budget': int(cfg.eval.eval_budget),
        'goal_offset_steps': int(cfg.eval.goal_offset_steps),
    }
    with (output_dir / 'rollout_manifest.json').open('w') as f:
        json.dump(manifest, f, indent=2)

    if save_video:
        rollout_name = f'rollout_{rollout_index}.mp4'
        out = imageio.get_writer(
            output_dir / rollout_name,
            fps=15,
            codec='libx264',
        )
        goals = np.vstack([target_frames[0, -1], target_frames[0, -1]])
        target_len = target_frames.shape[1]
        for t in range(cfg.eval.eval_budget):
            stacked_frame = np.vstack(
                [video_frames[0, t], target_frames[0, t % target_len]]
            )
            frame = np.hstack([stacked_frame, goals])
            out.append_data(frame)
        out.close()

    if latent_cfg.get('save_plot', True):
        plot_latent_analysis(
            input_dir=output_dir,
            output_path=output_dir / 'single_case_compare.png',
        )

    print(metrics)

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open('a') as f:
        f.write('\n')
        f.write('==== CONFIG ====\n')
        f.write(OmegaConf.to_yaml(cfg))
        f.write('\n')
        f.write('==== RESULTS ====\n')
        f.write(f'metrics: {metrics}\n')
        f.write(f'evaluation_time: {end_time - start_time} seconds\n')
        f.write(f'latent_analysis_dir: {output_dir}\n')
        f.write(f'rollout_index: {rollout_index}\n')
        f.write(f'selected_episode: {selected_episode}\n')
        f.write(f'selected_start_step: {selected_start_step}\n')


if __name__ == '__main__':
    run()
