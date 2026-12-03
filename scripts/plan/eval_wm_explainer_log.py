"""Run `eval_wm.py`'s evaluation while logging every CEM replan in full.

Used to build the PointMaze method-explainer video from real planner
internals. Evaluation behaviour is identical to `eval_wm.py` (dataset
mode); the only additions are read-only hooks:

- a solver callback (`ExplainerCallback`, appended to `solver.callbacks`)
  keeps, for every CEM iteration, the per-candidate goal cost (per flow
  sample), the disagreement and the ranked cost, and for the iterations
  in `KEEP_ITERS` the full `(S, K, D)` predicted final latents plus the
  action candidates. These quantities are read from the
  `ExplorationCost(capture_analysis=True)` stash
  (`ShootingCostEvaluator.objective._last_analysis`), which the objective
  refreshes on every `get_cost` call; the solver calls the callback right
  after each `get_cost`, so the stash always belongs to that iteration.
- a `WorldModelPolicy` replan callback finalises the replan record and
  re-rolls the chosen mean plan once through `policy.imagine`, grabbing
  the K folded flow draws of that rollout with a forward hook on the
  objective (the executed plan's latent cloud).
- `policy.get_action` is wrapped so that at every env step the egocentric
  frame, the agent xy, the success flag and the encoded current latent
  `z_t` are recorded (the pre-migration `World` step callback no longer
  exists; `get_action` runs once per env step with the current infos).

One `.npz` per episode (env) is written to
`<resolve_results_dir(cfg)>/<explainer_log.run_name>/ep_{e:02d}.npz`
together with `meta.json` and the eval videos. Keys per episode:
`frames (budget+1, H, W, 3) u8`, `xy (budget+1, 2)`,
`z_t (budget+1, D)`, `success (budget+1,) bool`, `goal_xy (2,)`,
`goal_img (H, W, 3) u8`, `replan_steps (R,)` and, per replan `r`
(prefix `r{r}_`): `z_goal (D,)`, `plan_mean (H, A)`, `plan_var (H, A)`,
`exec_pred (1, K, T, D) f16`, `goal_cost (n_iters, S, K)`,
`disagreement (n_iters, S)`, `cost (n_iters, S)`,
`final (len(KEEP_ITERS), S, K, D) f16`,
`actions (len(KEEP_ITERS), S, H, A)`.

Differences to the pre-migration log (all documented here on purpose):

- Objective: the exploration cost must be an `ExplorationCost` objective
  (`objective=exploration`); the script switches its `capture_analysis`
  on. Model-side knobs go through `+policy_overrides.*`
  (`n_flow_samples` must equal `objective.n_samples`; `n_flow_steps` is
  the old `exploration.n_flow_steps`), the weight is
  `objective.disagreement_weight`.
- `exec_pred`: `policy.imagine` is a single-candidate rollout under the
  planner's own cost. Its latent time axis is the model's `T` (history
  included); the old `_capture_predictions` path had the same layout
  but is no longer available. The K flow draws are those of one
  rollout call (shape `(1, K, T, D)`), as before.
- Envs that do not replan at a given replan (already terminated) have
  no row in the solver output; their arrays for that replan are NaN
  (the old script assumed every env replans every time).
- `final` / `actions` use `KEEP_ITERS` restricted to `i < solver.n_steps`
  (identical to the old output for the default `n_steps=30`).
- `z_t` is allocated from the real embedding width instead of a guessed
  `192` fallback; `success[t]` is the raw per-step `world.terminateds`
  as before (True only on the step an env terminates).
- Only `eval.mode=dataset` is supported (as before); `compile` and the
  decoder are ignored.
"""

import os

os.environ['MUJOCO_GL'] = 'egl'

import json
import time

import hydra
import numpy as np
import torch
from eval_wm import (
    build_cost_evaluator,
    episode_col,
    get_dataset,
    get_episodes_length,
    img_transform,
    policy_extra_args,
    resolve_results_dir,
    wire_objective_scalers,
)
from loguru import logger as logging
from omegaconf import DictConfig, OmegaConf, open_dict
from PIL import Image
from sklearn import preprocessing

import stable_worldmodel as swm
from stable_worldmodel.planning.solver.callbacks import Callback

KEEP_ITERS = (0, 1, 2, 3, 5, 9, 14, 19, 29)


###########################
## Solver-side capture   ##
###########################


class ExplainerCallback(Callback):
    """Per-CEM-iteration capture of the exploration objective's internals.

    Appended to `CEMSolver.callbacks`; invoked after every `get_cost`
    call, when `objective._last_analysis` (published by
    `ExplorationCost(capture_analysis=True)`) holds that iteration's
    `final`, `goal_cost_per_sample`, `disagreement`, `cost` and `z_goal`.
    The solver may split the replanning envs into chunks of
    `batch_size`; chunks are concatenated again by `collect()`.
    """

    name = 'ExplainerCallback'

    def __init__(self, objective, keep_iters=KEEP_ITERS):
        super().__init__()
        self.objective = objective
        self.keep_iters = tuple(keep_iters)
        self._chunks: list[dict] = []

    def reset(self):
        super().reset()
        self._chunks = []

    def start_batch(self):
        super().start_batch()
        self._chunks.append({'z_goal': None, 'iters': {}})

    def compute(self, **state):
        rec = getattr(self.objective, '_last_analysis', None)
        if rec is None:
            raise RuntimeError(
                'objective publishes no _last_analysis; build it with '
                'capture_analysis=True'
            )
        it = int(state['step'])
        entry = {
            'goal_cost': rec['goal_cost_per_sample'].float().numpy(),
            'disagreement': rec['disagreement'].float().numpy(),
            'cost': rec['cost'].float().numpy(),
        }
        if it == 0:
            self._chunks[-1]['z_goal'] = rec['z_goal'].float().numpy()
        if it in self.keep_iters:
            entry['final'] = rec['final'].half().numpy()
            entry['actions'] = state['candidates'].float().cpu().numpy()
        self._chunks[-1]['iters'][it] = entry

    def collect(self, n_iters: int) -> dict:
        """Merge chunks into per-replan arrays with a leading env axis."""
        keep = [i for i in self.keep_iters if i < n_iters]

        def cat(fn):
            return np.concatenate([fn(c) for c in self._chunks], axis=0)

        def per_iter(key, its):
            return cat(
                lambda c: np.stack([c['iters'][i][key] for i in its], axis=1)
            )

        out = {'z_goal': cat(lambda c: c['z_goal'])}
        for key in ('goal_cost', 'disagreement', 'cost'):
            out[key] = per_iter(key, range(n_iters))
        out['final'] = per_iter('final', keep)
        out['actions'] = per_iter('actions', keep)
        return out


class ReplanLog:
    """`WorldModelPolicy` replan hook that stores one record per replan."""

    def __init__(self, solver_cb, objective, n_iters):
        self.solver_cb = solver_cb
        self.objective = objective
        self.n_iters = int(n_iters)
        self.replans: list[dict] = []
        self.step = 0  # env step at which the next replan happens
        self._grab = False
        self._grabbed = None
        self._warned = False
        # Read-only tap on the objective input: during `policy.imagine`
        # it yields all K folded flow draws, which `imagine` itself
        # reduces to the first one.
        objective.register_forward_hook(self._tap)

    def _tap(self, module, args, output):
        if self._grab:
            self._grabbed = args[0][module.pred_key].detach().float().cpu()

    def __call__(self, policy, env_idx, info_dict, outputs):
        rep = self.solver_cb.collect(self.n_iters)
        rep['step'] = self.step
        rep['rows'] = {int(e): r for r, e in enumerate(env_idx)}
        rep['plan_mean'] = outputs['actions'].float().numpy()
        rep['plan_var'] = outputs['var'][-1].float().numpy()

        self._grab, self._grabbed = True, None
        try:
            policy.imagine(info_dict, outputs['actions'])
        except (AttributeError, KeyError) as e:
            if not self._warned:
                logging.warning(f'exec_pred capture disabled: {e}')
                self._warned = True
        finally:
            self._grab = False
        if self._grabbed is not None:
            # (B, K, T, D) -> (B, 1, K, T, D), like the old capture
            rep['exec_pred'] = self._grabbed[:, None].half().numpy()
        self.replans.append(rep)


###########################
## Per-step recording    ##
###########################


class StepRecorder:
    """Records frame / agent xy / success / z_t at every env step.

    `on_step` is called from the wrapped `policy.get_action`, i.e. before
    stepping, with the infos of step `t` (index `t` of the logs);
    `finish` records the post-final-step observation from `world.infos`.
    """

    def __init__(self, world, policy, model, budget):
        self.world, self.policy, self.model = world, policy, model
        self.budget = int(budget)
        self.t = 0
        n = world.num_envs
        self.frames = None
        self.xy = np.zeros((n, self.budget + 1, 2), dtype=np.float32)
        self.z_t = None
        self.success = np.zeros((n, self.budget + 1), dtype=bool)
        self.goal_xy = None
        self.goal_img = None

    def _agent_xy(self):
        return np.stack(
            [
                np.asarray(e.unwrapped.data.qpos[:2], dtype=np.float32)
                for e in self.world.envs.envs
            ]
        )

    def _goal_xy(self):
        out = []
        for e in self.world.envs.envs:
            g = getattr(e.unwrapped, 'cur_goal_xy', None)
            out.append(np.full(2, np.nan) if g is None else np.asarray(g))
        return np.stack(out).astype(np.float32)

    def _encode_current(self, infos):
        prepared = self.policy._prepare_info(
            {'pixels': np.array(infos['pixels'])}
        )
        device = next(self.model.parameters()).device
        with torch.no_grad():
            out = self.model.encode({'pixels': prepared['pixels'].to(device)})
        return out['emb'][:, -1].float().cpu().numpy()

    def record(self, infos, t):
        if t > self.budget:
            return
        px = np.asarray(infos['pixels'])[:, -1]
        if self.frames is None:
            n = self.world.num_envs
            self.frames = np.zeros(
                (n, self.budget + 1, *px.shape[1:]), dtype=np.uint8
            )
        if px.shape[1:] != self.frames.shape[2:]:
            hw = self.frames.shape[2:4][::-1]
            px = np.stack(
                [
                    np.asarray(Image.fromarray(f).resize(hw, Image.BILINEAR))
                    for f in px
                ]
            )
        self.frames[:, t] = px
        self.xy[:, t] = self._agent_xy()
        z = self._encode_current(infos)
        if self.z_t is None:
            self.z_t = np.zeros(
                (z.shape[0], self.budget + 1, z.shape[-1]), dtype=np.float32
            )
        self.z_t[:, t] = z
        self.success[:, t] = self.world.terminateds

    def on_step(self, infos):
        if self.t == 0:
            self.goal_xy = self._goal_xy()
            self.goal_img = np.asarray(infos['goal'])[:, -1].copy()
        self.record(infos, self.t)

    def finish(self):
        """Record the observation after the last executed step."""
        self.record(self.world.infos, self.t)


def install_step_hook(policy, rec, log):
    """Wrap `policy.get_action` to record every env step (read-only)."""
    orig_get_action = policy.get_action

    def get_action(info_dict, **kw):
        log.step = rec.t
        rec.on_step(info_dict)
        out = orig_get_action(info_dict, **kw)
        rec.t += 1
        return out

    policy.get_action = get_action


def _maze_meta(world):
    env = world.envs.envs[0].unwrapped
    meta = {}
    for k in ('maze_map', '_maze_unit', '_offset_x', '_offset_y'):
        if hasattr(env, k):
            meta[k] = np.asarray(getattr(env, k)).tolist()
    return meta


###########################
## npz assembly          ##
###########################


def episode_arrays(e, rec, log):
    """Flat `{key: array}` dict of env `e` (the keys of one `.npz`)."""
    arrs = {
        'frames': rec.frames[e],
        'xy': rec.xy[e],
        'z_t': rec.z_t[e],
        'success': rec.success[e],
        'goal_xy': rec.goal_xy[e],
        'goal_img': rec.goal_img[e],
        'replan_steps': np.array([r['step'] for r in log.replans]),
    }
    keys = (
        'z_goal',
        'plan_mean',
        'plan_var',
        'exec_pred',
        'goal_cost',
        'disagreement',
        'cost',
        'final',
        'actions',
    )
    for r, rep in enumerate(log.replans):
        row = rep['rows'].get(e)
        for key in keys:
            if key not in rep:
                continue
            a = rep[key]
            arrs[f'r{r}_{key}'] = (
                a[row] if row is not None else np.full_like(a[0], np.nan)
            )
    return arrs


###########################
## Entry point           ##
###########################


@hydra.main(version_base=None, config_path='./config', config_name='pusht')
def run(cfg: DictConfig):
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block
        <= cfg.eval.eval_budget
    ), 'Planning horizon must be smaller than or equal to eval_budget'
    if cfg.eval.get('mode', 'dataset') != 'dataset':
        raise ValueError('explainer log only supports eval.mode=dataset')
    if cfg.get('policy', 'random') == 'random':
        raise ValueError('Set policy=<checkpoint>; random has no planner.')
    if not str(cfg.objective.get('_target_', '')).endswith('ExplorationCost'):
        raise ValueError('explainer log needs objective=exploration')

    # -- setup identical to eval_wm.py (dataset mode)
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    img_dtype = torch.bfloat16 if cfg.get('bf16', False) else torch.float32
    transform = {
        'pixels': img_transform(cfg, img_dtype),
        'goal': img_transform(cfg, img_dtype),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    col_name = episode_col(dataset)
    ep_indices, _ = np.unique(
        dataset.get_col_data(col_name), return_index=True
    )

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ['pixels']:
            continue
        processor = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
        if col_data.ndim == 1:
            col_data = col_data.reshape(-1, 1)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor
        if col != 'action':
            goal_col = f'goal_{col}'
            alias_ok = True
            if goal_col in dataset.column_names:
                goal_data = dataset.get_col_data(goal_col)
                goal_dim = 1 if goal_data.ndim == 1 else goal_data.shape[-1]
                alias_ok = goal_dim == col_data.shape[-1]
            if alias_ok:
                process[goal_col] = process[col]

    extra_args = policy_extra_args(cfg)
    if extra_args:
        print(f'[eval] policy_overrides (extra_args): {extra_args}')
    model = swm.wm.utils.load_pretrained(cfg.policy, extra_args=extra_args)
    if cfg.get('bf16', False):
        model = model.to(torch.bfloat16)
    model = model.to('cuda').eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    config = swm.PlanConfig(**cfg.plan_config)

    # the only config change: publish the objective's latent stash
    with open_dict(cfg):
        cfg.objective.capture_analysis = True
    objective = hydra.utils.instantiate(cfg.objective)
    wire_objective_scalers(objective, process)
    cost = build_cost_evaluator(model, objective)
    solver = hydra.utils.instantiate(cfg.solver, cost=cost)

    n_iters = int(cfg.solver.n_steps)
    solver_cb = ExplainerCallback(objective)
    solver.callbacks.append(solver_cb)
    log = ReplanLog(solver_cb, objective, n_iters)
    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=config,
        process=process,
        transform=transform,
        replan_callbacks=[log],
    )

    out_dir = resolve_results_dir(cfg) / str(
        (cfg.get('explainer_log') or {}).get('run_name', 'explainer_log')
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # -- same episode sampling as eval_wm.py
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {
        ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)
    }
    max_start_per_row = np.array(
        [max_start_idx_dict[e] for e in dataset.get_col_data(col_name)]
    )
    valid_mask = dataset.get_col_data('step_idx') <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    g = np.random.default_rng(cfg.seed)
    rows = g.choice(
        len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False
    )
    rows = np.sort(valid_indices[rows])
    eval_episodes = dataset.get_col_data(col_name)[rows]
    eval_start_idx = dataset.get_col_data('step_idx')[rows]

    world.set_policy(policy)

    budget = int(cfg.eval.eval_budget)
    n = world.num_envs
    rec = StepRecorder(world, policy, model, budget)

    install_step_hook(policy, rec, log)

    autocast_ctx = torch.autocast(
        device_type='cuda',
        dtype=torch.bfloat16,
        enabled=cfg.get('bf16', False),
    )
    t0 = time.time()
    with autocast_ctx:
        metrics = world.evaluate(
            dataset=dataset,
            start_steps=eval_start_idx.tolist(),
            goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=budget,
            episodes_idx=eval_episodes.tolist(),
            callables=OmegaConf.to_container(
                cfg.eval.get('callables'), resolve=True
            ),
            video=out_dir / 'videos',
        )
        rec.finish()
    logging.info(f'metrics: {metrics}  ({time.time() - t0:.0f}s)')

    objective_cfg = OmegaConf.to_container(cfg.objective, resolve=True)
    meta = {
        'policy': cfg.policy,
        'goal_offset_steps': int(cfg.eval.goal_offset_steps),
        'eval_budget': budget,
        'exploration': objective_cfg,
        'objective': objective_cfg,
        'policy_overrides': extra_args,
        'plan_config': OmegaConf.to_container(cfg.plan_config),
        'solver': {
            k: v
            for k, v in OmegaConf.to_container(cfg.solver).items()
            if k not in ('cost', 'callbacks')
        },
        'keep_iters': [i for i in KEEP_ITERS if i < n_iters],
        'success_rate': float(metrics['success_rate']),
        'episode_successes': np.asarray(metrics['episode_successes']).tolist(),
        'dataset_rows': rows.tolist(),
        'episodes': eval_episodes.tolist(),
        'start_steps': eval_start_idx.tolist(),
        'replan_steps': [r['step'] for r in log.replans],
        'maze': _maze_meta(world),
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=1))

    for e in range(n):
        np.savez_compressed(
            out_dir / f'ep_{e:02d}.npz', **episode_arrays(e, rec, log)
        )
    logging.info(f'wrote {n} episode logs to {out_dir}')


if __name__ == '__main__':
    run()
