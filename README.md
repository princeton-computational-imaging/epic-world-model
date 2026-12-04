# EpicWorldModel: Exploration-driven Planning with Latent World Models

[Project page](https://princeton-computational-imaging.github.io/epic-world-model/) ·
[arXiv](https://arxiv.org/abs/2610.05996)

Code for training and evaluating EpicWorldModel, a stochastic JEPA world
model whose flow-matching predictor samples several plausible futures. At
planning time the disagreement between those futures is used as an
exploration bonus in CEM, which helps when the goal is occluded or out of
view.

This repository is built on
[`stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel)
(commit `0ef3856`) and keeps its package name, `stable_worldmodel`. Use a
dedicated environment: it cannot be installed next to the upstream package.

## What this repository adds

| Component | Location |
|---|---|
| Flow-matching and iMeanFlow predictors (`LeWM_FM`) | `stable_worldmodel/wm/lewm_fm/`, `scripts/train/lewm_fm.py` |
| Exploration objective and evaluator | `stable_worldmodel/planning/objective.py` (`ExplorationCost`), `stable_worldmodel/planning/evaluator.py` (`ExploringCostEvaluator`) |
| Partially observable tasks | `stable_worldmodel/envs/car_racing/`, `labmaze/`, `ogbench/visual_*`, `robocasa_kitchen/` |
| Frozen DINOv3 encoder | `stable_worldmodel/wm/dinov3_encoder.py` |
| Latent-to-pixel decoders | `stable_worldmodel/wm/decoder.py`, `scripts/train/decoder.py` |
| Training presets | `scripts/train/config/experiment/` |
| Evaluation presets | `scripts/plan/config/`, `scripts/plan/config/experiment/` |
| Data collection and conversion | `scripts/data/` |

## Installation

```bash
uv venv --python=3.10 && source .venv/bin/activate
uv pip install -e ".[train,env,format]" --group dev
```

Datasets and checkpoints are read from and written to `$STABLEWM_HOME`
(default `~/.stable_worldmodel`), under `datasets/` and `checkpoints/`.
MuJoCo-based environments need `MUJOCO_GL=egl` on headless machines.

`transformers` is capped below 5.8: later releases rename the ViT attention
weights, and checkpoints trained with this code then fail to load.

The RoboCasa `*_dino3` models use a frozen DINOv3-ViT-S/16 encoder from the
gated
[`facebook/dinov3-vits16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)
repository: accept its licence on Hugging Face and run `hf auth login` once
(details in [`docs/guides/robocasa.md`](docs/guides/robocasa.md)).

RoboCasa has conflicting dependency pins and needs its own environment;
see [`docs/guides/robocasa.md`](docs/guides/robocasa.md).

## Data

The datasets we collected for Visual PointMaze Giant, Car Racing and LabMaze
are on Hugging Face at
[`pci-lab/epic-world-model`](https://huggingface.co/datasets/pci-lab/epic-world-model).
Their layout matches the dataset names in the configs, so download them
straight into the dataset folder:

```bash
hf download pci-lab/epic-world-model --repo-type dataset \
    --exclude "preview/*" --local-dir ~/.stable_worldmodel/datasets
```

Visual AntMaze Giant and Visual Scene use the datasets published by
[OGBench](https://github.com/seohongpark/ogbench); convert their `.npz`
files to the names the presets expect:

```bash
python scripts/data/convert_ogbench_visual.py \
    data/visual-antmaze-giant-navigate-v0.npz \
    --name visual_antmaze/visual_giant_navigate_v0
python scripts/data/convert_ogbench_visual.py \
    data/visual-antmaze-giant-navigate-v0-val.npz \
    --name visual_antmaze/visual_giant_navigate_v0_val

python scripts/data/convert_ogbench_visual.py \
    data/visual-scene-noisy-v0.npz \
    --name visual_scene/visual-scene-noisy-v0
python scripts/data/convert_ogbench_visual.py \
    data/visual-scene-noisy-v0-val.npz \
    --name visual_scene/visual-scene-noisy-v0-val
```

To collect Car Racing or LabMaze data yourself, run the scripted experts and
merge the shards:

```bash
python scripts/data/collect_car_racing.py
python scripts/data/collect_labmaze.py
swm merge <dataset>/shard_0 <dataset>/shard_1 ... -o <dataset>/combined -f hdf5
```

The dataset each preset expects is the `dataset.name` entry of its file in
`scripts/train/config/data/`.

## Training

```bash
# EpicWorldModel with the iMeanFlow predictor
python scripts/train/lewm_fm.py +experiment=lewm_visual_pointmaze_giant_imf

# EpicWorldModel with the flow-matching predictor
python scripts/train/lewm_fm.py +experiment=lewm_visual_pointmaze_giant_fm

# Deterministic LeWorldModel baseline
python scripts/train/lewm.py +experiment=lewm_visual_pointmaze_giant_ar
```

Weights & Biases logging is enabled in the presets; set `WANDB_ENTITY` or
pass `wandb.enabled=false`. The other baselines have their own trainers in
`scripts/train/` (`pldm.py`, `prejepa.py`, `gciql.py`, `gcivl.py`).

## Evaluation

```bash
# Exploration-driven planning
python scripts/plan/eval_wm.py --config-name visual_pointmaze_giant \
    +experiment=visual_pointmaze_giant_imf_explore \
    policy=<run_name>/weights_epoch_<N>.pt

# Deterministic baseline
python scripts/plan/eval_wm.py --config-name visual_pointmaze_giant \
    +experiment=visual_pointmaze_giant_ar \
    policy=<run_name>/weights_epoch_<N>.pt
```

`policy` is a path relative to `$STABLEWM_HOME/checkpoints/`. The exploration
bonus is controlled by `objective.disagreement_weight` and the number of
sampled futures by `objective.n_samples`.

## Checkpoints

Pretrained checkpoints of our models (iMeanFlow and flow matching, one per
task) are on Hugging Face at
[`pci-lab/epic-world-model`](https://huggingface.co/pci-lab/epic-world-model).
Download them into the checkpoint folder and pass the subfolder as `policy`:

```bash
hf download pci-lab/epic-world-model --exclude "assets/*" \
    --local-dir ~/.stable_worldmodel/checkpoints/epic-world-model

python scripts/plan/eval_wm.py --config-name visual_pointmaze_giant \
    +experiment=visual_pointmaze_giant_imf_explore \
    policy=epic-world-model/visual_pointmaze_giant_imf
```

The model card lists every checkpoint with its evaluation config. The
RoboCasa checkpoints do not contain the DINOv3 encoder; it is downloaded from
Meta's repository as described above.

## Tests

```bash
MUJOCO_GL=egl pytest
```

## Citation

```bibtex
@inproceedings{feng2026epicworldmodel,
    title     = {EpicWorldModel: Exploration-driven Planning with Latent World Models},
    author    = {Feng, Bowen and Ost, Julian and Mei, May and Majumdar, Anirudha and Heide, Felix},
    booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
    year      = {2026},
}
```

## License and acknowledgements

This repository is released under the Apache License 2.0; see
[`LICENSE`](LICENSE). It is derived from `stable-worldmodel` (© GalilAI-group),
which was published under the MIT License; its copyright and permission
notice is retained in [`LICENSE-stable-worldmodel`](LICENSE-stable-worldmodel),
as that licence requires. The library's own
documentation is at <https://galilai-group.github.io/stable-worldmodel/>.
