# BSMamba2

**BSMamba2: A Boundary-Sensitive Mamba2 Framework for Temporal Forgery Localization**

PyTorch implementation of BSMamba2 for localizing forged temporal segments in
audio-visual videos. The model operates on pre-extracted video and audio features.
It combines audio-visual relation fusion, temporal-channel Mamba2 processing with
a transition gate, a temporal feature pyramid, quality focal loss, and
distributional boundary regression.

This release contains the full model, training and evaluation code, and two
dataset configurations. It does not contain datasets, extracted features,
pretrained checkpoints, experiment outputs, or paper figures.

## Installation

The experimental environment uses Linux, Python 3.11.10, PyTorch 2.1.2 with
CUDA 11.8, and an NVIDIA RTX 4090. A compatible NVIDIA driver, CUDA toolkit
(including `nvcc` when building CUDA extensions), and a C++ compiler with OpenMP
support are needed. The model's fused Mamba2 kernels require CUDA.

```bash
conda create -n bsmamba2 python=3.11.10 -y
conda activate bsmamba2

python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install setuptools==75.1.0 wheel packaging==24.2 ninja==1.11.1.2 einops==0.8.0
python -m pip install -r requirements.txt --no-build-isolation

# Build the CPU temporal NMS extension inside this environment.
cd libs/utils
python -m pip install . --no-build-isolation
cd ../..
```

Rebuild NMS after changing PyTorch. The versions above match the development
environment; installation on a fresh machine also depends on its CUDA/compiler
setup. See the upstream [Mamba installation documentation](https://github.com/state-spaces/mamba/tree/v2.0.4)
for CUDA extension troubleshooting. No local modifications to `mamba_ssm` are
required: this release explicitly sets `chunk_size=64` and enables the fused
path to match the experimental configuration.

## Data and Features

Obtain LAV-DF or AVDeepfake1M and prepare their annotations and features separately.
The configurations use 384-dimensional visual features and 2048-dimensional
BYOL-A audio features stored in `.npy` files with shape `[time, channels]`.
The visual feature directory retains the experimental name
`internvideo_videomaev2_s_k710_dl`; the encoder is the Kinetics-710-distilled
VideoMAEv2-S model used through the InternVideo feature-extraction code.
Feature extraction code and encoder weights are not included here.

Place the prepared files under `data/` as described in
[the data format guide](docs/data_format.md), or edit `json_file`, `feat_folder`,
and `audio_feat_folder` in the YAML configurations. All temporal annotation
intervals are in seconds. The supplied configurations use fixed 25 FPS and
resize the feature sequences to 768 steps before localization.

## Training

Run commands from the repository root:

```bash
# LAV-DF: train split; evaluate the full test split only after epoch 20.
python train.py configs/BSMamba2/lavdf_internvideo_byola.yaml --eval

# AVDeepfake1M: full train split; evaluate the full val split only after epoch 10.
python train.py configs/BSMamba2/avdeepfake1m_internvideo_byola.yaml --eval
```

| Configuration | Batch size | Learning rate | Total epochs | Evaluation split |
| --- | --- | --- | --- | --- |
| LAV-DF | 32 | 0.001 | 20 | test |
| AVDeepfake1M | 32 | 0.001 | 10 | val |

The total epoch count is `opt.epochs + opt.warmup_epochs`: 15 + 5 for LAV-DF
and 5 + 5 for AVDeepfake1M. `train_cfg.val_start_epoch` is one-based.
Both configurations use the full AVRF/temporal-channel Mamba2/transition-gate
model, QFL, and DFL, with `num_bins=8` and `reg_max=8` (nine discrete offsets,
0 through 8). These commands reproduce the specified experiment protocols;
the LAV-DF test split is not a separate hyperparameter-tuning validation split.

Outputs are written under `outputs/`. A resumable `last.pth.tar` is saved after
every completed epoch. Resume a run or initialize a new fine-tuning run with:

```bash
python train.py configs/BSMamba2/lavdf_internvideo_byola.yaml --resume checkpoints/last.pth.tar --eval
python train.py configs/BSMamba2/avdeepfake1m_internvideo_byola.yaml --init-from checkpoints/model.pth.tar --eval
```

`--resume` restores weights, optimizer, scheduler, and the completed-epoch
counter. `--init-from` loads model weights only and starts a new optimizer and
schedule. Both commands create a new output directory. W&B logging is offline
by default and does not require an account; use `WANDB_MODE=disabled` to disable
it. Reduce `loader.num_workers` if CPU or memory resources are limited.

## Evaluation

```bash
python eval.py configs/BSMamba2/lavdf_internvideo_byola.yaml checkpoints/model.pth.tar --weights model --output-dir outputs/lavdf_eval
python eval.py configs/BSMamba2/avdeepfake1m_internvideo_byola.yaml checkpoints/model.pth.tar --weights model --output-dir outputs/avdeepfake1m_eval
```

The commands above use `state_dict`, matching in-training evaluation.
`--weights ema` selects `state_dict_ema`; this is the evaluator's default if
`--weights` is omitted. Checkpoints are not bundled with this repository.
Load only checkpoints from trusted sources.

The evaluator reports mAP over temporal IoU thresholds 0.50:0.05:0.95 and
AR@50, AR@20, AR@10, and AR@5. Results are saved to `test_results.json` and
`test_results.txt`. Set `EVAL_NUM_WORKERS=4`, for example, to reduce evaluation
parallelism. Full-split metrics require complete features and annotations;
missing features must not be silently treated as a smaller benchmark.

## Code Layout

- `libs/modeling/bsmamba2_meta_arch.py`: relation fusion, heads, and localization model.
- `libs/modeling/blocks.py`: embedding, temporal-channel Mamba2 stem, transition gate, and branch blocks.
- `libs/modeling/backbones.py`, `necks.py`: backbone assembly and feature pyramid.
- `libs/modeling/losses.py`: classification and boundary losses.
- `libs/datasets/`: LAV-DF and AVDeepfake1M feature readers.
- `libs/utils/`: training, NMS, and temporal localization metrics.

The public model registry name is `BSMamba2`. The historical registry name
`RDFAS6` remains an alias for existing configurations; state-dictionary parameter
names are unchanged.

## Acknowledgments and License

This implementation builds on [UMMAFormer](https://doi.org/10.1145/3581783.3613767)
and [ActionFormer](https://github.com/happyharrycn/actionformer_release).
It uses [Mamba2](https://github.com/state-spaces/mamba), with evaluation utilities
derived from [ActivityNet](https://github.com/activitynet/ActivityNet).
Source attribution comments are retained for borrowed utilities.

The upstream MIT license and copyright notice are preserved in [LICENSE](LICENSE).
External packages, encoders, and datasets retain their respective licenses.
