# BSMamba2

**BSMamba2: A Boundary-Sensitive Mamba2 Framework for Temporal Forgery Localization**

PyTorch implementation of BSMamba2 for localizing forged temporal segments in
audio-visual videos. The model operates on pre-extracted video and audio features.
It adapts the [RDFA-S6 backbone](https://github.com/lsy0882/RDFA-S6)
for temporal forgery localization with audio-visual relation fusion,
Mamba2, a temporal transition gate and quality-aware boundary regression.
See [model origins and citation](#model-origins-and-citation) and the
[third-party notices](THIRD_PARTY_NOTICES.md).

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

## Model origins and citation

We thank Sangyoun Lee, Juho Jung, Changdae Oh and Sunghee Yun for
[RDFA-S6](https://arxiv.org/abs/2407.13078) and its
[implementation](https://github.com/lsy0882/RDFA-S6). BSMamba2 inherits
the two-layer convolutional embedding and recurrent stem. Each iteration
reuses the same block weights. The temporal and channel branches have
separate parameters. The channel path pools the input, processes channels,
then applies average pooling and a sigmoid to gate the temporal features.
The residual branch blocks use stride-two max pooling to build the pyramid.

The [model](libs/modeling/bsmamba2_meta_arch.py) and
[blocks](libs/modeling/blocks.py) adapt this design as follows.

- **Audio-visual relation fusion (AVRF)** projects both modalities and fuses
  them with features derived from their absolute difference and product.
- **Mamba2** replaces the upstream bidirectional S6 blocks with
  [Dao and Gu's Mamba2](https://arxiv.org/abs/2405.21060). Each path runs
  in one direction along its own axis. The historical names
  `ResidualSharedBiMamba` and `FABS6` remain in the code.
- **Temporal transition gate (TTG)** computes a second gate from absolute
  differences between adjacent temporal outputs. A convolution, normalization
  and sigmoid produce a mask that scales the channel-gated features.
- **Quality focal loss (QFL) and distribution focal loss (DFL)** adapt
  [Li et al., Generalized Focal Loss](https://arxiv.org/abs/2006.04388)
  to quality-weighted classification and two temporal boundary distances.
  DFL supplements the 1D DIoU regression loss.

Please cite the original RDFA-S6 work when using this backbone.

```bibtex
@article{lee2024enhancing,
  title={Enhancing Temporal Action Localization: Advanced S6 Modeling with Recurrent Mechanism},
  author={Lee, Sangyoun and Jung, Juho and Oh, Changdae and Yun, Sunghee},
  journal={arXiv preprint arXiv:2407.13078},
  year={2024}
}
```

We also thank the authors of [UMMAFormer](https://doi.org/10.1145/3581783.3613767),
[ActionFormer](https://arxiv.org/abs/2202.07925), [TriDet](https://github.com/dingfengshi/TriDet)
and [ActivityNet](https://github.com/activitynet/ActivityNet) for the
multimodal localization framework, detection heads and evaluation utilities.

## License

BSMamba2 as a combined work is distributed under the
[GNU General Public License, version 3](LICENSE). See
[third-party notices](THIRD_PARTY_NOTICES.md) for the RDFA-S6 modifications,
the [original RuiZhang MIT license](LICENSES/UMMAFormer-MIT.txt) and other
upstream notices. External packages, encoders and datasets retain their
respective licenses.
