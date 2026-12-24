# BSMamba2

**BSMamba2: A Boundary-Sensitive Mamba2 Framework for Temporal Forgery Localization**

PyTorch implementation of BSMamba2 for localizing forged temporal segments in
audio-visual videos. The model operates on pre-extracted video and audio features.
It adapts the [RDFA-S6 backbone](https://github.com/lsy0882/RDFA-S6)
for temporal forgery localization with audio-visual relation fusion,
Mamba2, a temporal transition gate and quality-aware boundary regression.
See [model origins and citation](#model-origins-and-citation) and the
[third-party notices](THIRD_PARTY_NOTICES.md).

This release contains the full model, training and evaluation code, and three
configurations for two datasets. It does not contain datasets, extracted features,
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

Obtain LAV-DF or AVDeepfake1M and prepare annotations and features separately.
All configurations pair 2048-dimensional [BYOL-A](https://arxiv.org/abs/2103.06695)
audio with visual features stored in `.npy` files of shape `[time, channels]`.
Choose the visual representation to match the experiment and checkpoint.

- **LAV-DF two-stream setting** uses [TSN](https://arxiv.org/abs/1608.00859)
  RGB and optical flow, concatenated to 4096 channels. See the
  [UMMAFormer feature preparation instructions](https://github.com/ymhzyj/UMMAFormer#readme).
- **AVDeepfake1M, cross-dataset and efficiency settings** use 384-dimensional
  [VideoMAEv2-S](https://arxiv.org/abs/2303.16727) features. The
  [Kinetics-710 distilled ViT-S checkpoint](https://github.com/OpenGVLab/VideoMAEv2/blob/master/docs/MODEL_ZOO.md#distillation)
  is the visual encoder. [InternVideo](https://github.com/OpenGVLab/InternVideo)
  ([paper](https://arxiv.org/abs/2212.03191)) provides the extraction tooling,
  reflected in the directory name `internvideo_videomaev2_s_k710_dl`.
  Both datasets have a configuration with this input size. The commands
  below run individual datasets. They do not automate transfer or profiling.

Feature extraction code and encoder weights are not included here.

Place the prepared files under `data/` as described in
[the data format guide](docs/data_format.md), or edit `json_file`, `feat_folder`,
and `audio_feat_folder` in the YAML configurations. All temporal annotation
intervals are in seconds. The supplied configurations use fixed 25 FPS and
resize the feature sequences to 768 steps before localization.

## Training

Run from the repository root. Choose one configuration per run.

```bash
# LAV-DF with two-stream TSN
python train.py configs/BSMamba2/lavdf_tsn_byola.yaml --eval

# LAV-DF with VideoMAEv2-S
python train.py configs/BSMamba2/lavdf_internvideo_byola.yaml --eval

# AVDeepfake1M with VideoMAEv2-S
python train.py configs/BSMamba2/avdeepfake1m_internvideo_byola.yaml --eval
```

| Configuration | Video + audio channels | `num_bins` / `reg_max` | Total epochs | `val_split` / `test_split` | Output root |
| --- | --- | --- | --- | --- | --- |
| [LAV-DF TSN](configs/BSMamba2/lavdf_tsn_byola.yaml) | 4096 + 2048 | 20 / 20 | 15 + 5 = 20 | test / test | `paper_results/` |
| [LAV-DF VideoMAEv2-S](configs/BSMamba2/lavdf_internvideo_byola.yaml) | 384 + 2048 | 8 / 8 | 15 + 5 = 20 | test / test | `outputs/lavdf/` |
| [AVDeepfake1M VideoMAEv2-S](configs/BSMamba2/avdeepfake1m_internvideo_byola.yaml) | 384 + 2048 | 8 / 8 | 5 + 5 = 10 | val / val | `outputs/avdeepfake1m/` |

All runs use the `train` split, batch size 32 and AdamW with base learning
rate 0.001. [train.py](train.py) multiplies this rate by the number of
configured devices (one by default). Total epochs include five warmup
epochs. All three configurations enable AVRF, both Mamba2 paths, TTG,
QFL and DFL. The model sets `recurrent=4` in one shared-weight stem block.
Each boundary has `reg_max + 1` possible offsets, including zero.
The TSN configuration uses the `RDFAS6` alias for the same BSMamba2 class.

### Split and checkpoint policy

`train.py --eval` reads `val_split`. The one-based `train_cfg.val_start_epoch`
equals the final epoch in the two VideoMAEv2-S files and defaults to that
epoch for TSN. Thus both supplied LAV-DF commands evaluate **test only
at epoch 20**. A `model_best_*` filename from that run does not indicate
selection on held-out development data. AVDeepfake1M evaluates **val at
epoch 10**. Standalone `eval.py` reads `test_split` in every case.

For **new LAV-DF model selection**, follow the
[official validation loader](https://github.com/ControlNet/LAV-DF/blob/f385299f52c988d064f70ce6969adf755c7719f2/dataset/lavdf.py#L281-L316).
Prepare [dev features and metadata](docs/data_format.md#lav-df), copy the
chosen YAML, set `val_split: ['dev']` and keep `test_split: ['test']`.
To compare epochs, set `train_cfg.val_start_epoch` to 1 in that copy and
run `train.py` with the copy and `--eval`. Freeze choices on dev before a
final test with `eval.py`. This is an optional protocol for future runs.
The table documents the released settings and makes no claim of reproducing
published scores.

Each run saves a resumable `last.pth.tar` after every completed epoch.
Resume a run or initialize a new fine-tuning run with matching weights.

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

Use a checkpoint trained with the corresponding feature dimensions and
boundary bins. Replace the example paths with actual checkpoint files.

```bash
python eval.py configs/BSMamba2/lavdf_tsn_byola.yaml checkpoints/lavdf_tsn.pth.tar --weights model --output-dir outputs/lavdf_tsn_eval
python eval.py configs/BSMamba2/lavdf_internvideo_byola.yaml checkpoints/model.pth.tar --weights model --output-dir outputs/lavdf_eval
python eval.py configs/BSMamba2/avdeepfake1m_internvideo_byola.yaml checkpoints/model.pth.tar --weights model --output-dir outputs/avdeepfake1m_eval
```

The commands above use `state_dict`, matching in-training evaluation.
`--weights ema` selects `state_dict_ema`; this is the evaluator's default if
`--weights` is omitted. Checkpoints are not bundled with this repository.
Load only checkpoints from trusted sources.

The [configuration defaults](libs/core/config.py) and YAML overrides keep
scores above `pre_nms_thresh=0.001` and up to 2,000 candidates per level.
The separate grid-duration cutoff is `duration_thresh=0.001`.
[Class-agnostic Soft-NMS](libs/utils/nms.py) uses
[Gaussian decay](libs/utils/csrc/nms_cpu.cpp) with `nms_sigma=0.75` and
`min_score=0.001`. Segment voting refines boundaries using neighbors with
temporal IoU at least `voting_thresh=0.9`. At most 100 detections remain
per video.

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
