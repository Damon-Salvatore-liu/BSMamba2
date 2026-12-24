# Third-party notices

BSMamba2 as a combined work is distributed under the
[GNU General Public License, version 3](LICENSE), without warranty.
The notices and permissions below continue to apply to the respective
upstream material. Revision links identify the public sources compared
for this release. They do not establish the original checkout dates.

## RDFA-S6 modifications

The BSMamba2 source released on 2026-12-02 (commit `f28bef9`) includes
modified code from [RDFA-S6](https://github.com/lsy0882/RDFA-S6/tree/c5caaeabb8fb1ba67a394398691c245bb17bdfc8),
described by Sangyoun Lee, Juho Jung, Changdae Oh and Sunghee Yun in
[*Enhancing Temporal Action Localization: Advanced S6 Modeling with Recurrent Mechanism*](https://arxiv.org/abs/2407.13078).
This notice and the license files were updated on 2026-12-24.
The top-level [LICENSE](LICENSE) reproduces the
[upstream GPL v3 text](https://github.com/lsy0882/RDFA-S6/blob/c5caaeabb8fb1ba67a394398691c245bb17bdfc8/LICENSE).

- [backbones.py](libs/modeling/backbones.py) adapts the
  [embedding, stem and branch assembly](https://github.com/lsy0882/RDFA-S6/blob/c5caaeabb8fb1ba67a394398691c245bb17bdfc8/libs/modeling/backbones.py)
  for the local registry and returns intermediate recurrent outputs.
- [blocks.py](libs/modeling/blocks.py) adapts the
  [RDFA-S6 modules](https://github.com/lsy0882/RDFA-S6/blob/c5caaeabb8fb1ba67a394398691c245bb17bdfc8/libs/modeling/blocks.py).
  It retains the masked convolutional embedding, recurrent temporal and
  channel paths, pooling, sigmoid channel gate, residual connections and
  downsampled feature pyramid. Changes include unidirectional Mamba2,
  a 256-step channel pooling target, and a separate temporal transition gate.
- [bsmamba2_meta_arch.py](libs/modeling/bsmamba2_meta_arch.py) connects
  this backbone to audio-visual fusion and temporal forgery localization
  heads and losses. The upstream custom Bi-S6 kernel sources and build
  tree are not bundled.

## Other included code

| Upstream | Components in this release | Preserved terms |
| --- | --- | --- |
| [UMMAFormer](https://github.com/ymhzyj/UMMAFormer/tree/7882f840da3357099e612ed7fbf1d606c245ea9a) | Multimodal dataset handling, model utilities, training and evaluation framework | [MIT, Copyright (c) 2023 RuiZhang](LICENSES/UMMAFormer-MIT.txt), the original license file in this repository |
| [ActionFormer](https://github.com/happyharrycn/actionformer_release/tree/61ea7eb9308a568b0cf45e3804830836e30061de) | Temporal localization framework, point generation, FPN, heads, training and postprocessing utilities, including code inherited via UMMAFormer | [MIT, Copyright (c) 2021 University of Wisconsin-Madison](LICENSES/ActionFormer-MIT.txt) |
| [TriDet](https://github.com/dingfengshi/TriDet/blob/764b8165b0d7eb3dfce29f126493564e15003d6e/libs/modeling/meta_archs.py) | Head and offset decoding code in `bsmamba2_meta_arch.py`, including the optional Trident head (disabled in all three configurations) | [MIT, Copyright (c) 2023 Dingfeng Shi](LICENSES/TriDet-MIT.txt) |
| [ActivityNet](https://github.com/activitynet/ActivityNet/tree/master/Evaluation) | Detection and proposal metrics adapted for forgery annotations in `libs/utils/Evaluation/` and related metrics | [MIT, Copyright (c) 2015 ActivityNet](LICENSES/ActivityNet-MIT.txt) |
| [minGPT](https://github.com/karpathy/minGPT) | Attention blocks and optimizer grouping references in `blocks.py` and `train_utils.py` | [MIT, Copyright (c) 2020 Andrej Karpathy](LICENSES/minGPT-MIT.txt) |

[metrics.py](libs/utils/metrics.py) is carried over from
[UMMAFormer](https://github.com/ymhzyj/UMMAFormer/blob/7882f840da3357099e612ed7fbf1d606c245ea9a/libs/utils/metrics.py).
It retains the ActionFormer attribution to the
[EPIC-KITCHENS evaluation script](https://github.com/epic-kitchens/C2-Action-Detection/blob/master/EvaluationCode/evaluate_detection_json_ek100.py)
and ActivityNet. No separate license is asserted here for the EPIC-KITCHENS project.

### Apache-licensed source material

The following adaptations and references include those inherited through
the projects above. See the [Apache License, version 2.0](LICENSES/Apache-2.0.txt)
and the source comments.

- [MMCV](https://github.com/open-mmlab/mmcv) supplies the basis for
  one-dimensional NMS in `libs/utils/nms.py` and `libs/utils/csrc/nms_cpu.cpp`.
  Copyright (c) OpenMMLab. All rights reserved.
- [MMDetection](https://github.com/open-mmlab/mmdetection) provides
  [GFL losses](https://github.com/open-mmlab/mmdetection/blob/main/mmdet/models/losses/gfocal_loss.py),
  reduction utilities and [distribution projection](https://github.com/open-mmlab/mmdetection/blob/main/mmdet/models/dense_heads/gfl_head.py)
  adapted for temporal intervals in `libs/modeling/losses.py` and
  `libs/utils/tool.py`. Copyright 2018-2023 OpenMMLab. All rights reserved.
- [Detectron2](https://github.com/facebookresearch/detectron2),
  [fvcore](https://github.com/facebookresearch/fvcore) and
  [SlowFast](https://github.com/facebookresearch/SlowFast) are credited in
  point generation, NMS, focal/IoU losses and drop path.
  Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
  SlowFast and fvcore also state Copyright 2019, Facebook, Inc.
- [Transformers Longformer](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/longformer/modeling_longformer.py)
  is credited for sliding-window attention in `blocks.py`.
  Copyright 2020 The Allen Institute for AI team and The HuggingFace Inc. team.
  Copyright 2018- The Hugging Face team. All rights reserved.
- [PyTorch Image Models (timm)](https://github.com/huggingface/pytorch-image-models)
  is credited in `libs/modeling/weight_init.py`. Copyright 2019 Ross Wightman.

## Separately obtained software and data

[requirements.txt](requirements.txt) pins packages installed separately,
including [mamba-ssm 2.0.4 (Apache-2.0)](https://github.com/state-spaces/mamba/blob/v2.0.4/LICENSE)
for Mamba2 and [causal-conv1d 1.2.2.post1 (BSD-3-Clause)](https://github.com/Dao-AILab/causal-conv1d/blob/v1.2.2.post1/LICENSE).
These packages, PyTorch, CUDA and other external dependencies retain their
own terms. The same applies to separately obtained datasets, feature
extractors, weights and features. This repository grants no rights to those
external resources.
