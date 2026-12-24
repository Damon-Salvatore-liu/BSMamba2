# Data and Feature Format

The release consumes pre-extracted NumPy features, not raw video or audio.
Dataset annotations and features must be obtained and prepared separately.
Examples below illustrate the schema; they are not actual dataset records.

## Common Settings

- For VideoMAEv2-S, store one `[T_video, 384]` float32 array. The
  `internvideo_videomaev2_s_k710_dl` directory holds features from the
  [K710-distilled VideoMAEv2-S](https://github.com/OpenGVLab/VideoMAEv2/blob/master/docs/MODEL_ZOO.md#distillation)
  encoder extracted with [InternVideo](https://github.com/OpenGVLab/InternVideo) tooling.
- For two-stream TSN on LAV-DF, store separate RGB and optical-flow
  float32 arrays, each `[T_video, 2048]`. The loader joins them in that order.
- Store BYOL-A audio as a float32 array of shape `[T_audio, 2048]`.
- Store each sample in an uncompressed `.npy` file, not an object array.
- Preserve temporal order. Do not reverse or concatenate unrelated videos.
- `fake_periods` and `fake_segments` contain `[start, end]` in seconds.
- Genuine samples have an empty interval list.
- Split names are lowercase and must match the YAML configuration.

Visual and audio features are independently interpolated to the model's time
grid. Before any training crop, the reader stacks video above audio to
produce `[6144, 768]` for TSN or `[2432, 768]` for VideoMAEv2-S.
The provided runs use `max_seq_len=768`, `default_fps=25`,
`feat_stride=1`, `num_frames=1`, and `force_upsampling=true`. These YAML fields
define the localization time mapping; `num_frames` here should not be confused
with the encoder's extraction clip length. Changing that mapping requires
checking alignment against the extracted features and annotations.

## LAV-DF

Prepare the visual directories for the selected configuration and the
shared BYOL-A directory. Replace `<split>` with `train` and `test` for the
released settings. Include `dev` for development runs.

```text
data/lavdf/
  annotations/metadata.json
  feats/tsn/rgb/<split>/<video_id>.npy
  feats/tsn/flow/<split>/<video_id>.npy
  feats/internvideo_videomaev2_s_k710_dl/<split>/<video_id>.npy
  feats/byola/<split>/<video_id>.npy
```

`metadata.json` is a JSON list. Required fields for the supplied adapter are
`file`, `split`, `duration`, `modify_video`, and `modify_audio`.
The video ID is the filename stem; source directory components are ignored.

```json
[
  {
    "file": "train/example.mp4",
    "split": "train",
    "duration": 4.0,
    "video_frames": 100,
    "modify_video": true,
    "modify_audio": false,
    "fake_periods": [[1.0, 2.0]]
  }
]
```

The example uses `feats/byola/train/example.npy` with either
`feats/internvideo_videomaev2_s_k710_dl/train/example.npy` or both
`feats/tsn/rgb/train/example.npy` and `feats/tsn/flow/train/example.npy`.
The [TSN configuration](../configs/BSMamba2/lavdf_tsn_byola.yaml) uses
`file_prefix: ['rgb', 'flow']`. Supply aligned streams with equal row counts.
For unequal lengths the [loader](../libs/datasets/lavdfv2.py) uses
`np.resize` to match RGB length, which can repeat or truncate flow values.

Check feature completeness and compare the printed sample count against the
metadata for each split. Dataset construction skips records missing the
first visual file (RGB for TSN). Missing flow or audio files can fail when
the sample is read.

The [official LAV-DF loader](https://github.com/ControlNet/LAV-DF/blob/f385299f52c988d064f70ce6969adf755c7719f2/dataset/lavdf.py#L275-L316)
reads `metadata.min.json` and uses `dev` for validation. Point `json_file`
at your prepared list with the fields above and include all requested
splits. Keep the lowercase label `dev` in the records, feature paths and
`val_split` for that protocol. The loader has no automatic `val` to `dev`
mapping. Both shipped LAV-DF YAMLs use `test` for `val_split` and
`test_split`. See [split and checkpoint policy](../README.md#split-and-checkpoint-policy).

## AVDeepfake1M

```text
data/avdeepfake1m/
  annotations/train_metadata.json
  annotations/val_metadata.json
  feats/internvideo_videomaev2_s_k710_dl/train/<relative_video_path>.npy
  feats/internvideo_videomaev2_s_k710_dl/val/<relative_video_path>.npy
  feats/byola/train/<relative_video_path>.npy
  feats/byola/val/<relative_video_path>.npy
```

Each annotation file is a JSON list, not JSONL. `file` is relative to the split
directory and must not repeat the `train/` or `val/` prefix. Nested paths are
retained in feature filenames and prediction video IDs. Include `video_frames`
even if `duration` is provided, because the historical adapter uses it when
constructing the duration fallback.

```json
[
  {
    "file": "speaker/example.mp4",
    "split": "train",
    "duration": 4.0,
    "video_frames": 100,
    "modify_type": "both_modified",
    "fake_segments": [[1.0, 2.0]]
  }
]
```

This maps to `feats/internvideo_videomaev2_s_k710_dl/train/speaker/example.npy`
and `feats/byola/train/speaker/example.npy`. Supported `modify_type` values are
`real`, `visual_modified`, `audio_modified`, and `both_modified`.
The val annotation uses the same schema with `split` set to `val`.

For compatibility with existing converted metadata, an optional `wav2vec_file`
field overrides the audio path, even when the supplied feature root contains
BYOL-A arrays. Its value must be a relative path such as
`train/speaker/example.npy`; the field name does not select the audio encoder.
Without this field, the path is derived from `split` and `file` as shown above.

The provided AVDeepfake1M configuration sets `check_feature_exists=false`, so
missing or corrupt arrays raise a loading error rather than silently removing
samples. Do not include feature arrays, full annotations, or original media in
Git commits.
