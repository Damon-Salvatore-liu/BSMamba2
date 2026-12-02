# Data and Feature Format

The release consumes pre-extracted NumPy features, not raw video or audio.
Dataset annotations and features must be obtained and prepared separately.
Examples below illustrate the schema; they are not actual dataset records.

## Common Settings

- Visual features: float arrays of shape `[T_video, 384]`.
- BYOL-A audio features: float arrays of shape `[T_audio, 2048]`.
- Store each sample in an uncompressed `.npy` file, not an object array.
- Preserve temporal order. Do not reverse or concatenate unrelated videos.
- `fake_periods` and `fake_segments` contain `[start, end]` in seconds.
- Genuine samples have an empty interval list.
- Split names are lowercase and must match the YAML configuration.

Visual and audio features are independently interpolated to the model's time
grid. The provided runs use `max_seq_len=768`, `default_fps=25`,
`feat_stride=1`, `num_frames=1`, and `force_upsampling=true`. These YAML fields
define the localization time mapping; `num_frames` here should not be confused
with the encoder's extraction clip length. Changing that mapping requires
checking alignment against the extracted features and annotations.

## LAV-DF

```text
data/lavdf/
  annotations/metadata.json
  feats/internvideo_videomaev2_s_k710_dl/train/<video_id>.npy
  feats/internvideo_videomaev2_s_k710_dl/test/<video_id>.npy
  feats/byola/train/<video_id>.npy
  feats/byola/test/<video_id>.npy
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

The example maps to `feats/internvideo_videomaev2_s_k710_dl/train/example.npy`
and `feats/byola/train/example.npy`. Include all training and test records in
the annotation list. The historical adapter skips missing visual feature
files at dataset construction, so check the printed sample count and feature
completeness before reporting full-test results.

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
