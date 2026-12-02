import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .data_utils import truncate_feats
from .datasets import register_dataset


@register_dataset("avdeepfake1m")
class AVDeepfake1MDataset(Dataset):
    def __init__(
        self,
        is_training,
        split,
        feat_folder,
        audio_feat_folder,
        json_file,
        feat_stride,
        num_frames,
        default_fps,
        downsample_rate,
        max_seq_len,
        trunc_thresh,
        crop_ratio,
        input_dim,
        audio_input_dim,
        num_classes,
        file_prefix,
        file_ext,
        audio_file_ext,
        force_upsampling,
        check_feature_exists=True
    ):
        assert os.path.exists(feat_folder)
        assert audio_feat_folder is None or os.path.exists(audio_feat_folder)
        assert isinstance(split, (tuple, list))
        assert crop_ratio is None or len(crop_ratio) == 2

        self.feat_folder = feat_folder
        self.audio_feat_folder = audio_feat_folder
        self.split = [x.lower() for x in split]
        self.json_file = self._select_json_file(json_file, self.split)
        assert os.path.isfile(self.json_file), self.json_file
        self.is_training = is_training
        self.feat_stride = feat_stride
        self.num_frames = num_frames
        self.default_fps = default_fps
        self.downsample_rate = downsample_rate
        self.max_seq_len = max_seq_len
        self.trunc_thresh = trunc_thresh
        self.crop_ratio = crop_ratio
        self.input_dim = input_dim
        self.audio_input_dim = audio_input_dim
        self.num_classes = num_classes
        self.file_ext = file_ext
        self.audio_file_ext = audio_file_ext
        self.force_upsampling = force_upsampling
        self.check_feature_exists = check_feature_exists

        assert num_classes == 1
        self.data_list = self._load_json_db(self.json_file)
        # self.data_list = self.data_list[:640] # for debug
        
        self.db_attributes = {
            'dataset_name': 'AVDeepfake1M',
            'tiou_thresholds': np.linspace(0.5, 0.95, 10),
            'empty_label_ids': []
        }
        print("{} subset has {} videos".format(self.split, len(self.data_list)))

    def get_attributes(self):
        return self.db_attributes

    @staticmethod
    def _select_json_file(json_file, split):
        if isinstance(json_file, dict):
            if len(split) != 1:
                raise ValueError("A json_file mapping requires exactly one split.")
            if split[0] not in json_file:
                raise ValueError("No json_file configured for split '{}'".format(split[0]))
            return json_file[split[0]]
        if len(split) != 1:
            return json_file
        split_name = split[0]
        candidate = os.path.join(
            os.path.dirname(json_file),
            '{}_{}'.format(split_name, os.path.basename(json_file))
        )
        if os.path.exists(candidate):
            return candidate
        return json_file

    @staticmethod
    def _video_id(rel_file):
        return os.path.splitext(rel_file)[0]

    def _video_feat_path(self, rel_file, split):
        rel_feat = os.path.splitext(rel_file)[0] + self.file_ext
        return os.path.join(self.feat_folder, split, rel_feat)

    def _audio_feat_path(self, value):
        if self.audio_feat_folder is None:
            return None
        if 'wav2vec_file' in value:
            return os.path.join(self.audio_feat_folder, value['wav2vec_file'])
        rel_feat = os.path.splitext(value['file'])[0] + self.audio_file_ext
        return os.path.join(self.audio_feat_folder, value['split'].lower(), rel_feat)

    def _load_json_db(self, json_file):
        with open(json_file, 'r', encoding='utf-8') as fid:
            json_db = json.load(fid)

        dict_db = []
        for value in json_db:
            cur_split = value['split'].lower()
            if cur_split not in self.split:
                continue

            feature_split = value.get('feature_split', cur_split).lower()
            feat_file = self._video_feat_path(value['file'], feature_split)
            if self.check_feature_exists and not os.path.exists(feat_file):
                continue

            audio_file = self._audio_feat_path(value)
            if self.check_feature_exists and self.audio_feat_folder is not None and not os.path.exists(audio_file):
                continue

            fps = self.default_fps if self.default_fps is not None else value.get('fps', None)
            if fps is None:
                assert 'video_frames' in value, "Unknown video FPS."
                fps = value['video_frames'] / value['duration']
            duration = value.get('duration', value['video_frames'] / fps)

            valid_acts = value.get('fake_segments', [])
            if len(valid_acts) > 0:
                segments = np.zeros([len(valid_acts), 2], dtype=np.float32)
                labels = np.zeros([len(valid_acts), ], dtype=np.int64)
                for idx, act in enumerate(valid_acts):
                    segments[idx][0] = act[0]
                    segments[idx][1] = act[1]
            else:
                segments, labels = None, None

            modify_type = value.get('modify_type', 'real')
            av_labels = np.array([
                int(modify_type in ['visual_modified', 'both_modified']),
                int(modify_type in ['audio_modified', 'both_modified'])
            ])

            dict_db.append({
                'id': self._video_id(value['file']),
                'feat_file': feat_file,
                'audio_file': audio_file,
                'fps': fps,
                'duration': duration,
                'split': cur_split,
                'segments': segments,
                'labels': labels,
                'av_labels': av_labels,
            })

        return dict_db

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        video_item = self.data_list[idx]

        try:
            feats = np.load(video_item['feat_file']).astype(np.float32)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load video feature for {}: {}".format(
                    video_item['id'], video_item['feat_file']
                )
            ) from exc
        audio_feats = None
        if self.audio_feat_folder is not None:
            try:
                audio_feats = np.load(video_item['audio_file']).astype(np.float32)
            except Exception as exc:
                raise RuntimeError(
                    "Failed to load audio feature for {}: {}".format(
                        video_item['id'], video_item['audio_file']
                    )
                ) from exc

        if self.feat_stride > 0 and (not self.force_upsampling):
            feat_stride, num_frames = self.feat_stride, self.num_frames
            if self.downsample_rate > 1:
                feats = feats[::self.downsample_rate, :]
                feat_stride = self.feat_stride * self.downsample_rate
        elif self.feat_stride > 0 and self.force_upsampling:
            feat_stride = float(
                (feats.shape[0] - 1) * self.feat_stride + self.num_frames
            ) / self.max_seq_len
            num_frames = feat_stride
        else:
            seq_len = feats.shape[0]
            assert seq_len <= self.max_seq_len
            if self.force_upsampling:
                seq_len = self.max_seq_len
            feat_stride = video_item['duration'] * video_item['fps'] / seq_len
            num_frames = feat_stride
        feat_offset = 0.5 * num_frames / feat_stride

        feats = torch.from_numpy(np.ascontiguousarray(feats.transpose()))
        if (feats.shape[-1] != self.max_seq_len) and self.force_upsampling:
            feats = F.interpolate(
                feats.unsqueeze(0),
                size=self.max_seq_len,
                mode='linear',
                align_corners=False
            ).squeeze(0)

        if audio_feats is not None:
            audio_feats = torch.from_numpy(np.ascontiguousarray(audio_feats.transpose()))
            audio_feats = F.interpolate(
                audio_feats.unsqueeze(0),
                size=feats.shape[1],
                mode='linear',
                align_corners=False
            ).squeeze(0)
            feats = torch.cat([feats, audio_feats], dim=0)

        if video_item['segments'] is not None:
            segments = torch.from_numpy(
                video_item['segments'] * video_item['fps'] / feat_stride - feat_offset
            )
            labels = torch.from_numpy(video_item['labels'])
            if self.is_training:
                vid_len = feats.shape[1] + feat_offset
                valid_seg_list, valid_label_list = [], []
                for seg, label in zip(segments, labels):
                    if seg[0] >= vid_len:
                        continue
                    ratio = (
                        (min(seg[1].item(), vid_len) - seg[0].item())
                        / (seg[1].item() - seg[0].item())
                    )
                    if ratio >= self.trunc_thresh:
                        valid_seg_list.append(seg.clamp(max=vid_len))
                        valid_label_list.append(label.view(1))
                if len(valid_seg_list) > 0:
                    segments = torch.stack(valid_seg_list, dim=0)
                    labels = torch.cat(valid_label_list)
                else:
                    segments, labels = None, None
        else:
            segments, labels = None, None

        data_dict = {
            'video_id': video_item['id'],
            'feats': feats,
            'segments': segments,
            'labels': labels,
            'av_labels': torch.from_numpy(video_item['av_labels']),
            'fps': video_item['fps'],
            'duration': video_item['duration'],
            'feat_stride': feat_stride,
            'feat_num_frames': num_frames
        }

        if self.is_training and (segments is not None):
            data_dict = truncate_feats(
                data_dict, self.max_seq_len, self.trunc_thresh, feat_offset, self.crop_ratio
            )

        return data_dict
