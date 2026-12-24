import torch
from torch.nn import functional as F


def temporal_iou(pred_segments, target_segments):
    """
    计算时间片段的IoU (Intersection over Union)
    
    Args:
        pred_segments (torch.Tensor): 预测的时间片段,shape为[M, 2]
                                    每行包含[start_time, end_time]
        target_segments (torch.Tensor): 目标时间片段,shape为[N, 2]
                                      每行包含[start_time, end_time]
    Returns:
        torch.Tensor: 时间IoU值,shape为[M, N]
                     表示每个预测片段与每个目标片段的IoU
    """
    # 将维度扩展以便广播
    # [M, 2] -> [M, 1, 2]
    pred_segments = pred_segments.unsqueeze(1)
    # [N, 2] -> [1, N, 2]
    target_segments = target_segments.unsqueeze(0)
    
    # 计算交集 [M, N]
    intersect_left = torch.max(pred_segments[..., 0], target_segments[..., 0])
    intersect_right = torch.min(pred_segments[..., 1], target_segments[..., 1])
    intersect_width = (intersect_right - intersect_left).clamp(min=0)
    
    # 计算并集 [M, N]
    pred_width = pred_segments[..., 1] - pred_segments[..., 0]
    target_width = target_segments[..., 1] - target_segments[..., 0]
    union_width = pred_width + target_width - intersect_width
    
    # 计算IoU [M, N]
    iou = intersect_width / (union_width + 1e-7)
    return iou


# Distribution projection and distance decoding adapt MMDetection utilities
# (Apache-2.0) to two temporal boundaries in BSMamba2, released 2026-12-02.
# Copyright (c) OpenMMLab. All rights reserved. See THIRD_PARTY_NOTICES.md.
class Project(torch.nn.Module):
    """
    A fixed project layer for distribution
    """

    def __init__(self, reg_max=16, interval=1):
        super(Project, self).__init__()
        self.reg_max = reg_max
        # self.register_buffer('project', torch.linspace(0, self.reg_max, self.reg_max + 1))
        self.register_buffer('project', torch.linspace(0, self.reg_max * interval, self.reg_max + 1))
        self.interval = interval

    def forward(self, x):
        x = F.softmax(x.reshape(-1, self.reg_max + 1), dim=1)
        x = F.linear(x, self.project).reshape(-1, 2)
        return x

def iou_target(input_offsets, target_offsets, eps=1e-7):
    """ iou for 1d"""
    input_offsets = input_offsets.float()
    target_offsets = target_offsets.float()
    # check all 1D events are valid
    # assert (input_offsets >= 0.0).all(), "predicted offsets must be non-negative"
    # assert (target_offsets >= 0.0).all(), "GT offsets must be non-negative"

    lp, rp = input_offsets[:, 0], input_offsets[:, 1]
    lg, rg = target_offsets[:, 0], target_offsets[:, 1]

    # intersection key points
    lkis = torch.min(lp, lg)
    rkis = torch.min(rp, rg)

    # iou
    intsctk = rkis + lkis
    unionk = (lp + rp) + (lg + rg) - intsctk
    iouk = intsctk / unionk.clamp(min=eps)

    return iouk

def distance2bbox(points, distance, max_shape=False):
    """Decode distance prediction to bounding box for 1d.

    Args:
        points (Tensor): Shape (n, 2), [x, y].
        distance (Tensor): Distance from the given point to 4
            boundaries (left, top, right, bottom).
        max_shape (tuple): Shape of the image.

    Returns:
        Tensor: Decoded bboxes.
    """
    left = points[:, 0] - distance[:, 0]
    right = points[:, 0] + distance[:, 1]

    if max_shape:
        max_pts = points[:, -1] - 1
        min_pts = torch.zeros_like(max_pts, dtype=points.dtype)
        left = left.clamp(min=min_pts, max=max_pts)
        right = right.clamp(min=min_pts, max=max_pts)
    else:
        pass
    #
    # if max_shape is not None:
    #     left = left.clamp(min=0, max=max_shape - 1)
    #     right = right.clamp(min=0, max=max_shape - 1)

    return torch.stack([left, right], -1)
