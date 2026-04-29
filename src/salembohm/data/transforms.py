from __future__ import annotations

import random

import torch
import torch.nn.functional as F


def resize_frames(frames: torch.Tensor, size: int) -> torch.Tensor:
    if frames.numel() == 0:
        return frames
    return F.interpolate(frames, size=(size, size), mode="bilinear", align_corners=False)


def random_spatial_jitter(frames: torch.Tensor, size: int, amount: float) -> torch.Tensor:
    if frames.numel() == 0 or amount <= 0.0:
        return resize_frames(frames, size)
    _, _, height, width = frames.shape
    scale = 1.0 + random.uniform(-amount, amount)
    crop_h = max(1, min(height, int(height / scale)))
    crop_w = max(1, min(width, int(width / scale)))
    top = 0 if crop_h >= height else random.randint(0, height - crop_h)
    left = 0 if crop_w >= width else random.randint(0, width - crop_w)
    cropped = frames[:, :, top : top + crop_h, left : left + crop_w]
    return resize_frames(cropped, size)


def mild_blur(frames: torch.Tensor, probability: float) -> torch.Tensor:
    if frames.numel() == 0 or random.random() > probability:
        return frames
    return F.avg_pool2d(frames, kernel_size=3, stride=1, padding=1)


def temporal_mask(frames: torch.Tensor, probability: float, span: int) -> torch.Tensor:
    if frames.numel() == 0 or random.random() > probability:
        return frames
    length = frames.shape[0]
    width = min(span, length)
    start = random.randint(0, max(0, length - width))
    masked = frames.clone()
    masked[start : start + width] = 0.0
    return masked


def landmark_dropout(features: torch.Tensor, probability: float) -> torch.Tensor:
    if features.numel() == 0 or probability <= 0.0:
        return features
    mask = torch.rand_like(features) > probability
    return features * mask
