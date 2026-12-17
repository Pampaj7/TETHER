"""Shared external evidence (paper Sec. III-C).

The same deterministic 38-channel tensor is built for every stereo estimator:

* 25 quarter-resolution local disparity correlations
  ``c(a, b) = 1 - min(|a - b|, 4) / 4`` over a dilated 3x3 neighbourhood
  (8 self-correlations of the raw disparity, 8 of the aligned memory and 9
  cross-correlations), bilinearly upsampled to the cache grid;
* 13 cache-grid channels: raw disparity, aligned memory, signed and absolute
  residual, flow (x, y, magnitude), forward--backward confidence, warp
  support, aligned validity and the current left RGB.

It contains no learned features, ground truth, estimator identity or future
observations.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

EVIDENCE_CHANNELS = 38


def _up(value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(value, size=size, mode="bilinear", align_corners=True)


def _quarter_disparity(disparity: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize disparity to ``size`` and rescale its horizontal displacement."""
    return _up(disparity, size) * (size[1] / disparity.shape[-1])


def _patches(value: torch.Tensor, *, dilation: int = 2) -> torch.Tensor:
    batch, channels, height, width = value.shape
    return F.unfold(value, kernel_size=3, dilation=dilation, padding=dilation).view(batch, channels, 9, height, width)


def _self_correlation(disparity: torch.Tensor) -> torch.Tensor:
    patch = _patches(disparity)
    patch = torch.cat((patch[:, :, :4], patch[:, :, 5:]), dim=2)  # drop the centre
    return (1.0 - (patch - disparity[:, :, None]).abs().clamp_max(4.0) / 4.0).squeeze(1)


def _cross_correlation(current: torch.Tensor, aligned_past: torch.Tensor) -> torch.Tensor:
    patch = _patches(aligned_past)
    return (1.0 - (patch - current[:, :, None]).abs().clamp_max(4.0) / 4.0).squeeze(1)


@torch.no_grad()
def build_evidence(
    *,
    raw: torch.Tensor,
    aligned_memory: torch.Tensor,
    current_rgb: torch.Tensor,
    flow_current_to_past: torch.Tensor,
    flow_magnitude: torch.Tensor,
    fb_confidence: torch.Tensor,
    warp_support: torch.Tensor,
    aligned_valid: torch.Tensor,
) -> torch.Tensor:
    """Return the ``[B, 38, H, W]`` evidence tensor.

    Disparities are in cache-grid pixels; RGB is 8-bit, in ``[0, 255]``.
    """
    height, width = raw.shape[-2:]
    quarter = (height // 4, width // 4)
    raw_q = _quarter_disparity(raw, quarter)
    memory_q = _quarter_disparity(aligned_memory, quarter)
    low = torch.cat((_self_correlation(raw_q), _self_correlation(memory_q), _cross_correlation(raw_q, memory_q)), dim=1)
    low = _up(low, (height, width))
    residual = (aligned_memory - raw).clamp(-16, 16) / 16
    motion = torch.cat((
        flow_current_to_past[:, 0:1].clamp(-32, 32) / 32,
        flow_current_to_past[:, 1:2].clamp(-32, 32) / 32,
        flow_magnitude.clamp(0, 32) / 32,
        fb_confidence.clamp(0, 1),
        warp_support.float(),
        aligned_valid.float(),
    ), dim=1)
    # The original code divided by 255 only if the batch maximum exceeded 1.5;
    # for 8-bit input that is identical except for an all-black batch.
    image = current_rgb.float() / 255.0
    values = torch.cat((
        low, raw.clamp(0, 64) / 64, aligned_memory.clamp(0, 64) / 64,
        residual, residual.abs(), motion, image * 2.0 - 1.0,
    ), dim=1)
    if not torch.isfinite(values).all():
        raise ValueError("non-finite evidence")
    return values


__all__ = ["EVIDENCE_CHANNELS", "build_evidence"]
