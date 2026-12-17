"""Causal motion alignment (paper Sec. III-B).

Tensor conventions
------------------
* images, disparities and masks are ``[B, C, H, W]`` on the cache grid;
* optical flow is ``[B, 2, H, W]`` in pixels of the same grid;
* ``flow_target_to_source`` maps a target (current) pixel ``x`` to ``x + F(x)``
  in the source (previous) frame.

Sampling is bilinear ``grid_sample`` with zero padding and
``align_corners=True``, the convention of BiDAStabilizer
(https://github.com/TomTomTommi/bidavideo, MIT). Only the current and the
previous frame are ever used.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class WarpResult:
    warped: torch.Tensor
    support: torch.Tensor
    sampled_source_valid: torch.Tensor
    valid: torch.Tensor


@dataclass(frozen=True)
class AlignedMemory:
    """Motion-aligned memory and its evidence on the current grid."""

    disparity: torch.Tensor  # \tilde m_t
    warp_support: torch.Tensor  # S_t
    valid: torch.Tensor  # \tilde M_t (sampled history validity & current raw validity)
    fb_confidence: torch.Tensor  # C^FB_t
    flow_magnitude: torch.Tensor  # |F_{t->t-1}|


def _flow_bchw(flow: torch.Tensor) -> torch.Tensor:
    if flow.ndim != 4:
        raise ValueError(f"flow must be rank 4, got {tuple(flow.shape)}")
    if flow.shape[1] == 2:
        return flow
    if flow.shape[-1] == 2:
        return flow.permute(0, 3, 1, 2)
    raise ValueError(f"flow must be [B,2,H,W] or [B,H,W,2], got {tuple(flow.shape)}")


def resize_flow(flow: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize ``[B,2,Hs,Ws]`` flow to ``size`` and rescale its displacements."""
    flow = _flow_bchw(flow)
    source_h, source_w = flow.shape[-2:]
    target_h, target_w = size
    if (source_h, source_w) == (target_h, target_w):
        return flow
    resized = F.interpolate(flow, size=size, mode="bilinear", align_corners=True)
    scale = resized.new_tensor([target_w / source_w, target_h / source_h]).view(1, 2, 1, 1)
    return resized * scale


def causal_warp(
    source: torch.Tensor,
    flow_target_to_source: torch.Tensor,
    *,
    source_valid: torch.Tensor | None = None,
    valid_threshold: float = 0.999,
) -> WarpResult:
    """Pull a previous-frame tensor onto the current grid (Eq. 2).

    ``support`` marks sampling coordinates inside the source image. Source
    validity is sampled at the same coordinates and thresholded at
    ``valid_threshold``, so invalid neighbours never enter a valid comparison.
    """
    if source.ndim != 4:
        raise ValueError(f"source must be [B,C,H,W], got {tuple(source.shape)}")
    flow = _flow_bchw(flow_target_to_source).to(device=source.device, dtype=source.dtype)
    b, _c, h, w = source.shape
    if flow.shape != (b, 2, h, w):
        raise ValueError(f"flow {tuple(flow.shape)} incompatible with source {tuple(source.shape)}")

    ys, xs = torch.meshgrid(
        torch.arange(h, device=source.device, dtype=source.dtype),
        torch.arange(w, device=source.device, dtype=source.dtype),
        indexing="ij",
    )
    sample_x = xs[None] + flow[:, 0]
    sample_y = ys[None] + flow[:, 1]
    support = (
        (sample_x >= 0) & (sample_x <= max(w - 1, 0)) & (sample_y >= 0) & (sample_y <= max(h - 1, 0))
    )[:, None]
    grid = torch.stack((2.0 * sample_x / max(w - 1, 1) - 1.0, 2.0 * sample_y / max(h - 1, 1) - 1.0), dim=-1)
    warped = F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros", align_corners=True)

    if source_valid is None:
        sampled_valid = torch.ones((b, 1, h, w), dtype=torch.bool, device=source.device)
    else:
        if source_valid.ndim == 3:
            source_valid = source_valid[:, None]
        if source_valid.shape != (b, 1, h, w):
            raise ValueError(f"source_valid must be [B,1,H,W], got {tuple(source_valid.shape)}")
        valid_sample = F.grid_sample(
            source_valid.to(source.dtype), grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        sampled_valid = valid_sample >= valid_threshold
    return WarpResult(warped, support, sampled_valid, support & sampled_valid)


def forward_backward_confidence(
    flow_current_to_past: torch.Tensor,
    flow_past_to_current: torch.Tensor,
    *,
    absolute_threshold: float = 0.5,
    relative_threshold: float = 0.01,
) -> torch.Tensor:
    """Forward--backward reliability ``C^FB_t`` (Eq. 3), zero outside warp support."""
    forward = _flow_bchw(flow_current_to_past)
    backward = _flow_bchw(flow_past_to_current).to(forward)
    if forward.shape != backward.shape:
        raise ValueError(f"flow shapes differ: {tuple(forward.shape)} vs {tuple(backward.shape)}")
    aligned_backward = causal_warp(backward, forward)
    error = torch.linalg.vector_norm(forward + aligned_backward.warped, dim=1, keepdim=True)
    magnitude = torch.linalg.vector_norm(forward, dim=1, keepdim=True) + torch.linalg.vector_norm(
        aligned_backward.warped, dim=1, keepdim=True
    )
    threshold = absolute_threshold + relative_threshold * magnitude
    return torch.exp(-error / threshold.clamp_min(1e-6)) * aligned_backward.support.to(error.dtype)


def align_memory(
    memory: torch.Tensor,
    memory_valid: torch.Tensor,
    current_valid: torch.Tensor,
    flow_current_to_past: torch.Tensor,
    flow_past_to_current: torch.Tensor,
) -> AlignedMemory:
    """Warp the selected memory to the current view and collect motion evidence."""
    aligned = causal_warp(memory, flow_current_to_past, source_valid=memory_valid)
    current_valid = current_valid[:, None] if current_valid.ndim == 3 else current_valid
    return AlignedMemory(
        disparity=aligned.warped,
        warp_support=aligned.support,
        valid=aligned.valid & current_valid.bool(),
        fb_confidence=forward_backward_confidence(flow_current_to_past, flow_past_to_current),
        flow_magnitude=torch.linalg.vector_norm(_flow_bchw(flow_current_to_past), dim=1, keepdim=True),
    )


__all__ = ["AlignedMemory", "WarpResult", "align_memory", "causal_warp", "forward_backward_confidence", "resize_flow"]
