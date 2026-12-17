"""Training objective (paper Sec. III-F, Eqs. 8-9)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from tether.grid import CACHE_WIDTH
from tether.model import HeadOutput

SCARED_NATIVE_WIDTH = 1280


@dataclass(frozen=True)
class LossConfig:
    """Thresholds are in cache-grid pixels: 5 and 1 native pixels times 180/1280."""

    tau_reset_px: float = 5.0 * CACHE_WIDTH / SCARED_NATIVE_WIDTH
    tau_fusion_px: float = 1.0 * CACHE_WIDTH / SCARED_NATIVE_WIDTH
    alpha_reg: float = 0.2
    huber_delta_px: float = 1.0


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Reduce in float32: under AMP the gates are float16, and a pixel count above
    # 65,504 would overflow the denominator and silently zero the term. The
    # original research code reduced in the value dtype.
    value, mask = value.float(), mask.float()
    return (value * mask).sum() / mask.sum().clamp_min(1)


def tether_loss(
    output: HeadOutput, *, raw: torch.Tensor, memory: torch.Tensor, gt: torch.Tensor,
    valid: torch.Tensor, config: LossConfig = LossConfig(),
) -> dict[str, torch.Tensor]:
    """Huber disparity loss plus decision losses on the reset and fusion gates.

    ``valid`` is the training support: ground-truth coverage above 0.5 and
    ``V_t`` (raw validity, aligned validity and warp support).
    """
    mask = valid.bool().detach()
    # positive where aligned memory is more accurate than the raw estimate
    delta = ((raw - gt).abs() - (memory - gt).abs()).detach()
    reset = (_masked_mean(1.0 - output.reset_weight, mask & (delta > config.tau_reset_px))
             + _masked_mean(output.reset_weight, mask & (delta < -config.tau_reset_px)))
    fusion_memory = mask & (delta > config.tau_fusion_px)
    fusion_raw = mask & (delta < -config.tau_fusion_px)
    fusion_tie = mask & ~(fusion_memory | fusion_raw)
    fusion = (_masked_mean(1.0 - output.fusion_weight, fusion_memory)
              + _masked_mean(output.fusion_weight, fusion_raw)
              + config.alpha_reg * _masked_mean((output.fusion_weight - 0.5).abs(), fusion_tie))
    disparity = _masked_mean(
        F.huber_loss(output.fused_disparity, gt, delta=config.huber_delta_px, reduction="none"), mask)
    return {"total": disparity + reset + fusion, "disparity": disparity, "reset": reset, "fusion": fusion}


__all__ = ["LossConfig", "SCARED_NATIVE_WIDTH", "tether_loss"]
