"""Reset-and-fusion decision head (paper Sec. III-D).

Module names match the original training code so that its training
checkpoints load with ``strict=True``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from tether.evidence import EVIDENCE_CHANNELS


@dataclass(frozen=True)
class HeadOutput:
    reset_weight: torch.Tensor  # r_t
    fusion_weight: torch.Tensor  # f_t
    temporal_weight: torch.Tensor  # w_t = r_t * f_t
    fused_disparity: torch.Tensor  # (1 - w_t) raw + w_t memory, before the support mask


def _up(value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(value, size=size, mode="bilinear", align_corners=True)


class _Residual(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.GroupNorm(8, channels), nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.GroupNorm(8, channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.act(value + self.body(value))


class TetherHead(nn.Module):
    """Two-gate head: reset at cache resolution, fusion at quarter resolution.

    With the default 38 evidence channels and ``width=48`` it has 154,874
    trainable parameters.
    """

    def __init__(self, cue_channels: int = EVIDENCE_CHANNELS, width: int = 48) -> None:
        super().__init__()
        if width % 16:
            raise ValueError("width must be divisible by 16 (GroupNorm(8) on width // 2)")
        self.full = nn.Sequential(
            nn.Conv2d(cue_channels, width // 2, 3, padding=1, bias=False), nn.GroupNorm(8, width // 2), nn.SiLU(inplace=True),
            _Residual(width // 2),
        )
        self.coarse = nn.Sequential(
            nn.Conv2d(width // 2, width, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, width), nn.SiLU(inplace=True),
            _Residual(width), _Residual(width), _Residual(width),
        )
        self.reset = nn.Conv2d(width // 2 + width, 1, 3, padding=1)
        self.fusion = nn.Conv2d(width, 1, 1)
        # Initial effective fusion weight sigmoid(-2) * sigmoid(0) ~= 0.06.
        nn.init.zeros_(self.reset.weight); nn.init.constant_(self.reset.bias, -2.0)
        nn.init.zeros_(self.fusion.weight); nn.init.constant_(self.fusion.bias, 0.0)

    @property
    def cue_channels(self) -> int:
        return self.full[0].in_channels

    def forward(self, evidence: torch.Tensor, raw: torch.Tensor, aligned_memory: torch.Tensor) -> HeadOutput:
        fine = self.full(evidence)
        coarse = self.coarse(F.avg_pool2d(fine, 2, 2))
        reset = torch.sigmoid(self.reset(torch.cat((fine, _up(coarse, raw.shape[-2:])), dim=1)))
        fusion = _up(torch.sigmoid(self.fusion(coarse)), raw.shape[-2:])
        temporal = reset * fusion
        fused = (1.0 - temporal) * raw + temporal * aligned_memory
        return HeadOutput(reset, fusion, temporal, fused)


def load_head(path: str, *, map_location: str | torch.device = "cpu") -> tuple[TetherHead, dict]:
    """Load a TETHER checkpoint; returns the head (eval mode) and its metadata."""
    state = torch.load(path, map_location=map_location, weights_only=False)
    head = TetherHead(int(state.get("cue_channels", EVIDENCE_CHANNELS)))
    head.load_state_dict(state["model"], strict=True)
    head.eval().requires_grad_(False)
    return head, {key: value for key, value in state.items() if key not in ("model", "optimizer")}


__all__ = ["HeadOutput", "TetherHead", "load_head"]
