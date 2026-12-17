"""Streaming TETHER refiner with bounded corrected-state recurrence.

``TetherRefiner.step`` consumes one frame at a time: the current left image
and the frozen estimator's disparity and validity. It never sees estimator
internals or future frames. The cache holds the previous left image, raw
disparity and validity, the recurrent memory and its age (paper Eqs. 1-6).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from tether.alignment import align_memory
from tether.evidence import build_evidence
from tether.model import HeadOutput, TetherHead, load_head

# flow(target_rgb, source_rgb) -> target-to-source flow [B, 2, H, W]
FlowFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

DEFAULT_HORIZON = 4


@dataclass
class _Cache:
    left: torch.Tensor
    raw: torch.Tensor
    raw_valid: torch.Tensor
    memory: torch.Tensor
    age: int


@dataclass(frozen=True)
class StepOutput:
    disparity: torch.Tensor  # refined disparity d_t^fused
    support: torch.Tensor  # V_t, where fusion was allowed
    temporal_weight: torch.Tensor | None  # w_t (None on the first frame)
    reanchored: bool  # memory was re-anchored to raw t-1 for this step
    age: int  # state age a_t after this step


class TetherRefiner:
    """Causal plug-and-play refinement for any frozen stereo estimator.

    Parameters
    ----------
    head:
        A trained :class:`TetherHead`.
    flow:
        ``flow(target_rgb, source_rgb)`` returning target-to-source optical
        flow on the cache grid, e.g. :class:`tether.flow.SeaRaftFlow`.
    horizon:
        Re-anchoring horizon ``H``; the released model uses ``H = 4``.
    """

    def __init__(self, head: TetherHead, flow: FlowFn, *, horizon: int = DEFAULT_HORIZON) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.head = head.eval().requires_grad_(False)
        self.flow = flow
        self.horizon = horizon
        self._cache: _Cache | None = None

    @classmethod
    def from_checkpoint(cls, path: str, flow: FlowFn, *, device: str | torch.device = "cpu",
                        horizon: int | None = None) -> "TetherRefiner":
        head, meta = load_head(path)
        return cls(head.to(device), flow, horizon=horizon or int(meta.get("horizon", DEFAULT_HORIZON)))

    def reset(self) -> None:
        """Start a new sequence."""
        self._cache = None

    @torch.inference_mode()
    def step(self, left_rgb: torch.Tensor, raw: torch.Tensor, raw_valid: torch.Tensor | None = None) -> StepOutput:
        """Refine one frame.

        Parameters
        ----------
        left_rgb: ``[B, 3, H, W]`` left image on the cache grid, values in ``[0, 255]``.
        raw: ``[B, 1, H, W]`` positive left-view disparity in cache-grid pixels.
        raw_valid: ``[B, 1, H, W]`` estimator validity; defaults to ``raw > 0``.
        """
        if raw.ndim == 3:
            raw = raw[:, None]
        raw_valid = (raw > 0) if raw_valid is None else raw_valid
        raw_valid = (raw_valid[:, None] if raw_valid.ndim == 3 else raw_valid).bool()

        cache = self._cache
        if cache is None:  # first frame of a sequence: exact raw identity
            self._cache = _Cache(left_rgb, raw, raw_valid, raw, 0)
            return StepOutput(raw, raw_valid, None, True, 0)

        # At age 0 the memory is still the first raw estimate, i.e. a re-anchor.
        reanchor = cache.age == 0 or cache.age >= self.horizon
        memory = cache.raw if reanchor else cache.memory
        age = 1 if reanchor else cache.age + 1
        # Both propagated and re-anchored memory carry the previous raw validity.
        flow_ctp = self.flow(left_rgb, cache.left)
        flow_ptc = self.flow(cache.left, left_rgb)
        aligned = align_memory(memory, cache.raw_valid, raw_valid, flow_ctp, flow_ptc)
        output = self.fuse(raw, left_rgb, flow_ctp, aligned)
        support = raw_valid & aligned.valid & aligned.warp_support
        fused = torch.where(support, output.fused_disparity, raw)
        self._cache = _Cache(left_rgb, raw, raw_valid, fused, age)
        return StepOutput(fused, support, output.temporal_weight, reanchor, age)

    def fuse(self, raw, left_rgb, flow_ctp, aligned) -> HeadOutput:
        """Run evidence construction and the decision head without the support mask."""
        evidence = build_evidence(
            raw=raw, aligned_memory=aligned.disparity, current_rgb=left_rgb,
            flow_current_to_past=flow_ctp, flow_magnitude=aligned.flow_magnitude,
            fb_confidence=aligned.fb_confidence, warp_support=aligned.warp_support,
            aligned_valid=aligned.valid,
        )
        return self.head(evidence, raw, aligned.disparity)


__all__ = ["DEFAULT_HORIZON", "FlowFn", "StepOutput", "TetherRefiner"]
