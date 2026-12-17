"""Prepared cache-grid data and causal four-frame training clips.

Layout of a prepared root (all arrays on the 144x180 cache grid)::

    <root>/frames/<sequence>/left.npy          [T, 3, 144, 180] uint8   left RGB
    <root>/frames/<sequence>/gt.npy            [T, 144, 180]    float32 GT disparity (cache px)
    <root>/frames/<sequence>/gt_coverage.npy   [T, 144, 180]    float32 native GT coverage
    <root>/frames/<sequence>/frame_ids.npy     [T]              str
    <root>/predictions/<estimator>/<sequence>/disparity.npy   [T, 144, 180] float16/32
    <root>/predictions/<estimator>/<sequence>/valid_mask.npy  [T, 144, 180] uint8
    <root>/predictions/<estimator>/<sequence>/frame_ids.npy   [T]           str

Frames must be consecutive. ``write_frames`` and ``write_predictions`` build
this layout from native-resolution arrays.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from tether.grid import CACHE_HEIGHT, CACHE_WIDTH, disparity_to_cache, image_to_cache


def gt_to_cache(disparity: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validity-weighted area resize of native GT; returns cache disparity and coverage."""
    d = torch.from_numpy(disparity.astype(np.float32))[None, None]
    valid_b = torch.from_numpy(valid.astype(bool))[None, None] & torch.isfinite(d)
    d = torch.where(valid_b, d, torch.zeros_like(d))  # 0 * NaN would still be NaN
    v = valid_b.float()
    size = (CACHE_HEIGHT, CACHE_WIDTH)
    coverage = F.interpolate(v, size=size, mode="area")
    cache = F.interpolate(d * v, size=size, mode="area") / coverage.clamp_min(1e-6)
    cache = cache * (CACHE_WIDTH / disparity.shape[1])
    return cache[0, 0].numpy(), coverage[0, 0].numpy()


def write_frames(root: Path, sequence: str, frame_ids: Sequence[str], left_images: Sequence[np.ndarray],
                 gt_disparities: Sequence[np.ndarray], gt_valid: Sequence[np.ndarray]) -> None:
    """Write left images ``[H, W, 3]`` uint8 and native GT disparity/validity for one sequence."""
    out = Path(root) / "frames" / sequence
    out.mkdir(parents=True, exist_ok=True)
    left = [image_to_cache(torch.from_numpy(image).permute(2, 0, 1).float())[0].round().clamp(0, 255).byte().numpy()
            for image in left_images]
    gts = [gt_to_cache(d, v) for d, v in zip(gt_disparities, gt_valid)]
    np.save(out / "left.npy", np.stack(left))
    np.save(out / "gt.npy", np.stack([g for g, _ in gts]).astype(np.float32))
    np.save(out / "gt_coverage.npy", np.stack([c for _, c in gts]).astype(np.float32))
    np.save(out / "frame_ids.npy", np.array([str(i) for i in frame_ids]))


def write_predictions(root: Path, estimator: str, sequence: str, frame_ids: Sequence[str],
                      disparities: Sequence[np.ndarray]) -> None:
    """Write a frozen estimator's native positive left disparities for one sequence."""
    out = Path(root) / "predictions" / estimator / sequence
    out.mkdir(parents=True, exist_ok=True)
    converted = [disparity_to_cache(torch.from_numpy(d.astype(np.float32))) for d in disparities]
    np.save(out / "disparity.npy", np.stack([c[0, 0].numpy() for c, _ in converted]).astype(np.float16))
    np.save(out / "valid_mask.npy", np.stack([v[0, 0].numpy() for _, v in converted]).astype(np.uint8))
    np.save(out / "frame_ids.npy", np.array([str(i) for i in frame_ids]))


@dataclass(frozen=True)
class SequenceFrames:
    left: np.ndarray
    gt: np.ndarray
    coverage: np.ndarray
    frame_ids: list[str]


def load_frames(root: Path, sequence: str) -> SequenceFrames:
    d = Path(root) / "frames" / sequence
    return SequenceFrames(np.load(d / "left.npy"), np.load(d / "gt.npy"), np.load(d / "gt_coverage.npy"),
                     [str(i) for i in np.load(d / "frame_ids.npy")])


def load_predictions(root: Path, estimator: str, sequence: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    d = Path(root) / "predictions" / estimator / sequence
    return (np.load(d / "disparity.npy", mmap_mode="r"), np.load(d / "valid_mask.npy", mmap_mode="r"),
            [str(i) for i in np.load(d / "frame_ids.npy")])


class ClipDataset(Dataset):
    """Non-overlapping causal clips of ``clip_length`` consecutive ``t-1 -> t`` pairs.

    Clips never cross an estimator or sequence boundary. Each item has tensors
    with a leading time dimension: ``raw``, ``raw_valid``, ``past``,
    ``past_valid``, ``current_rgb``, ``past_rgb``, ``gt``, ``gt_coverage``.
    """

    def __init__(self, root: Path, estimators: Sequence[str], sequences: Sequence[str], *, clip_length: int = 4) -> None:
        self.root = Path(root)
        self.clip_length = clip_length
        self.frames = {s: load_frames(self.root, s) for s in sequences}
        self.records: list[tuple[str, str, int]] = []  # (estimator, sequence, first current index)
        for sequence in sequences:
            ids = self.frames[sequence].frame_ids
            for estimator in estimators:
                if load_predictions(self.root, estimator, sequence)[2] != ids:
                    raise RuntimeError(f"frame-id mismatch for {estimator}/{sequence}")
                pairs = list(range(1, len(ids)))
                for offset in range(0, len(pairs) - clip_length + 1, clip_length):
                    self.records.append((estimator, sequence, pairs[offset]))
        self._predictions: dict[tuple[str, str], tuple] = {}

    def __len__(self) -> int:
        return len(self.records)

    def _pred(self, estimator: str, sequence: str):
        key = (estimator, sequence)
        if key not in self._predictions:
            self._predictions[key] = load_predictions(self.root, estimator, sequence)
        return self._predictions[key]

    def __getitem__(self, index: int) -> dict:
        estimator, sequence, start = self.records[index]
        disparity, valid, _ = self._pred(estimator, sequence)
        frames = self.frames[sequence]
        steps = range(start, start + self.clip_length)

        def maps(array, indices, dtype=torch.float32):
            return torch.stack([torch.from_numpy(np.asarray(array[i], dtype=np.float32)).to(dtype)[None] for i in indices])

        past = [t - 1 for t in steps]
        return {
            "raw": maps(disparity, steps), "raw_valid": maps(valid, steps, torch.bool),
            "past": maps(disparity, past), "past_valid": maps(valid, past, torch.bool),
            "current_rgb": torch.stack([torch.from_numpy(frames.left[t]).float() for t in steps]),
            "past_rgb": torch.stack([torch.from_numpy(frames.left[t]).float() for t in past]),
            "gt": maps(frames.gt, steps), "gt_coverage": maps(frames.coverage, steps),
            "estimator": estimator, "sequence": sequence,
        }


__all__ = ["ClipDataset", "gt_to_cache", "load_frames", "load_predictions", "write_frames", "write_predictions"]
