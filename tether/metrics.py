"""Evaluation metrics (paper Sec. IV-C).

All disparity metrics are in cache-grid pixels. Invalid predictions on the
evaluation support are charged a fixed penalty instead of being dropped.
"""
from __future__ import annotations

import torch

INVALID_PENALTY_PX = 1000.0


def _errors(prediction: torch.Tensor, valid: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    error = (prediction - gt).abs()
    return torch.where(valid.bool(), error, torch.full_like(error, INVALID_PENALTY_PX))


def epe(prediction, valid, gt, support) -> float:
    """Mean absolute disparity error over ``support``."""
    return float(_errors(prediction, valid, gt)[support.bool()].mean())


def bad(prediction, valid, gt, support, threshold: float) -> float:
    """Fraction of ``support`` that is invalid or has error above ``threshold``."""
    return float((_errors(prediction, valid, gt)[support.bool()] > threshold).float().mean())


def recovered_newbad(raw, raw_valid, refined, refined_valid, gt, support, threshold: float) -> tuple[float, float]:
    """Fractions of the full support that turn raw-bad -> refined-good and raw-good -> refined-bad.

    ``Bad_raw - Bad_refined == Recovered - NewBad``.
    """
    mask = support.bool()
    raw_good = _errors(raw, raw_valid, gt)[mask] <= threshold
    refined_good = _errors(refined, refined_valid, gt)[mask] <= threshold
    return float((~raw_good & refined_good).float().mean()), float((raw_good & ~refined_good).float().mean())


def dtce(predictions: list[torch.Tensor], gts: list[torch.Tensor], supports: list[torch.Tensor],
         k: int = 4) -> tuple[float | None, int]:
    """Grid-based temporal change error (Eq. 10) at separation ``k``.

    Compares ``z_{t+k} - z_t`` with the ground-truth change at the same grid
    locations, without motion alignment, over pixels valid in both frames.
    Frames must be consecutive (original frame identifiers ``t`` and ``t+k``).
    No invalid-prediction penalty is applied: ``supports`` should already
    exclude invalid predictions. Returns ``(value, pixel_count)``, with
    ``value=None`` when no pixel pair is available.
    """
    total, count = 0.0, 0
    for t in range(len(predictions) - k):
        mask = supports[t].bool() & supports[t + k].bool()
        change = (predictions[t + k] - predictions[t]) - (gts[t + k] - gts[t])
        total += float(change.abs()[mask].sum())
        count += int(mask.sum())
    return (total / count if count else None), count


__all__ = ["INVALID_PENALTY_PX", "bad", "dtce", "epe", "recovered_newbad"]
