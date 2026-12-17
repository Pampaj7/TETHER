"""Cache-grid conversion (paper Sec. IV-B).

TETHER operates on a 144x180 (H x W) grid. Native disparity is area-resized
after zeroing invalid values and its horizontal displacement is scaled by
``180 / native_width``; validity is resized with nearest neighbour. At the
SCARED-C native width of 1280, one cache-grid pixel equals 7.11 native pixels.

The paper's caches were written with OpenCV ``INTER_AREA``; ``torch``'s
``mode="area"`` is identical for integer factors and differs only in boundary
weighting for non-integer ones.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

CACHE_HEIGHT, CACHE_WIDTH = 144, 180


def _image_bchw(rgb: torch.Tensor) -> torch.Tensor:
    return rgb[None] if rgb.ndim == 3 else rgb


def _map_bchw(value: torch.Tensor) -> torch.Tensor:
    """``[H, W]``, ``[B, H, W]`` or ``[B, 1, H, W]`` -> ``[B, 1, H, W]``."""
    if value.ndim == 2:
        return value[None, None]
    if value.ndim == 3:
        return value[:, None]
    return value


def image_to_cache(rgb: torch.Tensor, size: tuple[int, int] = (CACHE_HEIGHT, CACHE_WIDTH)) -> torch.Tensor:
    """Area-resize a ``[B, 3, H, W]`` (or ``[3, H, W]``) image, keeping its value range."""
    return F.interpolate(_image_bchw(rgb).float(), size=size, mode="area")


def disparity_to_cache(
    disparity: torch.Tensor, valid: torch.Tensor | None = None,
    size: tuple[int, int] = (CACHE_HEIGHT, CACHE_WIDTH),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert native positive left disparity to cache-grid disparity and validity."""
    disparity = _map_bchw(disparity).float()
    native_valid = torch.isfinite(disparity) & (disparity > 0)
    if valid is not None:
        native_valid &= _map_bchw(valid).bool()
    clean = torch.where(native_valid, disparity, torch.zeros_like(disparity))
    cache = F.interpolate(clean, size=size, mode="area") * (size[1] / disparity.shape[-1])
    cache_valid = F.interpolate(native_valid.float(), size=size, mode="nearest") > 0.5
    return cache, cache_valid


def disparity_to_native(disparity: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinearly upsample cache-grid disparity to ``size`` and rescale it (convenience only)."""
    disparity = _map_bchw(disparity).float()
    return F.interpolate(disparity, size=size, mode="bilinear", align_corners=False) * (size[1] / disparity.shape[-1])


__all__ = ["CACHE_HEIGHT", "CACHE_WIDTH", "disparity_to_cache", "disparity_to_native", "image_to_cache"]
