#!/usr/bin/env python3
"""Refine one stereo video with TETHER.

Inputs are the left frames and a frozen estimator's disparity maps at native
resolution, matched by sorted file name:

    left/000000.png ...          left images
    disparity/000000.npy ...     positive left-view disparity in native pixels (<= 0 or NaN = invalid)

Writes refined cache-grid disparity (``[144, 180]`` float32, cache-grid pixels)
and, with ``--native``, a bilinear upsample in native pixels.

    python scripts/refine_sequence.py --left left/ --disparity disparity/ \
        --checkpoint tether.pt --sea-raft-root third_party/SEA-RAFT --output refined/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tether import TetherRefiner, disparity_to_cache, image_to_cache  # noqa: E402
from tether.flow import SeaRaftFlow  # noqa: E402
from tether.grid import disparity_to_native  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--disparity", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sea-raft-root", type=Path, required=True)
    parser.add_argument("--sea-raft-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", action="store_true", help="also write native-resolution disparity")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    lefts = sorted(p for p in args.left.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    disparities = sorted(args.disparity.glob("*.npy"))
    if not lefts or [p.stem for p in lefts] != [p.stem for p in disparities]:
        raise SystemExit(f"left images and disparity maps must match one-to-one by file name "
                         f"({len(lefts)} images, {len(disparities)} maps)")
    device = torch.device(args.device)
    flow = SeaRaftFlow(args.sea_raft_root, args.sea_raft_checkpoint, device=device)
    refiner = TetherRefiner.from_checkpoint(str(args.checkpoint), flow, device=device)
    args.output.mkdir(parents=True, exist_ok=True)

    for left_path, disparity_path in zip(lefts, disparities):
        image = torch.from_numpy(np.array(Image.open(left_path).convert("RGB"))).permute(2, 0, 1).float()
        native = torch.from_numpy(np.load(disparity_path).astype(np.float32))
        rgb = image_to_cache(image).to(device)
        raw, valid = disparity_to_cache(native)
        result = refiner.step(rgb, raw.to(device), valid.to(device))
        refined = result.disparity.cpu()
        np.save(args.output / f"{disparity_path.stem}.npy", refined[0, 0].numpy())
        if args.native:
            np.save(args.output / f"{disparity_path.stem}_native.npy",
                    disparity_to_native(refined, tuple(native.shape[-2:]))[0, 0].numpy())
    print(f"refined {len(lefts)} frames -> {args.output}")


if __name__ == "__main__":
    main()
