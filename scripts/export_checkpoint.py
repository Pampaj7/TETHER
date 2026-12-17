#!/usr/bin/env python3
"""Strip a training checkpoint down to the released format and print its SHA-256.

    python scripts/export_checkpoint.py best_validation.pt tether_seed0.pt --seed 0

The output keeps only the head weights and the metadata needed for inference
(``cue_channels``, ``horizon``) and refuses anything that is not the
38-channel, 154,874-parameter head.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tether.model import TetherHead  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=4)
    args = parser.parse_args()

    state = torch.load(args.source, map_location="cpu", weights_only=False)
    head = TetherHead(int(state["cue_channels"]))
    head.load_state_dict(state["model"], strict=True)
    parameters = sum(p.numel() for p in head.parameters())
    if head.cue_channels != 38 or parameters != 154_874:
        raise SystemExit(f"not the released head: {head.cue_channels} channels, {parameters} parameters")
    payload = {"model": head.state_dict(), "cue_channels": 38, "horizon": args.horizon, "seed": args.seed,
               "epoch": state.get("epoch"), "training_estimators": ["S2M2-S", "RAFT-Stereo", "StereoAnywhere"],
               "flow": "SEA-RAFT Tartan-C-T-TSKH-spring540x960-S, 4 iterations", "grid": [144, 180]}
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.destination)
    print(f"{hashlib.sha256(args.destination.read_bytes()).hexdigest()}  {args.destination}")


if __name__ == "__main__":
    main()
