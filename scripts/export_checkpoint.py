#!/usr/bin/env python3
"""Strip a training checkpoint down to the released format and print its SHA-256.

    python scripts/export_checkpoint.py best_validation.pt tether.pt

The output keeps only the head weights and the metadata needed for inference
(``cue_channels``, ``horizon``) and refuses anything that is not the
38-channel, 154,874-parameter head. Seed, horizon and training estimators are
read from the source checkpoint (``scripts/train.py`` output or the original
research runner); pass them explicitly only if the source lacks them.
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
    parser.add_argument("--seed", type=int, help="override / fill in the training seed")
    parser.add_argument("--horizon", type=int, help="override / fill in H")
    parser.add_argument("--estimators", nargs="+", help="override / fill in the training estimators")
    args = parser.parse_args()

    state = torch.load(args.source, map_location="cpu", weights_only=False)
    head = TetherHead(int(state["cue_channels"]))
    head.load_state_dict(state["model"], strict=True)
    parameters = sum(p.numel() for p in head.parameters())
    if head.cue_channels != 38 or parameters != 154_874:
        raise SystemExit(f"not the released head: {head.cue_channels} channels, {parameters} parameters")
    config = state.get("config", {})  # original research checkpoints
    seed = args.seed if args.seed is not None else state.get("seed", config.get("seed"))
    horizon = args.horizon or state.get("horizon") or config.get("clip_length")
    estimators = args.estimators or state.get("estimators") or state.get("split", {}).get("backbones")
    missing = [name for name, value in (("seed", seed), ("horizon", horizon), ("estimators", estimators)) if value is None]
    if missing:
        raise SystemExit(f"source checkpoint lacks {missing}; pass them with --{' --'.join(missing)}")
    payload = {"model": head.state_dict(), "cue_channels": 38, "horizon": int(horizon), "seed": int(seed),
               "epoch": state.get("epoch"), "training_estimators": list(estimators),
               "flow": "SEA-RAFT Tartan-C-T-TSKH-spring540x960-S, 4 iterations", "grid": [144, 180]}
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.destination)
    print(f"{hashlib.sha256(args.destination.read_bytes()).hexdigest()}  {args.destination}")


if __name__ == "__main__":
    main()
