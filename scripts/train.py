#!/usr/bin/env python3
"""Train TETHER on prepared cache-grid clips (paper Sec. IV-A).

Defaults reproduce the released recipe: estimators S2M2-S, RAFT-Stereo and
Stereo Anywhere; SCARED-C D1/D3/D6 for training and D2 for checkpoint
selection; non-overlapping four-frame recurrent clips; batch 4; AdamW
(lr 2e-4, weight decay 1e-4); 12 epochs; gradient clipping 1.0; CUDA AMP.
The first pair of every clip uses raw t-1 as memory, later pairs consume the
preceding fused output, so each clip is one H=4 cycle. As in the original
experiments, the recurrent state during training is the unmasked convex blend;
the hard output support of Eq. 6 is applied at inference (tether/refiner.py).

    python scripts/train.py --data /path/to/prepared --output runs/seed_0 --seed 0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tether.alignment import align_memory  # noqa: E402
from tether.data import ClipDataset  # noqa: E402
from tether.evidence import EVIDENCE_CHANNELS, build_evidence  # noqa: E402
from tether.losses import LossConfig, tether_loss  # noqa: E402
from tether.model import TetherHead  # noqa: E402

SPLITS = json.loads((Path(__file__).resolve().parents[1] / "splits/scared_c.json").read_text())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="prepared root (see tether/data.py)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sea-raft-root", type=Path, required=True)
    parser.add_argument("--sea-raft-checkpoint", type=Path)
    parser.add_argument("--estimators", nargs="+", default=SPLITS["training_estimators"])
    parser.add_argument("--train-sequences", nargs="+", default=SPLITS["train"])
    parser.add_argument("--val-sequences", nargs="+", default=SPLITS["development"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--clip-length", type=int, default=4)
    parser.add_argument("--coverage-threshold", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def run_clip(head, flow, clip: dict, args, loss_config: LossConfig):
    """Unroll one causal clip; returns the mean loss and per-step (fused, raw, gt, eval mask).

    The evaluation mask is the support of the raw t-1 candidate, as in the
    original runner, so validation is paired across methods.
    """
    steps = clip["raw"].shape[1]
    state = state_valid = None
    losses, outputs = [], []
    for t in range(steps):
        item = {key: value[:, t] if torch.is_tensor(value) else value for key, value in clip.items()}
        if state is None:
            state, state_valid = item["past"], item["past_valid"]
        flow_ctp = flow(item["current_rgb"], item["past_rgb"])
        flow_ptc = flow(item["past_rgb"], item["current_rgb"])
        aligned = align_memory(state, state_valid, item["raw_valid"], flow_ctp, flow_ptc)
        evidence = build_evidence(
            raw=item["raw"], aligned_memory=aligned.disparity, current_rgb=item["current_rgb"],
            flow_current_to_past=flow_ctp, flow_magnitude=aligned.flow_magnitude,
            fb_confidence=aligned.fb_confidence, warp_support=aligned.warp_support, aligned_valid=aligned.valid)
        output = head(evidence, item["raw"], aligned.disparity)
        mask = (item["gt_coverage"] > args.coverage_threshold) & item["raw_valid"] & aligned.valid & aligned.warp_support
        losses.append(tether_loss(output, raw=item["raw"], memory=aligned.disparity, gt=item["gt"], valid=mask,
                                  config=loss_config))
        if not head.training:
            raw_previous = align_memory(item["past"], item["past_valid"], item["raw_valid"], flow_ctp, flow_ptc)
            mask = ((item["gt_coverage"] > args.coverage_threshold) & item["raw_valid"]
                    & raw_previous.valid & raw_previous.warp_support)
        outputs.append((output.fused_disparity, item["raw"], item["gt"], mask))
        # As in the original training runner, the unmasked fused output becomes the next state.
        state, state_valid = output.fused_disparity, item["raw_valid"]
    return sum(loss["total"] for loss in losses) / len(losses), losses, outputs


@torch.no_grad()
def validate(head, flow, loader, args, loss_config, device) -> dict:
    """Pixel-weighted raw and fused EPE over the training support of every pair."""
    head.eval()
    raw_sum = fused_sum = count = 0.0
    for cpu in loader:
        clip = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in cpu.items()}
        _, _, outputs = run_clip(head, flow, clip, args, loss_config)
        for fused, raw, gt, mask in outputs:
            if not bool(mask.any()):
                continue
            raw_sum += float((raw - gt).abs()[mask].sum()); fused_sum += float((fused - gt).abs()[mask].sum())
            count += float(mask.sum())
    head.train()
    return {"raw_epe": raw_sum / max(count, 1), "fused_epe": fused_sum / max(count, 1)}


def main() -> None:
    args = parse_args()
    from tether.flow import SeaRaftFlow

    seed_all(args.seed)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "configuration.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    train_set = ClipDataset(args.data, args.estimators, args.train_sequences, clip_length=args.clip_length)
    val_set = ClipDataset(args.data, args.estimators, args.val_sequences, clip_length=args.clip_length)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=True)
    flow = SeaRaftFlow(args.sea_raft_root, args.sea_raft_checkpoint, device=device)
    head = TetherHead(EVIDENCE_CHANNELS).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_config = LossConfig()
    history, best = [], math.inf
    for epoch in range(1, args.epochs + 1):
        head.train()
        totals, batches = {"total": 0.0, "disparity": 0.0, "reset": 0.0, "fusion": 0.0}, 0
        for cpu in loader:
            clip = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in cpu.items()}
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss, losses, _ = run_clip(head, flow, clip, args, loss_config)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            totals["total"] += float(loss.detach())
            for name in ("disparity", "reset", "fusion"):
                totals[name] += float(sum(step[name] for step in losses).detach()) / len(losses)
            batches += 1
        val = validate(head, flow, val_loader, args, loss_config, device)
        row = {"epoch": epoch, **{f"train_{k}": v / max(batches, 1) for k, v in totals.items()},
               "val_raw_epe": val["raw_epe"], "val_fused_epe": val["fused_epe"]}
        history.append(row)
        with (args.output / "training_history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row)); writer.writeheader(); writer.writerows(history)
        payload = {"model": head.state_dict(), "cue_channels": head.cue_channels, "horizon": args.clip_length,
                   "epoch": epoch, "val_fused_epe": val["fused_epe"], "seed": args.seed,
                   "estimators": list(args.estimators)}
        torch.save(payload, args.output / "last.pt")
        if val["fused_epe"] < best:
            best = val["fused_epe"]
            torch.save(payload, args.output / "best_validation.pt")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
