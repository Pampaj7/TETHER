#!/usr/bin/env python3
"""Frame-wise and temporal evaluation of TETHER on prepared sequences.

For every estimator and sequence the refiner runs causally from the first
frame with H=4. Metrics are computed on the GT support (coverage > 0.5);
invalid predictions are charged 1,000 cache-grid pixels. Reported: EPE, Bad1,
Bad3 and Recovered1/NewBad1 on the GT support, and DTCE (k = 1, 2, 4, 8) on
pixels where GT and the raw estimate are valid in both frames, raw and refined.

This is a simplified disparity protocol, not the paper's: SCARED-C there uses
estimator-specific paired supports, so results are not directly comparable to
Table I and may differ substantially.

    python scripts/evaluate.py --data /path/to/prepared --checkpoint tether.pt \
        --sea-raft-root third_party/SEA-RAFT --sequences dataset_7_keyframe_1 ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tether import TetherRefiner  # noqa: E402
from tether.data import load_frames, load_predictions  # noqa: E402
from tether.flow import SeaRaftFlow  # noqa: E402
from tether.metrics import bad, dtce, epe, recovered_newbad  # noqa: E402

SPLITS = json.loads((Path(__file__).resolve().parents[1] / "splits/scared_c.json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sea-raft-root", type=Path, required=True)
    parser.add_argument("--sea-raft-checkpoint", type=Path)
    parser.add_argument("--estimators", nargs="+", default=SPLITS["evaluation_estimators"])
    parser.add_argument("--sequences", nargs="+", default=SPLITS["held_out"])
    parser.add_argument("--coverage-threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, help="optional JSON file for the results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    refiner = TetherRefiner.from_checkpoint(str(args.checkpoint), SeaRaftFlow(args.sea_raft_root,
                                            args.sea_raft_checkpoint, device=device), device=device)
    results = []
    for estimator in args.estimators:
        for sequence in args.sequences:
            frames = load_frames(args.data, sequence)
            disparity, valid, ids = load_predictions(args.data, estimator, sequence)
            if ids != frames.frame_ids:
                raise RuntimeError(f"frame-id mismatch for {estimator}/{sequence}")
            refiner.reset()
            raws, raw_valids, refined, gts, supports = [], [], [], [], []
            for t in range(len(ids)):
                raw = torch.from_numpy(np.asarray(disparity[t], dtype=np.float32))[None, None]
                raw_valid = torch.from_numpy(np.asarray(valid[t]) > 0)[None, None]
                rgb = torch.from_numpy(frames.left[t]).float()[None]
                out = refiner.step(rgb.to(device), raw.to(device), raw_valid.to(device))
                raws.append(raw); raw_valids.append(raw_valid); refined.append(out.disparity.cpu())
                gts.append(torch.from_numpy(frames.gt[t])[None, None])
                supports.append(torch.from_numpy(frames.coverage[t] > args.coverage_threshold)[None, None])
            gt = torch.cat(gts); support = torch.cat(supports)
            raw_all, raw_valid_all, ref_all = torch.cat(raws), torch.cat(raw_valids), torch.cat(refined)
            # outside V_t the refined output is the raw estimate, so it inherits raw validity
            ref_valid_all = raw_valid_all & (ref_all > 0)
            recovered, newbad = recovered_newbad(raw_all, raw_valid_all, ref_all, ref_valid_all, gt, support, 1.0)
            row = {"estimator": estimator, "sequence": sequence, "frames": len(ids),
                   "raw_epe": epe(raw_all, raw_valid_all, gt, support),
                   "refined_epe": epe(ref_all, ref_valid_all, gt, support),
                   "raw_bad1": bad(raw_all, raw_valid_all, gt, support, 1.0),
                   "refined_bad1": bad(ref_all, ref_valid_all, gt, support, 1.0),
                   "raw_bad3": bad(raw_all, raw_valid_all, gt, support, 3.0),
                   "refined_bad3": bad(ref_all, ref_valid_all, gt, support, 3.0),
                   "recovered1": recovered, "newbad1": newbad}
            dtce_support = [s & v for s, v in zip(supports, raw_valids)]
            for k in (1, 2, 4, 8):
                row[f"raw_dtce_k{k}"], row[f"dtce_pixels_k{k}"] = dtce(raws, gts, dtce_support, k)
                row[f"refined_dtce_k{k}"], _ = dtce(refined, gts, dtce_support, k)
            results.append(row)
            print(json.dumps(row), flush=True)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
