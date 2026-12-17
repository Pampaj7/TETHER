# TETHER: Causal Plug-and-Play Refinement for Frozen Surgical Stereo Estimators

**Leonardo Pampaloni, Andreas Møgelmose**
Visual Analysis and Perception Lab, Aalborg University

[Paper (arXiv, coming soon)](#citation) · [Checkpoint](#checkpoint)

![TETHER overview](assets/architecture.png)

TETHER is a 154,874-parameter causal refiner that is trained once and attached,
unchanged, to any frozen stereo estimator. It reads only the estimator's
disparity and validity, together with frozen SEA-RAFT optical flow between the
current and the previous left image, and predicts a per-pixel weight that
mixes the current estimate with motion-aligned memory. The refined disparity
always lies between the two, and equals the raw estimate wherever the memory
is not valid. It uses no estimator internals and no future frames, so it runs
online, one frame at a time.

The released model was trained on predictions from S²M²-S, RAFT-Stereo and
Stereo Anywhere. It improves mean EPE for all five evaluated estimators,
including CREStereo and Fast-FoundationStereo, which were never used for
training or model selection, on SCARED-C development (D2), held-out (D7) and
out-of-domain DRENDS data.

## Installation

```bash
git clone https://github.com/Pampaj7/TETHER.git
cd TETHER
pip install -e ".[flow,test]"

# frozen optical flow (not vendored)
git clone https://github.com/princeton-vl/SEA-RAFT.git third_party/SEA-RAFT
```

TETHER uses the SEA-RAFT `Tartan-C-T-TSKH-spring540x960-S` weights with 4
iterations. `SeaRaftFlow` downloads them from the Hugging Face hub
(`MemorySlices/Tartan-C-T-TSKH-spring540x960-S`) unless you pass a local
`.pth`. Building SEA-RAFT also fetches the torchvision ImageNet ResNet-18
weights once.

Run the CPU tests with `pytest`.

## Checkpoint

| File | Seed | Evidence | Parameters | Horizon |
| --- | --- | --- | --- | --- |
| `tether_seed0.pt` | 0 | 38 channels | 154,874 | H = 4 |

The checkpoint will be attached to the
[v1.0 release](https://github.com/Pampaj7/TETHER/releases). It is the
prespecified seed-0 model reported in Table I of the paper (not the best seed).

## Usage

TETHER works on a 144 × 180 (H × W) *cache grid*. Disparity is expressed in
cache-grid pixels: native disparity is area-resized after zeroing invalid
values and multiplied by `180 / native_width`.

```python
import torch
from tether import TetherRefiner, disparity_to_cache, image_to_cache
from tether.flow import SeaRaftFlow

flow = SeaRaftFlow("third_party/SEA-RAFT", device="cuda")
refiner = TetherRefiner.from_checkpoint("tether_seed0.pt", flow, device="cuda")

refiner.reset()                                   # at the start of every video
for left, disparity in stream:                    # left: [3,H,W] in [0,255]; disparity: [H,W] native px
    rgb = image_to_cache(left).cuda()             # [1,3,144,180]
    raw, valid = disparity_to_cache(disparity)    # [1,1,144,180] cache px, validity
    out = refiner.step(rgb, raw.cuda(), valid.cuda())
    out.disparity                                 # refined disparity, cache px
    out.temporal_weight                           # w_t (reliance on memory, not a confidence)
```

The first frame of a sequence is returned unchanged. Every fourth step the
memory is re-anchored to the previous raw disparity (`H = 4`), which stops
refinement errors from propagating.

Any callable `flow(target_rgb, source_rgb) -> [B, 2, H, W]` that returns
target-to-source flow can replace SEA-RAFT, but the released head was trained
with SEA-RAFT flow.

### Command line

```bash
python scripts/refine_sequence.py \
    --left video/left --disparity video/disparity \
    --checkpoint tether_seed0.pt --sea-raft-root third_party/SEA-RAFT \
    --output video/refined --native
```

`video/disparity` holds one `.npy` per frame with the estimator's positive
left-view disparity in native pixels; non-positive or NaN values are invalid.

## Training and evaluation

### Data

SCARED, SCARED-C and DRENDS are not redistributed. Request SCARED from the
[EndoVis 2019 challenge](https://endovissub2019-scared.grand-challenge.org/),
obtain SCARED-C from Han *et al.*, and run each frozen stereo estimator on the
rectified frames yourself. `tether/data.py` documents the prepared layout and
provides `write_frames` (left RGB and ground truth) and `write_predictions`
(one estimator's disparities), which take native-resolution arrays and write
the cache-grid files.

`splits/scared_c.json` lists the sequences used in the paper: D1, D3 and D6
for training (8,616 frames), D2 for checkpoint selection (4,249 frames) and D7
as the held-out split. Two sequences that failed an estimator-independent
photometric gate are excluded.

### Training

```bash
python scripts/train.py --data /path/to/prepared --output runs/seed_0 --seed 0 \
    --sea-raft-root third_party/SEA-RAFT
python scripts/export_checkpoint.py runs/seed_0/best_validation.pt tether_seed0.pt --seed 0
```

The defaults are the paper recipe: non-overlapping four-frame recurrent clips,
batch size 4, AdamW with learning rate 2e-4 and weight decay 1e-4, 12 epochs,
gradient clipping at 1.0, CUDA mixed precision, and selection by fused EPE on
D2. The loss is a Huber disparity term plus decision losses on the reset and
fusion gates, with thresholds of 5 and 1 native pixels.

### Evaluation

```bash
python scripts/evaluate.py --data /path/to/prepared --checkpoint tether_seed0.pt \
    --sea-raft-root third_party/SEA-RAFT --sequences dataset_7_keyframe_1 dataset_7_keyframe_2 \
    dataset_7_keyframe_3 dataset_7_keyframe_4
```

It reports EPE, Bad1, Bad3, Recovered1/NewBad1 and DTCE at k = 1, 2, 4, 8, raw
and refined, on the ground-truth support (coverage > 0.5), charging invalid
predictions 1,000 cache-grid pixels. The paper additionally restricts SCARED-C
to estimator-specific paired temporal supports, so these numbers can differ
slightly from Table I.

## Code map

| File | Contents |
| --- | --- |
| `tether/alignment.py` | causal backward warp, warp support, forward–backward confidence |
| `tether/evidence.py` | the shared 38-channel evidence tensor |
| `tether/model.py` | reset-and-fusion head and checkpoint loading |
| `tether/refiner.py` | streaming refiner with bounded recurrence and the output support mask |
| `tether/flow.py` | frozen SEA-RAFT wrapper |
| `tether/losses.py` | training objective |
| `tether/metrics.py` | EPE, Bad*q*, Recovered/NewBad, DTCE |
| `tether/grid.py`, `tether/data.py` | cache-grid conversion, prepared data and training clips |

This repository is a cleaned-up release of the research code. The evidence,
head, loss and recurrence were checked against the original implementation on
random inputs and match it exactly.

## Citation

```bibtex
@article{pampaloni2026tether,
  title   = {{TETHER}: Causal Plug-and-Play Refinement for Frozen Surgical Stereo Estimators},
  author  = {Pampaloni, Leonardo and M{\o}gelmose, Andreas},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

TETHER builds on ideas from [CODD](https://github.com/facebookresearch/CODD)
(reset-and-fusion gating) and the alignment convention of
[BiDAStabilizer](https://github.com/TomTomTommi/bidavideo), and uses
[SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT) for optical flow.

## License

MIT, see [LICENSE](LICENSE). SEA-RAFT and the datasets keep their own licenses.
