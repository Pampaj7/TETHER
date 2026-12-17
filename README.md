<div align="center">

# TETHER

### Causal Plug-and-Play Refinement for Frozen Surgical Stereo Estimators

**Leonardo Pampaloni · Andreas Møgelmose**
Visual Analysis and Perception Lab, Aalborg University

[![Paper](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b.svg)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C.svg)

<img src="assets/tether_preview.gif" width="820" alt="TETHER on a DRENDS recording: input, frozen estimator, refined output and the change TETHER makes">

*One frozen stereo network, before and after TETHER, on an out-of-domain DRENDS recording.*

</div>

---

Stereo networks used in robot-assisted endoscopy predict every frame on its own,
so their depth flickers under specularities, weak texture, deforming tissue,
tool occlusion and camera motion. Video-stereo methods fix this by building
temporal reasoning *into* one specific network.

**TETHER does the opposite.** It is a 154,874-parameter refiner that is trained
once and attached, unchanged, to *any* frozen stereo estimator. It sees only
the estimator's disparity and validity, never its features, and never a future
frame, so it runs online, one frame at a time.

<p align="center">
  <img src="assets/interface.png" width="760" alt="TETHER attaches to a frozen stereo estimator and uses only causal motion-aligned history">
</p>

## Highlights

- **One checkpoint, any estimator.** Trained on S²M²-S, RAFT-Stereo and Stereo
  Anywhere, it improves mean EPE for **all 5** evaluated estimators, including
  CREStereo and Fast-FoundationStereo, which it never saw during training or
  model selection: **15 / 15** estimator × evaluation-regime combinations.
- **Out of domain without adaptation.** On DRENDS, used only for evaluation,
  disparity EPE, Bad3, depth MAE and depth RMSE improve in **all 25**
  recording × estimator combinations.
- **More than smoothing.** With alignment, recurrence and support held fixed,
  TETHER cuts EPE by **3.69%**; the best constant-weight blend reaches 0.59% and
  turns **3.4×** more correct pixels into errors.
- **Bounded by construction.** The output always lies between the current estimate
  and motion-aligned memory, equals the raw estimate wherever memory is not
  valid, and memory is re-anchored to the raw estimate every four frames.

## How it works

![TETHER architecture](assets/architecture.png)

1. **Causal motion alignment.** Frozen SEA-RAFT flow between the previous and
   current left image warps the recurrent disparity memory into the current
   view, with forward–backward consistency and warp support.
2. **Shared external evidence.** The same deterministic 38-channel tensor for
   every estimator: 25 local disparity correlations plus the raw estimate,
   aligned memory, their residuals, motion, validity and RGB.
3. **Reset-and-fusion head.** Two gates, `r` (full resolution) and `f`
   (quarter resolution), give a per-pixel weight `w = r · f ∈ [0, 1]`.
4. **Convex fusion.** `d = (1 − w) · d_raw + w · memory` on valid support,
   `d = d_raw` elsewhere. The result becomes next frame's memory, and every
   fourth step the memory is re-anchored to the previous raw disparity.

## Results

Mean disparity EPE (cache-grid pixels) for the frozen seed-0 checkpoint, raw → **TETHER**.
`*` marks estimators never used for training or model selection.

| Estimator | SCARED-C D2 | SCARED-C D7 (held out) | DRENDS (out of domain) | DRENDS depth MAE [mm] |
| --- | --- | --- | --- | --- |
| S²M²-S | 0.270 → **0.266** | 0.518 → **0.499** | 1.348 → **1.281** | 14.8 → **14.3** |
| RAFT-Stereo | 0.269 → **0.262** | 0.467 → **0.430** | 1.312 → **1.237** | 14.8 → **14.1** |
| Stereo Anywhere | 0.302 → **0.278** | 0.477 → **0.441** | 1.369 → **1.283** | 15.2 → **14.5** |
| CREStereo* | 0.267 → **0.258** | 0.516 → **0.491** | 1.303 → **1.230** | 14.5 → **13.9** |
| Fast-FoundationStereo* | 0.272 → **0.266** | 0.482 → **0.464** | 1.284 → **1.223** | 14.3 → **13.8** |

Every cell improves at all three training seeds, for both EPE and Bad1.

<p align="center">
  <img src="assets/drends_qualitative.png" width="900" alt="Depth error of five stereo estimators before and after TETHER on a DRENDS frame">
  <br><em>Depth error against the ToF reference on an out-of-domain DRENDS frame, before and after TETHER, for all five estimators.</em>
</p>

<p align="center">
  <img src="assets/intervention.png" width="520" alt="TETHER fusion weight and error change on median, upper-quartile and worst frames">
  <br><em>Where TETHER leans on memory (<code>w</code>) and what it changes (blue = better) on median, upper-quartile and worst development frames. <code>w</code> measures reliance on memory, not confidence.</em>
</p>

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
`.pth`; building SEA-RAFT also fetches the torchvision ImageNet ResNet-18
weights once. Run the CPU tests with `pytest`.

## Trained weights

The original pretrained TETHER checkpoints are unavailable, so no weights are
included. This repository provides a reimplementation of the method and its
training recipe. Train a model with [`scripts/train.py`](#training) and export
it with `scripts/export_checkpoint.py`; the examples below call the result
`tether.pt`. The exported head has 38 evidence channels, 154,874 parameters
and uses H = 4.

## Usage

TETHER works on a 144 × 180 (H × W) *cache grid*. Disparity is expressed in
cache-grid pixels: native disparity is area-resized after zeroing invalid
values and multiplied by `180 / native_width`. RGB is 8-bit, in `[0, 255]`.

```python
from tether import TetherRefiner, disparity_to_cache, image_to_cache
from tether.flow import SeaRaftFlow

flow = SeaRaftFlow("third_party/SEA-RAFT", device="cuda")
refiner = TetherRefiner.from_checkpoint("tether.pt", flow, device="cuda")

refiner.reset()                                   # at the start of every video
for left, disparity in stream:                    # left: [3,H,W] in [0,255]; disparity: [H,W] native px
    rgb = image_to_cache(left).cuda()             # [1,3,144,180]
    raw, valid = disparity_to_cache(disparity)    # [1,1,144,180] cache px, validity
    out = refiner.step(rgb, raw.cuda(), valid.cuda())
    out.disparity                                 # refined disparity, cache px
    out.temporal_weight                           # w_t (reliance on memory, not a confidence)
```

The first frame of a sequence is returned unchanged. Any callable
`flow(target_rgb, source_rgb) -> [B, 2, H, W]` returning target-to-source flow
can replace SEA-RAFT, but the head evaluated in the paper was trained with
SEA-RAFT flow.

### Command line

```bash
python scripts/refine_sequence.py \
    --left video/left --disparity video/disparity \
    --checkpoint tether.pt --sea-raft-root third_party/SEA-RAFT \
    --output video/refined --native
```

`video/disparity` holds one `.npy` per frame, with the same file names as the
left images, containing the estimator's positive left-view disparity in
native pixels; non-positive or NaN values are invalid.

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
as the held-out split.

### Training

```bash
python scripts/train.py --data /path/to/prepared --output runs/seed_0 --seed 0 \
    --sea-raft-root third_party/SEA-RAFT
python scripts/export_checkpoint.py runs/seed_0/best_validation.pt tether.pt
```

The defaults are the paper recipe: non-overlapping clips of four consecutive
causal pairs (one H = 4 cycle), batch size 4, AdamW with learning rate 2e-4 and
weight decay 1e-4, 12 epochs, gradient clipping at 1.0, CUDA mixed precision,
and selection by fused EPE on D2. The loss is a Huber disparity term plus
decision losses on the reset and fusion gates, with thresholds of 5 and 1
native pixels.

### Evaluation

```bash
python scripts/evaluate.py --data /path/to/prepared --checkpoint tether.pt \
    --sea-raft-root third_party/SEA-RAFT --sequences dataset_7_keyframe_1 dataset_7_keyframe_2 \
    dataset_7_keyframe_3 dataset_7_keyframe_4
```

It reports EPE, Bad1, Bad3 and Recovered1/NewBad1 on the ground-truth support
(coverage > 0.5), charging invalid predictions 1,000 cache-grid pixels, and
DTCE at k = 1, 2, 4, 8 on pixels where the ground truth and the raw estimate
are valid in both frames (no penalty; `null` when no pair is available).

This is a simplified disparity protocol. Its results are not directly
comparable to Table I of the paper and may differ substantially depending on
prediction validity and evaluation support: the paper uses estimator-specific
paired supports on SCARED-C, and its depth MAE/RMSE, DRENDS temporal protocol
and world-frame accumulation are not part of this script.

## Faithfulness to the original experiments

This repository is a cleaned-up release of the research code. On random
float32 inputs, its evidence tensor, head, loss and H = 4 recurrence match the
original implementation exactly (the loss differs only in the float16 case
described below). Three behaviours of the original training are worth
knowing:

- **Training recurrence.** As in the original experiments, the recurrent state
  during training is the convex blend *before* the output support mask; the
  mask is applied at inference (`tether/refiner.py`).
- **Aligned validity.** The aligned-validity evidence channel is the sampled
  history validity intersected with warp support and current raw validity.
- **Mixed-precision loss.** The original code averaged the gate losses in the
  gates' dtype; under CUDA AMP a loss region larger than 65,504 pixels could
  overflow the float16 denominator and zero that term. This release reduces in
  float32, so retrained models optimise the objective exactly as written.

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

The preview animation and the DRENDS qualitative figure are adapted from
[DRENDS](https://zenodo.org/records/17598453) (Loza *et al.*), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); disparity
predictions, refinement and visualisations were added by the authors. The
intervention figure uses SCARED frames.

## License

MIT, see [LICENSE](LICENSE). SEA-RAFT and the datasets keep their own licenses.
