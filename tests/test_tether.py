"""CPU tests of the TETHER contracts stated in the paper."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from tether import TetherHead, TetherRefiner, align_memory, build_evidence, disparity_to_cache
from tether.data import ClipDataset, write_frames, write_predictions
from tether.losses import tether_loss
from tether.metrics import bad, dtce, epe, recovered_newbad

H, W = 144, 180


def constant_flow(dx: float = 1.5, dy: float = -0.5):
    def flow(target, source):
        value = torch.zeros(target.shape[0], 2, *target.shape[-2:])
        value[:, 0], value[:, 1] = dx, dy
        return value
    return flow


def random_head(seed: int = 0) -> TetherHead:
    torch.manual_seed(seed)
    head = TetherHead()
    for p in head.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return head.eval()


def frame(seed: int):
    g = torch.Generator().manual_seed(seed)
    raw = torch.rand(1, 1, H, W, generator=g) * 40 + 1
    valid = torch.rand(1, 1, H, W, generator=g) > 0.1
    rgb = torch.rand(1, 3, H, W, generator=g) * 255
    return rgb, raw, valid


def test_parameter_count_and_channels():
    head = TetherHead()
    assert head.cue_channels == 38
    assert sum(p.numel() for p in head.parameters()) == 154_874


def test_initial_fusion_weight():
    rgb, raw, valid = frame(0)
    aligned = align_memory(raw, valid, valid, constant_flow()(rgb, rgb), -constant_flow()(rgb, rgb))
    evidence = build_evidence(raw=raw, aligned_memory=aligned.disparity, current_rgb=rgb,
                              flow_current_to_past=constant_flow()(rgb, rgb), flow_magnitude=aligned.flow_magnitude,
                              fb_confidence=aligned.fb_confidence, warp_support=aligned.warp_support,
                              aligned_valid=aligned.valid)
    assert evidence.shape == (1, 38, H, W)
    w = TetherHead()(evidence, raw, aligned.disparity).temporal_weight
    assert torch.allclose(w, torch.full_like(w, torch.sigmoid(torch.tensor(-2.0)) * 0.5))


def test_raw_outside_support_and_first_frame_identity():
    refiner = TetherRefiner(random_head(), constant_flow(4.0, 3.0))
    for t in range(9):
        rgb, raw, valid = frame(t)
        out = refiner.step(rgb, raw, valid)
        if t == 0:
            assert torch.equal(out.disparity, raw)
        else:
            assert not bool(out.support[:, :, :, -4:].any())  # memory sampled out of frame
        assert torch.equal(out.disparity[~out.support], raw[~out.support])


def test_convex_between_raw_and_memory():
    rgb, raw, valid = frame(1)
    memory = raw.roll(3, dims=-1) * 0.8
    flow = constant_flow(0.0, 0.0)
    aligned = align_memory(memory, valid, valid, flow(rgb, rgb), flow(rgb, rgb))
    out = TetherRefiner(random_head(), flow).fuse(raw, rgb, flow(rgb, rgb), aligned)
    low, high = torch.minimum(raw, aligned.disparity), torch.maximum(raw, aligned.disparity)
    assert bool(((out.fused_disparity >= low - 1e-5) & (out.fused_disparity <= high + 1e-5)).all())


def test_recurrence_schedule_h4():
    refiner = TetherRefiner(random_head(), constant_flow())
    ages, anchors = [], []
    for t in range(11):
        out = refiner.step(*frame(t))
        ages.append(out.age); anchors.append(out.reanchored)
    assert ages == [0, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
    assert anchors == [True, True, False, False, False, True, False, False, False, True, False]


def test_causal_no_future_dependence():
    frames = [frame(t) for t in range(8)]
    a = TetherRefiner(random_head(), constant_flow())
    b = TetherRefiner(random_head(), constant_flow())
    out_a = [a.step(*f).disparity for f in frames]
    altered = frames[:5] + [frame(100 + t) for t in range(3)]
    out_b = [b.step(*f).disparity for f in altered]
    for t in range(5):
        assert torch.equal(out_a[t], out_b[t])


def test_reset_starts_a_new_sequence():
    refiner = TetherRefiner(random_head(), constant_flow())
    first = refiner.step(*frame(0)).disparity
    refiner.step(*frame(1))
    refiner.reset()
    assert torch.equal(refiner.step(*frame(0)).disparity, first)


def test_checkpoint_roundtrip(tmp_path):
    head = random_head(3)
    path = tmp_path / "tether.pt"
    torch.save({"model": head.state_dict(), "cue_channels": 38, "horizon": 4}, path)
    refiner = TetherRefiner.from_checkpoint(str(path), constant_flow())
    assert refiner.horizon == 4
    for p, q in zip(head.parameters(), refiner.head.parameters()):
        assert torch.equal(p, q)


def test_loss_decision_targets():
    rgb, raw, valid = frame(2)
    gt = raw.clone()
    memory = raw + 5.0  # memory is worse everywhere: both gates should be pushed to 0
    flow = constant_flow(0.0, 0.0)
    aligned = align_memory(memory, valid, valid, flow(rgb, rgb), flow(rgb, rgb))
    evidence = build_evidence(raw=raw, aligned_memory=aligned.disparity, current_rgb=rgb,
                              flow_current_to_past=flow(rgb, rgb), flow_magnitude=aligned.flow_magnitude,
                              fb_confidence=aligned.fb_confidence, warp_support=aligned.warp_support,
                              aligned_valid=aligned.valid)
    output = TetherHead()(evidence, raw, aligned.disparity)
    loss = tether_loss(output, raw=raw, memory=aligned.disparity, gt=gt, valid=valid & aligned.valid)
    assert torch.isclose(loss["reset"], output.reset_weight[valid & aligned.valid].mean())
    assert torch.isclose(loss["fusion"], output.fusion_weight[valid & aligned.valid].mean())


def test_metrics_identity():
    _, raw, valid = frame(4)
    gt = raw + 0.5
    support = torch.ones_like(valid)
    refined = raw.clone()
    assert epe(raw, valid, gt, support) == pytest.approx(epe(refined, valid, gt, support))
    recovered, newbad = recovered_newbad(raw, valid, refined, valid, gt, support, 1.0)
    assert recovered == newbad == 0.0
    assert bad(raw, valid, gt, support, 1.0) == pytest.approx(float((~valid).float().mean()))
    assert dtce([raw, raw, raw], [gt, gt, gt], [valid] * 3, k=1) == (0.0, 2 * int(valid.sum()))
    assert dtce([raw, raw], [gt, gt], [valid] * 2, k=8) == (None, 0)


def test_disparity_to_cache_scales_displacement():
    native = torch.full((1080, 1280), 64.0)
    cache, valid = disparity_to_cache(native)
    assert cache.shape == (1, 1, H, W) and bool(valid.all())
    assert torch.allclose(cache, torch.full_like(cache, 64.0 * 180 / 1280))


def test_clip_dataset(tmp_path):
    t = 9
    rng = np.random.default_rng(0)
    left = [rng.integers(0, 255, (288, 360, 3), dtype=np.uint8) for _ in range(t)]
    gt = [rng.random((288, 360)).astype(np.float32) * 100 for _ in range(t)]
    write_frames(tmp_path, "seq", [f"{i:04d}" for i in range(t)], left, gt, [g > 5 for g in gt])
    write_predictions(tmp_path, "est", "seq", [f"{i:04d}" for i in range(t)], gt)
    dataset = ClipDataset(tmp_path, ["est"], ["seq"], clip_length=4)
    assert len(dataset) == 2  # pairs 1..8 -> clips [1-4], [5-8]
    item = dataset[1]
    assert item["raw"].shape == (4, 1, H, W) and item["current_rgb"].shape == (4, 3, H, W)
    assert torch.equal(item["past"][1:], item["raw"][:-1])


def test_loss_reduction_survives_float16_gates():
    """Gate terms must not vanish when a loss region exceeds the float16 range."""
    from tether.model import HeadOutput
    shape = (4, 1, H, W)  # 103,680 pixels > 65,504
    half = torch.full(shape, 0.5, dtype=torch.float16)
    raw = torch.full(shape, 10.0)
    gt = raw.clone()
    memory = raw + 5.0
    output = HeadOutput(half, half, half * half, raw)
    loss = tether_loss(output, raw=raw, memory=memory, gt=gt, valid=torch.ones(shape, dtype=torch.bool))
    assert float(loss["reset"]) == pytest.approx(0.5) and float(loss["fusion"]) == pytest.approx(0.5)
