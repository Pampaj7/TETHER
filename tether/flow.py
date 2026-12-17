"""Frozen SEA-RAFT optical flow (Wang et al., ECCV 2024).

TETHER was trained and evaluated with the SEA-RAFT ``Tartan-C-T-TSKH-spring540x960-S``
checkpoint and 4 refinement iterations, computed directly on the 144x180
cache-grid images. SEA-RAFT is not vendored: clone
https://github.com/princeton-vl/SEA-RAFT and pass its root directory.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

SEA_RAFT_HF_ID = "MemorySlices/Tartan-C-T-TSKH-spring540x960-S"

# config/eval/spring-S.json in the SEA-RAFT repository
SEA_RAFT_S_ARGS = dict(
    use_var=True, var_min=0, var_max=10, pretrain="resnet18", initial_dim=64,
    block_dims=[64, 128, 256], radius=4, dim=128, num_blocks=2, iters=4,
)


class SeaRaftFlow:
    """Callable ``flow(target_rgb, source_rgb) -> [B, 2, H, W]`` target-to-source flow.

    Images are ``[B, 3, H, W]`` with values in ``[0, 255]``.
    ``checkpoint`` is a local ``.pth`` file; if omitted, the weights are
    fetched from the Hugging Face hub (``huggingface_hub`` required).
    """

    def __init__(self, sea_raft_root: str | Path, checkpoint: str | Path | None = None, *,
                 device: str | torch.device = "cuda", iterations: int = 4) -> None:
        # SEA-RAFT's modules import each other as top-level names ("from update import ..."),
        # so its core/ directory has to be on the path, exactly as in its own demo.py.
        core = str(Path(sea_raft_root).expanduser().resolve() / "core")
        if not Path(core, "raft.py").is_file():
            raise FileNotFoundError(f"not a SEA-RAFT checkout: {sea_raft_root}")
        if core not in sys.path:
            sys.path.insert(0, core)
        raft = importlib.import_module("raft")
        self._padder_cls = importlib.import_module("utils.utils").InputPadder
        args = SimpleNamespace(**(SEA_RAFT_S_ARGS | {"iters": iterations}))
        if checkpoint is None:
            model = raft.RAFT.from_pretrained(SEA_RAFT_HF_ID, args=args)
        else:
            model = raft.RAFT(args)
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, strict=True)
        self.device = torch.device(device)
        self.iterations = iterations
        self.model = model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, target_rgb: torch.Tensor, source_rgb: torch.Tensor) -> torch.Tensor:
        if target_rgb.shape != source_rgb.shape or target_rgb.ndim != 4:
            raise ValueError("target_rgb and source_rgb must share [B,3,H,W]")
        target = target_rgb.to(self.device, dtype=torch.float32)
        source = source_rgb.to(self.device, dtype=torch.float32)
        padder = self._padder_cls(target.shape)
        target, source = padder.pad(target, source)
        output = self.model(target.contiguous(), source.contiguous(), iters=self.iterations, test_mode=True)
        return padder.unpad(output["flow"][-1])


__all__ = ["SEA_RAFT_HF_ID", "SEA_RAFT_S_ARGS", "SeaRaftFlow"]
