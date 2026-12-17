"""TETHER: causal plug-and-play refinement for frozen surgical stereo estimators."""
from tether.alignment import align_memory, causal_warp, forward_backward_confidence
from tether.evidence import EVIDENCE_CHANNELS, build_evidence
from tether.grid import CACHE_HEIGHT, CACHE_WIDTH, disparity_to_cache, image_to_cache
from tether.model import HeadOutput, TetherHead, load_head
from tether.refiner import StepOutput, TetherRefiner

__version__ = "1.0.0"

__all__ = [
    "CACHE_HEIGHT", "CACHE_WIDTH", "EVIDENCE_CHANNELS", "HeadOutput", "StepOutput", "TetherHead",
    "TetherRefiner", "align_memory", "build_evidence", "causal_warp", "disparity_to_cache",
    "forward_backward_confidence", "image_to_cache", "load_head",
]
