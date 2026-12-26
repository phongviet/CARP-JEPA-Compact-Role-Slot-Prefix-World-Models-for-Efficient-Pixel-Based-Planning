"""CARP-JEPA: Control-Asymmetric Role-Slot Prefix JEPA for End-to-End World Modeling."""

import sys as _sys
import torch as _torch

try:
    import torchvision as _tv  # noqa: F401
except Exception:
    for _k in [k for k in _sys.modules if k == "torchvision" or k.startswith("torchvision.")]:
        _sys.modules.pop(_k, None)
try:
    _torch.ops.torchvision.nms
except AttributeError:
    _nms_lib = _torch.library.Library("torchvision", "DEF")
    _nms_lib.define("nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor")

from .memory_guard import MemoryGuard, drop_file_page_cache, get_memory_snapshot, trim_process_memory
from .bottleneck import RegisterViTEncoder, TypedSlotBottleneck, CLSProjectorHead
from .predictors import (
    ActionEmbedder,
    SequentialARPredictor,
    FastPrefixPredictor,
    DeltaPrefixPredictor,
    CARPPredictor,
)
from .losses import sigreg_loss, tc_sigreg_loss, compute_carp_losses
from .world_model import ModularJEPAWorldModel, build_world_model, load_world_model

__all__ = [
    "MemoryGuard",
    "drop_file_page_cache",
    "get_memory_snapshot",
    "trim_process_memory",
    "RegisterViTEncoder",
    "TypedSlotBottleneck",
    "CLSProjectorHead",
    "ActionEmbedder",
    "SequentialARPredictor",
    "FastPrefixPredictor",
    "DeltaPrefixPredictor",
    "CARPPredictor",
    "sigreg_loss",
    "tc_sigreg_loss",
    "compute_carp_losses",
    "ModularJEPAWorldModel",
    "build_world_model",
    "load_world_model",
]
