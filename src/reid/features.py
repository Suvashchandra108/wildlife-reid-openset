"""Frozen backbones used as re-identification feature extractors.

All images are squashed to 224x224 once (``scripts/prepare.py``) and stored in a
uint8 memmap, so every backbone sees exactly the same pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import timm
import torch

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


@dataclass(frozen=True)
class Backbone:
    name: str
    timm_id: str
    norm: tuple
    note: str


BACKBONES = {
    "dinov2_s": Backbone("dinov2_s", "hf-hub:timm/vit_small_patch14_dinov2.lvd142m", IMAGENET,
                         "self-supervised, generic images (LVD-142M)"),
    "dinov2_b": Backbone("dinov2_b", "hf-hub:timm/vit_base_patch14_dinov2.lvd142m", IMAGENET,
                         "self-supervised, generic images (LVD-142M)"),
    "megadesc_t": Backbone("megadesc_t", "hf-hub:BVRA/MegaDescriptor-T-224", HALF,
                           "supervised on many animal re-ID datasets (Swin-T)"),
    "megadesc_b": Backbone("megadesc_b", "hf-hub:BVRA/MegaDescriptor-B-224", HALF,
                           "supervised on many animal re-ID datasets (Swin-B)"),
}


def load_backbone(name: str) -> torch.nn.Module:
    spec = BACKBONES[name]
    kwargs = {"img_size": 224} if "dinov2" in name else {}
    model = timm.create_model(spec.timm_id, pretrained=True, num_classes=0, **kwargs)
    return model.eval()


def to_tensor(batch_uint8: np.ndarray, name: str) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> normalised (N, 3, H, W) float tensor."""
    mean, std = BACKBONES[name].norm
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(mean).view(1, 3, 1, 1)
    std = torch.tensor(std).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def embed(model: torch.nn.Module, batch_uint8: np.ndarray, name: str) -> np.ndarray:
    return model(to_tensor(batch_uint8, name)).float().numpy()
