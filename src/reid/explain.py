"""Occlusion maps: which parts of a query photo drive a match?

We slide a grey square over the query image and record how much the cosine
similarity to the matched gallery photo drops. Regions where the drop is
large are the ones the model relies on (coat spots, shell scales, skin
patterns... or, if something is wrong, the background).
"""

from __future__ import annotations

import numpy as np
import torch

from .features import embed


def occlusion_map(model: torch.nn.Module, backbone: str, query: np.ndarray, match: np.ndarray,
                  patch: int = 32, stride: int = 16, batch: int = 32) -> np.ndarray:
    """Return an (H, W) map of similarity drop for ``query`` vs ``match``.

    ``query`` and ``match`` are (H, W, 3) uint8 images.
    """
    h, w, _ = query.shape
    ref = embed(model, match[None], backbone)[0]
    ref /= np.linalg.norm(ref)
    q = embed(model, query[None], backbone)[0]
    base = float(q @ ref / np.linalg.norm(q))
    grey = np.full((patch, patch, 3), 127, np.uint8)
    coords = [(y, x) for y in range(0, h - patch + 1, stride) for x in range(0, w - patch + 1, stride)]
    drops = np.zeros((h, w))
    counts = np.zeros((h, w))
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        imgs = np.repeat(query[None], len(chunk), axis=0)
        for k, (y, x) in enumerate(chunk):
            imgs[k, y:y + patch, x:x + patch] = grey
        e = embed(model, imgs, backbone)
        sims = (e / np.linalg.norm(e, axis=1, keepdims=True)) @ ref
        for (y, x), s in zip(chunk, sims):
            drops[y:y + patch, x:x + patch] += base - s
            counts[y:y + patch, x:x + patch] += 1
    return drops / np.maximum(counts, 1)
