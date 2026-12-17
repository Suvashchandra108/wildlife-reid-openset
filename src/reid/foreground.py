"""Label-free foreground/background separation from DINOv2 patch tokens.

The first principal component of DINOv2 patch features separates the main
object from the background (an observation from the DINOv2 paper). We use it
without any masks or boxes:

1. fit PCA on patch tokens from a sample of images of one species,
2. orient the component so that border patches (usually background) score low,
3. call a patch "foreground" when its score is above zero.

From the mask we build three image descriptors:

* ``all_mean`` – mean of every patch token,
* ``fg_mean``  – mean of foreground patches only (the animal),
* ``bg_mean``  – mean of background patches only (a *shortcut probe*: if this
                 re-identifies animals well, a model can cheat by recognising
                 the place or the camera, not the animal).
"""

from __future__ import annotations

import numpy as np

GRID = 16


def border_mask(grid: int = GRID) -> np.ndarray:
    m = np.zeros((grid, grid), bool)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = True
    return m.ravel()


def fit_fg_direction(tokens: np.ndarray, n_sample: int = 300, seed: int = 0):
    """Return (mean, unit direction) of the first PCA component, oriented so
    border patches score lower than the centre."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tokens), size=min(n_sample, len(tokens)), replace=False)
    x = tokens[np.sort(idx)].astype(np.float32).reshape(-1, tokens.shape[-1])
    mu = x.mean(0)
    _, _, vt = np.linalg.svd(x - mu, full_matrices=False)
    d = vt[0]
    scores = ((x - mu) @ d).reshape(len(idx), -1)
    b = border_mask(int(np.sqrt(tokens.shape[1])))
    if scores[:, b].mean() > scores[:, ~b].mean():
        d = -d
    return mu, d


def fg_scores(tokens: np.ndarray, mu: np.ndarray, d: np.ndarray) -> np.ndarray:
    return (tokens.astype(np.float32) - mu) @ d


def pooled_descriptors(tokens: np.ndarray, mu: np.ndarray, d: np.ndarray, batch: int = 512):
    """Return dict of (N, D) descriptors and the (N, P) foreground masks."""
    n, p, dim = tokens.shape
    out = {k: np.zeros((n, dim), np.float32) for k in ("all_mean", "fg_mean", "bg_mean")}
    masks = np.zeros((n, p), bool)
    for i in range(0, n, batch):
        t = tokens[i:i + batch].astype(np.float32)
        fg = fg_scores(t, mu, d) > 0
        # guarantee at least one patch on each side
        fg[fg.sum(1) == 0, p // 2] = True
        fg[fg.sum(1) == p, 0] = False
        w = fg[..., None]
        out["all_mean"][i:i + batch] = t.mean(1)
        out["fg_mean"][i:i + batch] = (t * w).sum(1) / w.sum(1)
        out["bg_mean"][i:i + batch] = (t * ~w).sum(1) / (~w).sum(1)
        masks[i:i + batch] = fg
    return out, masks
