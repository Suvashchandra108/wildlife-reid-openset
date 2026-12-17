"""Pixel-level foreground/background probe.

Pooling background *tokens* is not a clean test, because a ViT mixes
information between all tokens: a "background" token can still carry
information about the animal. Here we instead grey out pixels and re-embed:

* ``fg_only`` – background pixels replaced with grey (the model sees only the animal),
* ``bg_only`` – animal pixels replaced with grey (the model sees only the surroundings).

    python scripts/masked_extract.py --backbone dinov2_s
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reid.features import embed, load_backbone  # noqa: E402

GREY = 127


def apply_mask(imgs: np.ndarray, masks: np.ndarray, keep_fg: bool) -> np.ndarray:
    """imgs (N,224,224,3) uint8, masks (N,256) bool on the 16x16 patch grid."""
    m = masks.reshape(-1, 16, 16).repeat(14, 1).repeat(14, 2)
    keep = m if keep_fg else ~m
    out = imgs.copy()
    out[~keep] = GREY
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov2_s")
    ap.add_argument("--mask-from", default="dinov2_s")
    ap.add_argument("--data", default="data")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    torch.set_num_threads(4)
    data = Path(args.data)
    imgs = np.load(data / "images_224.npy", mmap_mode="r")
    masks = np.load(data / f"fg_masks_{args.mask_from}.npy")
    model = load_backbone(args.backbone)
    for variant, keep_fg in (("fg_only", True), ("bg_only", False)):
        out = data / "feats" / f"{args.backbone}_{variant}.npy"
        if out.exists():
            continue
        part = out.with_suffix(".partial.npy")
        feats = list(np.load(part)) if part.exists() else []
        t0 = time.time()
        for i in range(len(feats), len(imgs), args.batch):
            x = apply_mask(np.asarray(imgs[i:i + args.batch]), masks[i:i + args.batch], keep_fg)
            feats.extend(embed(model, x, args.backbone))
            if (i // args.batch) % 40 == 0:
                np.save(part, np.asarray(feats, np.float32))
                print(variant, len(feats), f"{time.time() - t0:.0f}s", flush=True)
        np.save(out, np.asarray(feats, np.float32))
        part.unlink(missing_ok=True)
        print("saved", out)


if __name__ == "__main__":
    main()
