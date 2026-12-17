"""Extract frozen features for every cached image, resumably.

Features are written in chunks to ``data/feats/<backbone>/chunk_XXXXX.npy`` so
an interrupted run continues where it stopped.

    python scripts/extract.py --backbone dinov2_s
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

CHUNK = 256


def load_cache(data: Path) -> np.ndarray:
    return np.load(data / "images_224.npy", mmap_mode="r")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    torch.set_num_threads(4)
    data = Path(args.data)
    imgs = load_cache(data)
    outdir = data / "feats" / args.backbone
    outdir.mkdir(parents=True, exist_ok=True)
    model = load_backbone(args.backbone)
    n_chunks = (len(imgs) + CHUNK - 1) // CHUNK
    t0 = time.time()
    for c in range(n_chunks):
        f = outdir / f"chunk_{c:05d}.npy"
        if f.exists():
            continue
        lo, hi = c * CHUNK, min((c + 1) * CHUNK, len(imgs))
        feats = [embed(model, imgs[i:min(i + args.batch, hi)], args.backbone) for i in range(lo, hi, args.batch)]
        np.save(f.with_suffix(".tmp.npy"), np.concatenate(feats))
        f.with_suffix(".tmp.npy").rename(f)
        print(f"{args.backbone} chunk {c + 1}/{n_chunks} ({time.time() - t0:.0f}s)", flush=True)
    allf = np.concatenate([np.load(outdir / f"chunk_{c:05d}.npy") for c in range(n_chunks)])
    np.save(data / "feats" / f"{args.backbone}.npy", allf.astype(np.float32))
    print("saved", allf.shape)


if __name__ == "__main__":
    main()
