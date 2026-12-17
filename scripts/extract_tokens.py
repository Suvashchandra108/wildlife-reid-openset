"""Save DINOv2 patch tokens (float16) for foreground-weighted pooling.

A 224x224 image gives a 16x16 grid of patch tokens. We keep them all so the
foreground analysis (``reid/foreground.py``) can be re-run cheaply.

    python scripts/extract_tokens.py --backbone dinov2_s
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reid.features import load_backbone, to_tensor  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov2_s")
    ap.add_argument("--data", default="data")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    torch.set_num_threads(4)
    data = Path(args.data)
    imgs = np.load(data / "images_224.npy", mmap_mode="r")
    model = load_backbone(args.backbone)
    dim = model.num_features
    path = data / "feats" / f"{args.backbone}_tokens.f16.npy"
    done_path = path.with_suffix(".done.txt")
    mode = "r+" if path.exists() else "w+"
    tok = np.lib.format.open_memmap(path, mode=mode, dtype=np.float16, shape=(len(imgs), 256, dim))
    start = int(done_path.read_text()) if done_path.exists() else 0
    t0 = time.time()
    with torch.no_grad():
        for i in range(start, len(imgs), args.batch):
            x = model.forward_features(to_tensor(imgs[i:i + args.batch], args.backbone))
            tok[i:i + len(x)] = x[:, model.num_prefix_tokens:].numpy().astype(np.float16)
            if (i // args.batch) % 20 == 0:
                tok.flush()
                done_path.write_text(str(i + len(x)))
                print(f"{i + len(x)}/{len(imgs)} ({time.time() - t0:.0f}s)", flush=True)
    tok.flush()
    done_path.write_text(str(len(imgs)))
    print("done")


if __name__ == "__main__":
    main()
