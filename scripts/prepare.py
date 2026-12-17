"""Build the image cache and the open-set splits.

Reads the AnimalCLEF26 training images (lynx, salamander, sea turtle), squashes
each one to 224x224 and stores them in one uint8 memmap, then writes
``data/splits.csv`` with a role per image for every (species, split mode, seed).

    python scripts/prepare.py --zip /path/to/train.zip --meta /path/to/metadata.csv
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reid.splits import check_split, make_open_set_split  # noqa: E402

SIZE = 224
SPECIES = {"LynxID2025": "lynx", "SalamanderID2025": "salamander", "SeaTurtleID2022": "sea_turtle"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    meta = pd.read_csv(args.meta)
    meta = meta[(meta.split == "train") & meta.dataset.isin(SPECIES)].reset_index(drop=True)
    meta["species"] = meta.dataset.map(SPECIES)
    meta["row"] = np.arange(len(meta))
    cols = ["row", "image_id", "identity", "date", "orientation", "species", "path"]
    meta[cols].to_csv(out / "images.csv", index=False)

    cache = out / "images_224.npy"
    if not cache.exists():
        arr = np.lib.format.open_memmap(out / "tmp.npy", mode="w+", dtype=np.uint8, shape=(len(meta), SIZE, SIZE, 3))
        with zipfile.ZipFile(args.zip) as zf:
            for i, p in enumerate(meta.path):
                with zf.open(p) as f:
                    img = Image.open(io.BytesIO(f.read())).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
                arr[i] = np.asarray(img)
                if i % 1000 == 0:
                    print(f"cached {i}/{len(meta)}", flush=True)
        arr.flush()
        del arr
        (out / "tmp.npy").rename(cache)

    rows = []
    for species, g in meta.groupby("species"):
        modes = ["random"] + (["time"] if g.date.notna().mean() > 0.9 else [])
        for mode in modes:
            for seed in args.seeds:
                s = make_open_set_split(g, mode=mode, seed=seed)
                check_split(s)
                rows.append(pd.DataFrame({"row": s.row, "species": species, "mode": mode,
                                          "seed": seed, "role": s.role}))
    splits = pd.concat(rows)
    splits.to_csv(out / "splits.csv", index=False)
    print(splits.groupby(["species", "mode", "seed", "role"]).size().unstack().loc[(slice(None), slice(None), 0)])


if __name__ == "__main__":
    main()
