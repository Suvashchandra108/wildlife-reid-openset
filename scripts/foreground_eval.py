"""Does re-identification rely on the animal or on the background?

For each species we build label-free foreground masks from DINOv2 patch
tokens and compare descriptors pooled from the whole image, the animal only
and the background only. Writes ``results/foreground.csv`` and
``data/fg_masks_<backbone>.npy``.

    python scripts/foreground_eval.py --backbone dinov2_s
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate_run  # noqa: E402
from reid.arcface import project, train_arcface  # noqa: E402
from reid.foreground import fit_fg_direction, pooled_descriptors  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov2_s")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    torch.set_num_threads(1)
    data, out = Path(args.data), Path(args.out)
    images = pd.read_csv(data / "images.csv")
    splits = pd.read_csv(data / "splits.csv")
    tokens = np.load(data / "feats" / f"{args.backbone}_tokens.f16.npy", mmap_mode="r")
    cls = np.load(data / "feats" / f"{args.backbone}.npy")

    desc = {k: np.zeros((len(images), tokens.shape[-1]), np.float32) for k in ("all_mean", "fg_mean", "bg_mean")}
    masks = np.zeros((len(images), tokens.shape[1]), bool)
    for species, g in images.groupby("species"):
        rows = g.row.to_numpy()
        t = tokens[rows.min():rows.max() + 1]  # species are stored contiguously
        assert (np.diff(rows) == 1).all()
        mu, d = fit_fg_direction(t)
        dd, m = pooled_descriptors(t, mu, d)
        for k in desc:
            desc[k][rows] = dd[k]
        masks[rows] = m
        print(species, "mean foreground fraction", round(float(m.mean()), 3), flush=True)
    np.save(data / f"fg_masks_{args.backbone}.npy", masks)
    desc["cls"] = cls
    for variant in ("fg_only", "bg_only"):
        f = data / "feats" / f"{args.backbone}_{variant}.npy"
        if f.exists():
            desc[f"pixels_{variant}"] = np.load(f)
    desc["cls+fg"] = np.concatenate([cls / np.linalg.norm(cls, axis=1, keepdims=True),
                                     desc["fg_mean"] / np.linalg.norm(desc["fg_mean"], axis=1, keepdims=True)], 1)

    rows_out = []
    for (species, mode, seed), s in splits.groupby(["species", "mode", "seed"]):
        r_idx = s.row.to_numpy()
        ids = images.identity.to_numpy()[r_idx].astype(str)
        roles = s.role.to_numpy()
        gal = roles == "gallery"
        for name, f in desc.items():
            ff = f[r_idx]
            for meth, x in (("frozen", ff), ("arcface", project(train_arcface(ff[gal], ids[gal], seed=seed), ff))):
                r = evaluate_run(x, ids, roles)
                r.update(species=species, mode=mode, seed=seed, backbone=args.backbone, descriptor=name, method=meth)
                rows_out.append(r)
        print(species, mode, seed, flush=True)
    res = pd.DataFrame(rows_out)
    res.to_csv(out / f"foreground_{args.backbone}.csv", index=False)
    print(res.groupby(["species", "mode", "method", "descriptor"])[["top1", "auroc_new", "geo_mean"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
