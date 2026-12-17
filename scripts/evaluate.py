"""Evaluate every backbone x method x species x split mode x seed.

Writes ``results/runs.csv`` (one row per run) and ``results/summary.csv``
(mean and std over seeds).

    python scripts/evaluate.py --backbones dinov2_s dinov2_b megadesc_t megadesc_b
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reid.arcface import project, train_arcface  # noqa: E402
from reid.metrics import best_threshold, nearest_gallery, novelty_auroc, open_set_scores, topk_accuracy  # noqa: E402


def evaluate_run(feats, ids, roles):
    gal = roles == "gallery"
    out = {}
    res = {}
    for r in ("query_known_val", "query_known_test", "query_unknown_val", "query_unknown_test"):
        m = roles == r
        res[r] = (ids[m], *nearest_gallery(feats[m], feats[gal], ids[gal], k=5))
    kt_true, kt_rank, kt_sim = res["query_known_test"]
    out["top1"] = topk_accuracy(kt_true, kt_rank, 1)
    out["top5"] = topk_accuracy(kt_true, kt_rank, 5)
    ut_true, ut_rank, ut_sim = res["query_unknown_test"]
    out["auroc_new"] = novelty_auroc(kt_sim[:, 0], ut_sim[:, 0])
    kv_true, kv_rank, kv_sim = res["query_known_val"]
    uv_true, uv_rank, uv_sim = res["query_unknown_val"]
    t = best_threshold(kv_true, kv_rank[:, 0], kv_sim[:, 0], uv_true, uv_rank[:, 0], uv_sim[:, 0])
    out["threshold"] = t
    out.update(open_set_scores(kt_true, kt_rank[:, 0], kt_sim[:, 0], ut_true, ut_rank[:, 0], ut_sim[:, 0], t))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-arcface", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(exist_ok=True)
    images = pd.read_csv(data / "images.csv")
    splits = pd.read_csv(data / "splits.csv")
    feats = {b: np.load(data / "feats" / f"{b}.npy") for b in args.backbones}

    rows = []
    for (species, mode, seed), s in splits.groupby(["species", "mode", "seed"]):
        rowidx = s.row.to_numpy()
        ids = images.identity.to_numpy()[rowidx].astype(str)
        roles = s.role.to_numpy()
        gal = roles == "gallery"
        for b in args.backbones:
            f = feats[b][rowidx]
            methods = {"frozen": f}
            if not args.no_arcface:
                head = train_arcface(f[gal], ids[gal], seed=seed)
                methods["arcface"] = project(head, f)
            for meth, ff in methods.items():
                r = evaluate_run(ff, ids, roles)
                r.update(species=species, mode=mode, seed=seed, backbone=b, method=meth)
                rows.append(r)
                print(f"{species:10s} {mode:6s} s{seed} {b:10s} {meth:7s} top1={r['top1']:.3f} "
                      f"auroc={r['auroc_new']:.3f} BAKS={r['BAKS']:.3f} BAUS={r['BAUS']:.3f}", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    metrics = ["top1", "top5", "auroc_new", "BAKS", "BAUS", "geo_mean"]
    summ = runs.groupby(["species", "mode", "backbone", "method"])[metrics].agg(["mean", "std"]).round(3)
    summ.to_csv(out / "summary.csv")
    print(runs.groupby(["species", "mode", "backbone", "method"])[metrics].mean().round(3).to_string())


if __name__ == "__main__":
    main()
