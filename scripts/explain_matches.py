"""Occlusion maps for a few correct matches (one per species).

    python scripts/explain_matches.py --backbone dinov2_s
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reid.explain import occlusion_map  # noqa: E402
from reid.features import load_backbone  # noqa: E402
from reid.metrics import l2norm  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov2_s")
    ap.add_argument("--data", default="data")
    ap.add_argument("--per-species", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(4)
    data = Path(args.data)
    images = pd.read_csv(data / "images.csv")
    splits = pd.read_csv(data / "splits.csv")
    imgs = np.load(data / "images_224.npy", mmap_mode="r")
    feats = l2norm(np.load(data / "feats" / f"{args.backbone}.npy"))
    model = load_backbone(args.backbone)
    rng = np.random.default_rng(0)

    pairs = []
    for species in ("lynx", "salamander", "sea_turtle"):
        s = splits[(splits.species == species) & (splits.seed == 0)]
        s = s[s["mode"] == ("time" if "time" in set(s["mode"]) else "random")]
        gal = s[s.role == "gallery"].row.to_numpy()
        qry = s[s.role == "query_known_test"].row.to_numpy()
        sims = feats[qry] @ feats[gal].T
        best = sims.argmax(1)
        correct = images.identity.to_numpy()[qry] == images.identity.to_numpy()[gal[best]]
        choice = rng.choice(np.flatnonzero(correct), args.per_species, replace=False)
        pairs += [(species, qry[c], gal[best[c]], sims[c, best[c]]) for c in choice]

    fig, ax = plt.subplots(len(pairs), 3, figsize=(7.5, 2.6 * len(pairs)))
    for r, (species, q, g, sim) in enumerate(pairs):
        heat = occlusion_map(model, args.backbone, np.asarray(imgs[q]), np.asarray(imgs[g]))
        ax[r, 0].imshow(imgs[q])
        ax[r, 0].set_title(f"{species}: query", fontsize=9)
        ax[r, 1].imshow(imgs[g])
        ax[r, 1].set_title(f"top-1 gallery match (cos {sim:.2f})", fontsize=9)
        ax[r, 2].imshow(imgs[q])
        ax[r, 2].imshow(heat, cmap="magma", alpha=0.6)
        ax[r, 2].set_title("what the match relies on", fontsize=9)
        for a in ax[r]:
            a.axis("off")
        print(species, q, g, flush=True)
    plt.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    plt.savefig("figures/occlusion_matches.png", dpi=110)


if __name__ == "__main__":
    main()
