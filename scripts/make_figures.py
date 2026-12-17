"""Make the README figures from results/*.csv.

    python scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG = Path("figures")
COL = {"frozen": "#9aa5b1", "arcface": "#2f6fb0"}


def split_gap(runs: pd.DataFrame) -> None:
    """Random vs time-aware split: how much does a random split flatter us?"""
    r = runs[(runs.method == "frozen") & runs.species.isin(["salamander", "sea_turtle"])]
    m = r.groupby(["species", "backbone", "mode"]).top1.agg(["mean", "std"]).reset_index()
    labels = [f"{s}\n{b}" for s, b in m[["species", "backbone"]].drop_duplicates().itertuples(index=False)]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for k, (mode, c) in enumerate((("random", "#e8a33d"), ("time", "#2f6fb0"))):
        mm = m[m["mode"] == mode]
        ax.bar(x + (k - 0.5) * 0.38, mm["mean"], 0.38, yerr=mm["std"], color=c, label=f"{mode} split", capsize=2)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("top-1 accuracy (known animals)")
    ax.set_title("Random splits overstate accuracy: later encounters are harder", fontsize=10)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG / "split_gap.png", dpi=130)


def open_set(runs: pd.DataFrame) -> None:
    r = runs[runs["mode"] == np.where(runs.species == "lynx", "random", "time")]
    m = r.groupby(["species", "backbone", "method"])[["BAKS", "BAUS"]].mean().reset_index()
    species = ["lynx", "salamander", "sea_turtle"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, sp in zip(axes, species):
        mm = m[m.species == sp]
        for _, row in mm.iterrows():
            ax.scatter(row.BAUS, row.BAKS, s=60, color=COL[row.method],
                       marker="o" if row.backbone.startswith("dinov2") else "s")
            ax.annotate(row.backbone, (row.BAUS, row.BAKS), fontsize=7, xytext=(4, 3), textcoords="offset points")
        ax.set_title(sp)
        ax.set_xlabel("BAUS: new animals flagged as new")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("BAKS: known animals matched correctly")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in COL.items()]
    axes[-1].legend(handles=handles, frameon=False, fontsize=8)
    fig.suptitle("Open-set trade-off at the validation-tuned threshold (time split; lynx: random)", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG / "open_set.png", dpi=130)


def foreground(fg: pd.DataFrame) -> None:
    order = ["cls", "fg_mean", "bg_mean", "pixels_fg_only", "pixels_bg_only"]
    order = [o for o in order if o in set(fg.descriptor)]
    r = fg[(fg.method == "frozen") & (fg["mode"] == np.where(fg.species == "lynx", "random", "time"))]
    m = r.groupby(["species", "descriptor"]).top1.mean().unstack()[order]
    ax = m.plot.bar(figsize=(8, 3.2), rot=0, width=0.8,
                    color=["#333", "#2f6fb0", "#e8a33d", "#6aa84f", "#cc4125"][:len(order)])
    ax.set_ylabel("top-1 accuracy")
    ax.set_xlabel("")
    ax.set_title("Animal vs surroundings: which part of the photo identifies the individual?", fontsize=10)
    ax.legend(fontsize=7, frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG / "foreground.png", dpi=130)


def masks_figure() -> None:
    data = Path("data")
    if not (data / "fg_masks_dinov2_s.npy").exists():
        return
    imgs = np.load(data / "images_224.npy", mmap_mode="r")
    masks = np.load(data / "fg_masks_dinov2_s.npy")
    meta = pd.read_csv(data / "images.csv")
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(2, 6, figsize=(11, 4))
    for c, sp in enumerate(["lynx", "salamander", "sea_turtle"]):
        for k, i in enumerate(rng.choice(meta[meta.species == sp].row.to_numpy(), 2, replace=False)):
            col = 2 * c + k
            ax[0, col].imshow(imgs[i])
            ax[1, col].imshow(imgs[i])
            ax[1, col].imshow(np.kron(masks[i].reshape(16, 16), np.ones((14, 14))), alpha=0.45, cmap="coolwarm")
            ax[0, col].set_title(sp, fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("Label-free foreground masks from the first PCA component of DINOv2 patch tokens (red = animal)",
                 fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG / "fg_masks.png", dpi=110)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    runs = pd.read_csv("results/runs.csv")
    split_gap(runs)
    open_set(runs)
    f = Path("results/foreground_dinov2_s.csv")
    if f.exists():
        foreground(pd.read_csv(f))
    masks_figure()


if __name__ == "__main__":
    main()
