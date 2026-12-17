"""Retrieval and open-set metrics for re-identification."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

NEW = "__new__"


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def nearest_gallery(query: np.ndarray, gallery: np.ndarray, gallery_ids: np.ndarray, k: int = 5):
    """Cosine-similarity nearest neighbours, one result per *identity*.

    Returns (top-k identities, their similarities) per query. Using the best
    image per identity stops one individual with many photos from filling
    the whole top-k list.
    """
    sims = l2norm(query) @ l2norm(gallery).T
    uniq, inv = np.unique(gallery_ids, return_inverse=True)
    per_id = np.full((len(query), len(uniq)), -np.inf)
    for j in range(len(uniq)):
        per_id[:, j] = sims[:, inv == j].max(axis=1)
    order = np.argsort(-per_id, axis=1)[:, :k]
    return uniq[order], np.take_along_axis(per_id, order, axis=1)


def topk_accuracy(true_ids: np.ndarray, ranked_ids: np.ndarray, k: int) -> float:
    return float(np.mean([t in r[:k] for t, r in zip(true_ids, ranked_ids)]))


def balanced_accuracy(true_ids: np.ndarray, pred_ids: np.ndarray) -> float:
    """Accuracy averaged over identities, so frequently photographed animals
    do not dominate (the AnimalCLEF convention)."""
    true_ids = np.asarray(true_ids, dtype=object)
    if len(true_ids) == 0:
        return float("nan")
    _, inv = np.unique(true_ids.astype(str), return_inverse=True)
    correct = (np.asarray(pred_ids, dtype=object) == true_ids).astype(float)
    return float(np.mean(np.bincount(inv, weights=correct) / np.bincount(inv)))


def open_set_predict(top1_ids: np.ndarray, top1_sims: np.ndarray, threshold: float) -> np.ndarray:
    pred = np.asarray(top1_ids, dtype=object).copy()
    pred[np.asarray(top1_sims) < threshold] = NEW
    return pred


def open_set_scores(known_true, known_top1, known_sim, unknown_true, unknown_top1, unknown_sim, threshold):
    """BAKS, BAUS and their geometric mean at a given threshold.

    BAKS: balanced accuracy on queries of known individuals (must be matched
          to the right gallery individual AND be above threshold).
    BAUS: balanced accuracy on queries of new individuals (must be flagged
          as new, i.e. below threshold).
    """
    pk = open_set_predict(known_top1, known_sim, threshold)
    pu = open_set_predict(unknown_top1, unknown_sim, threshold)
    baks = balanced_accuracy(np.asarray(known_true, dtype=object), pk)
    ut = np.asarray(unknown_true, dtype=object)
    baus = balanced_accuracy(ut, np.where(pu == NEW, ut, "x"))
    return {"BAKS": baks, "BAUS": baus, "geo_mean": float(np.sqrt(baks * baus))}


def best_threshold(known_true, known_top1, known_sim, unknown_true, unknown_top1, unknown_sim, grid=None):
    """Pick the threshold maximising the BAKS/BAUS geometric mean."""
    allsims = np.concatenate([known_sim, unknown_sim])
    if grid is None:
        grid = np.unique(np.quantile(allsims, np.linspace(0, 1, 101)))
    best = max(grid, key=lambda t: open_set_scores(known_true, known_top1, known_sim,
                                                    unknown_true, unknown_top1, unknown_sim, t)["geo_mean"])
    return float(best)


def novelty_auroc(known_sim: np.ndarray, unknown_sim: np.ndarray) -> float:
    """AUROC for telling known from new individuals by top-1 similarity."""
    y = np.r_[np.ones(len(known_sim)), np.zeros(len(unknown_sim))]
    return float(roc_auc_score(y, np.r_[known_sim, unknown_sim]))
