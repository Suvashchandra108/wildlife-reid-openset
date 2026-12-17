import numpy as np
import pytest

from reid.metrics import (NEW, balanced_accuracy, best_threshold, nearest_gallery, novelty_auroc,
                          open_set_predict, open_set_scores, topk_accuracy)


def test_nearest_gallery_one_result_per_identity():
    gallery = np.array([[1, 0], [0.99, 0.1], [0, 1]], float)
    gids = np.array(["a", "a", "b"])
    ids, sims = nearest_gallery(np.array([[1.0, 0.0]]), gallery, gids, k=2)
    assert list(ids[0]) == ["a", "b"]
    assert sims[0, 0] == pytest.approx(1.0)
    assert sims[0, 1] == pytest.approx(0.0)


def test_topk():
    ranked = np.array([["a", "b"], ["b", "a"], ["c", "a"]])
    true = np.array(["a", "a", "a"])
    assert topk_accuracy(true, ranked, 1) == pytest.approx(1 / 3)
    assert topk_accuracy(true, ranked, 2) == pytest.approx(1.0)


def test_balanced_accuracy_weights_identities_equally():
    true = np.array(["a"] * 9 + ["b"])
    pred = np.array(["a"] * 9 + ["x"])
    assert balanced_accuracy(true, pred) == pytest.approx(0.5)


def test_open_set_predict_threshold():
    pred = open_set_predict(np.array(["a", "b"]), np.array([0.9, 0.2]), 0.5)
    assert list(pred) == ["a", NEW]


def test_open_set_scores_perfect_separation():
    s = open_set_scores(["a", "b"], ["a", "b"], [0.9, 0.8], ["c", "d"], ["a", "b"], [0.1, 0.2], 0.5)
    assert s == {"BAKS": 1.0, "BAUS": 1.0, "geo_mean": 1.0}
    t = best_threshold(["a", "b"], ["a", "b"], [0.9, 0.8], ["c", "d"], ["a", "b"], [0.1, 0.2])
    assert 0.2 < t <= 0.8


def test_known_query_matched_to_wrong_animal_counts_as_error():
    s = open_set_scores(["a"], ["b"], [0.9], ["c"], ["a"], [0.1], 0.5)
    assert s["BAKS"] == 0.0 and s["BAUS"] == 1.0


def test_auroc():
    assert novelty_auroc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0
