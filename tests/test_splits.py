import numpy as np
import pandas as pd
import pytest

from reid.splits import ROLES, check_split, make_open_set_split


def toy(n_ids=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_ids):
        for j in range(int(rng.integers(1, 8))):
            rows.append({"image_id": len(rows), "identity": f"id{i}", "date": f"2020-01-{j + 1:02d}"})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("mode", ["random", "time"])
def test_split_invariants(mode):
    s = make_open_set_split(toy(), mode=mode, seed=1)
    check_split(s)
    assert set(s.role) <= set(ROLES)
    assert (s.role == "gallery").any() and (s.role == "query_unknown_test").any()


def test_time_split_gallery_is_earlier():
    s = make_open_set_split(toy(), mode="time", seed=0)
    for ident, g in s[s.role != "query_unknown_val"].groupby("identity"):
        if (g.role == "gallery").any():
            assert g[g.role == "gallery"].date.max() <= g[g.role.str.startswith("query_known")].date.min()


def test_singletons_are_never_known():
    s = make_open_set_split(toy(), seed=0)
    counts = s.identity.value_counts()
    singles = counts[counts == 1].index
    assert s[s.identity.isin(singles)].role.str.startswith("query_unknown").all()


def test_deterministic():
    a = make_open_set_split(toy(), seed=3)
    b = make_open_set_split(toy(), seed=3)
    assert (a.role == b.role).all()
