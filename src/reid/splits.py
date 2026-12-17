"""Open-set re-identification splits.

Each species is split by *identity* into three disjoint groups:

* ``known``        individuals that appear in the gallery (the "database" of
                   animals we already have photos of),
* ``unknown_val``  individuals never seen in the gallery, used only to pick the
                   "new individual" threshold,
* ``unknown_test`` individuals never seen in the gallery, used only for the
                   final numbers.

Images of known individuals are then split into gallery and query images,
either at random or by time (earliest encounters go to the gallery, later
encounters become queries). The time-aware split is the realistic one: a
random split puts near-duplicate frames of the same encounter on both sides
and inflates accuracy.

Known queries are split again into validation and test halves, by identity
balanced random assignment, so the threshold is never tuned on test images.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ROLES = ("gallery", "query_known_val", "query_known_test", "query_unknown_val", "query_unknown_test")


def _split_identities(ids: list[str], rng: np.random.Generator, frac_known: float, frac_unknown_val: float):
    ids = list(ids)
    rng.shuffle(ids)
    n = len(ids)
    n_known = int(round(frac_known * n))
    n_uval = int(round(frac_unknown_val * n))
    return set(ids[:n_known]), set(ids[n_known:n_known + n_uval]), set(ids[n_known + n_uval:])


def make_open_set_split(
    df: pd.DataFrame,
    mode: str = "random",
    seed: int = 0,
    frac_known: float = 0.5,
    frac_unknown_val: float = 0.15,
    gallery_frac: float = 0.5,
) -> pd.DataFrame:
    """Return a copy of ``df`` with a ``role`` column (one of ``ROLES``).

    ``df`` needs ``identity`` and, for ``mode="time"``, a ``date`` column.
    Individuals with a single image cannot be both in the gallery and queried,
    so they are only ever used as unknown individuals.
    """
    if mode not in {"random", "time"}:
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "time" and df["date"].isna().all():
        raise ValueError("time split needs dates")
    rng = np.random.default_rng(seed)
    df = df.copy()
    counts = df["identity"].value_counts()
    multi = sorted(counts[counts >= 2].index)
    single = sorted(counts[counts < 2].index)
    known, uval, utest = _split_identities(multi, rng, frac_known, frac_unknown_val)
    # singletons are spread over the two unknown groups in the same proportion
    s_uval, s_utest = set(), set()
    for ident in single:
        (s_uval if rng.random() < frac_unknown_val / (1 - frac_known) else s_utest).add(ident)
    uval |= s_uval
    utest |= s_utest

    role = pd.Series(index=df.index, dtype=object)
    role[df["identity"].isin(uval)] = "query_unknown_val"
    role[df["identity"].isin(utest)] = "query_unknown_test"

    for ident in sorted(known):
        idx = df.index[df["identity"] == ident]
        if mode == "time":
            order = df.loc[idx].sort_values(["date", "image_id"]).index
        else:
            order = idx[rng.permutation(len(idx))]
        n_gal = min(max(1, int(round(gallery_frac * len(order)))), len(order) - 1)
        role[order[:n_gal]] = "gallery"
        queries = list(order[n_gal:])
        rng.shuffle(queries)
        half = len(queries) // 2
        # with one query, toss a coin between val and test
        if len(queries) == 1:
            half = int(rng.random() < 0.5)
        role[queries[:half]] = "query_known_val"
        role[queries[half:]] = "query_known_test"

    df["role"] = role
    assert df["role"].notna().all()
    return df


def check_split(df: pd.DataFrame) -> None:
    """Assert the invariants the evaluation relies on."""
    gal_ids = set(df.loc[df.role == "gallery", "identity"])
    for r in ("query_unknown_val", "query_unknown_test"):
        assert not (set(df.loc[df.role == r, "identity"]) & gal_ids), f"{r} leaks into gallery"
    for r in ("query_known_val", "query_known_test"):
        assert set(df.loc[df.role == r, "identity"]) <= gal_ids, f"{r} has ids missing from gallery"
    uv = set(df.loc[df.role == "query_unknown_val", "identity"])
    ut = set(df.loc[df.role == "query_unknown_test", "identity"])
    assert not (uv & ut), "unknown val/test share identities"
