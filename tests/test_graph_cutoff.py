"""Leakage-critical: graph features never use transactions or labels from after the cutoff.

Point-in-time rule (D-01): a row on day d <= 6 uses edges of days 1..d-1; every later row
uses days 1..6. So changing anything on days >= d must not change the graph features of
any row on day d, and changing anything on days 7-10 must not change any graph feature.
"""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from amlgraph.graph import (account_features, graph_feature_names, point_in_time_features,
                            snapshot_edges)

OPTS = {"self_loops": "keep", "pagerank_weight": "count", "scale_counts": "per_day"}
TRAIN_LAST = 6
GCOLS = graph_feature_names()


def _toy(n=600, seed=0, n_accts=25) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    days = rng.integers(1, 11, n)
    return pl.DataFrame({
        "txn_id": np.arange(n, dtype=np.uint32),
        "day": days.astype(np.int16),
        "ts": [datetime(2022, 9, 1) + timedelta(days=int(d) - 1, minutes=int(m))
               for d, m in zip(days, rng.integers(0, 1440, n))],
        "from_bank": rng.integers(1, 4, n).astype(np.int32),
        "from_acct": [f"A{i}" for i in rng.integers(0, n_accts, n)],
        "to_bank": rng.integers(1, 4, n).astype(np.int32),
        "to_acct": [f"A{i}" for i in rng.integers(0, n_accts, n)],
        "amount_usd": rng.lognormal(5, 1, n),
        "is_laundering": (rng.random(n) < 0.05).astype(np.int8),
    })


def _perturb_from(txn: pl.DataFrame, first_day: int, seed: int = 1) -> pl.DataFrame:
    """Change every row on days >= first_day (amounts, labels) and add new edges there."""
    rng = np.random.default_rng(seed)
    late = pl.col("day") >= first_day
    changed = txn.with_columns(
        pl.when(late).then(pl.col("amount_usd") * 7.3).otherwise(pl.col("amount_usd")).alias("amount_usd"),
        pl.when(late).then(1 - pl.col("is_laundering")).otherwise(pl.col("is_laundering")).alias("is_laundering"),
    )
    extra = _toy(200, seed=seed + 10, n_accts=40).with_columns(
        (pl.col("txn_id") + 10_000).cast(pl.UInt32),
        pl.lit(None, dtype=pl.Int16).alias("day"))
    extra = extra.with_columns(pl.Series("day", rng.integers(first_day, 11, extra.height).astype(np.int16)))
    return pl.concat([changed, extra.select(changed.columns)])


def _graph_of(feats: pl.DataFrame, ids) -> pl.DataFrame:
    return feats.filter(pl.col("txn_id").is_in(ids.to_list())).sort("txn_id").select(["txn_id", *GCOLS])


@pytest.mark.parametrize("d", [1, 2, 4, 6])
def test_train_row_ignores_its_own_day_and_later(d):
    txn = _toy()
    base = point_in_time_features(txn, OPTS, TRAIN_LAST)
    pert = point_in_time_features(_perturb_from(txn, d), OPTS, TRAIN_LAST)
    ids = txn.filter(pl.col("day") == d)["txn_id"]
    assert _graph_of(base, ids).equals(_graph_of(pert, ids))


def test_val_and_test_rows_ignore_days_after_cutoff():
    txn = _toy()
    base = point_in_time_features(txn, OPTS, TRAIN_LAST)
    pert = point_in_time_features(_perturb_from(txn, TRAIN_LAST + 1), OPTS, TRAIN_LAST)
    assert _graph_of(base, txn["txn_id"]).equals(_graph_of(pert, txn["txn_id"]))


def test_labels_never_enter_graph_features():
    txn = _toy()
    flipped = txn.with_columns((1 - pl.col("is_laundering")).alias("is_laundering"))
    a = point_in_time_features(txn, OPTS, TRAIN_LAST)
    b = point_in_time_features(flipped, OPTS, TRAIN_LAST)
    assert a.select(GCOLS).equals(b.select(GCOLS))


def test_all_days_mode_does_use_later_edges():
    """Sanity check for leakage experiment 2: the leaky mode must actually leak."""
    txn = _toy()
    a = point_in_time_features(txn, OPTS, TRAIN_LAST, mode="all_days")
    b = point_in_time_features(_perturb_from(txn, TRAIN_LAST + 1), OPTS, TRAIN_LAST, mode="all_days")
    assert not _graph_of(a, txn["txn_id"]).equals(_graph_of(b, txn["txn_id"]))


def test_unseen_account_gets_zeros_and_flag():
    txn = _toy()
    new = txn.head(1).with_columns(pl.lit(99_999, dtype=pl.UInt32).alias("txn_id"), pl.lit(9, dtype=pl.Int16).alias("day"),
                                   pl.lit("NEW_S").alias("from_acct"), pl.lit("NEW_R").alias("to_acct"))
    feats = point_in_time_features(pl.concat([txn, new]), OPTS, TRAIN_LAST)
    row = feats.filter(pl.col("txn_id") == 99_999)
    assert row["src_unseen"].item() == 1 and row["dst_unseen"].item() == 1
    for c in GCOLS:
        if not c.endswith("unseen"):
            assert row[c].item() == 0.0, c


def test_day_one_rows_are_all_unseen():
    feats = point_in_time_features(_toy(), OPTS, TRAIN_LAST)
    day1 = feats.filter(pl.col("day") == 1)
    assert day1["src_unseen"].min() == 1 and day1["dst_unseen"].min() == 1


def test_hand_checked_values():
    # a->b, b->c, c->a (one triangle), plus a->b again and a self-transfer a->a
    e = pl.DataFrame({
        "from_bank": [1, 1, 1, 1, 1], "from_acct": ["a", "b", "c", "a", "a"],
        "to_bank": [1, 1, 1, 1, 1], "to_acct": ["b", "c", "a", "b", "a"],
        "amount_usd": [10.0, 20.0, 30.0, 5.0, 1.0],
    })
    f = account_features(e, {**OPTS, "scale_counts": "total"}, history_days=1).sort("acct")
    a = f.row(0, named=True)
    assert (a["out_deg"], a["in_deg"], a["out_cp"], a["in_cp"]) == (3, 2, 2, 2)  # self-loop kept
    assert f["triangles"].to_list() == [1.0, 1.0, 1.0]
    assert f["pagerank"].mean() == pytest.approx(1.0)
    assert a["out_amt"] == pytest.approx(np.log1p(16.0))
    no_loops = account_features(e, {**OPTS, "self_loops": "drop", "scale_counts": "total"}, 1).sort("acct")
    assert no_loops.row(0, named=True)["out_deg"] == 2
    per_day = account_features(e, OPTS, history_days=2).sort("acct")
    assert per_day.row(0, named=True)["out_deg"] == pytest.approx(1.5)


def test_snapshot_bounds():
    txn = _toy()
    s = snapshot_edges(txn, 1, 3)
    assert s.height == txn.filter(pl.col("day") <= 3).height
