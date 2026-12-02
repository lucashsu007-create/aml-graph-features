"""Leakage-critical: the neighbour-label feature (leakage experiment 3).

The honest variant must not change when labels on the row's own day or later change.
The naive variant is the documented leak: a training row's own label moves its feature.
"""

import polars as pl
import pytest

from amlgraph.neighbour import NBR_COLS, neighbour_feature, share_involved
from test_graph_cutoff import _toy

TRAIN_LAST = 6


def _flip_from(txn: pl.DataFrame, first_day: int) -> pl.DataFrame:
    return txn.with_columns(
        pl.when(pl.col("day") >= first_day).then(1 - pl.col("is_laundering"))
        .otherwise(pl.col("is_laundering")).alias("is_laundering"))


@pytest.mark.parametrize("d", [2, 4, 6])
def test_honest_ignores_labels_from_own_day_on(d):
    txn = _toy()
    a = neighbour_feature(txn, "honest", TRAIN_LAST)
    b = neighbour_feature(_flip_from(txn, d), "honest", TRAIN_LAST)
    ids = txn.filter(pl.col("day") == d)["txn_id"].to_list()
    assert a.filter(pl.col("txn_id").is_in(ids)).equals(b.filter(pl.col("txn_id").is_in(ids)))


@pytest.mark.parametrize("variant", ["naive", "honest"])
def test_val_test_rows_ignore_labels_after_cutoff(variant):
    txn = _toy()
    a = neighbour_feature(txn, variant, TRAIN_LAST)
    b = neighbour_feature(_flip_from(txn, TRAIN_LAST + 1), variant, TRAIN_LAST)
    assert a.equals(b)


def test_naive_uses_the_rows_own_label():
    """The leak, made explicit: flip ONE training row's label and its own feature moves."""
    txn = _toy()
    base = neighbour_feature(txn, "naive", TRAIN_LAST)
    moved = 0
    for tid in txn.filter((pl.col("day") <= TRAIN_LAST) & (pl.col("from_acct") != pl.col("to_acct")))["txn_id"].head(30):
        flipped = txn.with_columns(pl.when(pl.col("txn_id") == tid).then(1 - pl.col("is_laundering"))
                                   .otherwise(pl.col("is_laundering")).alias("is_laundering"))
        f = neighbour_feature(flipped, "naive", TRAIN_LAST)
        moved += int(not f.filter(pl.col("txn_id") == tid).equals(base.filter(pl.col("txn_id") == tid)))
    assert moved > 0


def test_share_values():
    w = pl.DataFrame({"from_bank": [1, 1, 1], "from_acct": ["a", "a", "c"],
                      "to_bank": [1, 1, 1], "to_acct": ["b", "c", "d"], "is_laundering": [0, 0, 1]})
    s = {r["acct"]: r["share"] for r in share_involved(w).iter_rows(named=True)}
    # involved = {c, d}; a's counterparties {b, c} -> 0.5; c's {a, d} -> 0.5; d's {c} -> 1.0
    assert s == {"a": 0.5, "b": 0.0, "c": 0.5, "d": 1.0}
    assert set(NBR_COLS) == {"src_nbr_laund", "dst_nbr_laund"}
