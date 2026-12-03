"""Neighbour-label feature for leakage experiment 3 (D-11).

For an account: the share of its distinct counterparties (other accounts it sent to or
received from) that are "involved", i.e. sent or received at least one laundering
transaction. Computed for the sender (src_nbr_laund) and the receiver (dst_nbr_laund).

- naive:  edges and labels of the whole training window (days 1..6) for every row. A
          training row's own label is in its own feature -> target leakage.
- honest: point-in-time. A training row on day d uses edges and labels of days 1..d-1;
          later rows use days 1..6. Still assumes labels are known with no delay.
"""

from __future__ import annotations

import polars as pl

NBR_COLS = ["src_nbr_laund", "dst_nbr_laund"]


def involved_accounts(window: pl.DataFrame) -> pl.DataFrame:
    """Accounts (nb, na) that sent or received at least one laundering transaction in window."""
    bad = window.filter(pl.col("is_laundering") == 1)
    return pl.concat([
        bad.select(pl.col("from_bank").alias("nb"), pl.col("from_acct").alias("na")),
        bad.select(pl.col("to_bank").alias("nb"), pl.col("to_acct").alias("na")),
    ]).unique().with_columns(pl.lit(1.0).alias("inv"))


def share_involved(window: pl.DataFrame) -> pl.DataFrame:
    """One row per account in `window`: share of distinct other counterparties involved."""
    e = window.filter(~((pl.col("from_bank") == pl.col("to_bank")) & (pl.col("from_acct") == pl.col("to_acct"))))
    pairs = pl.concat([
        e.select(pl.col("from_bank").alias("bank"), pl.col("from_acct").alias("acct"),
                 pl.col("to_bank").alias("nb"), pl.col("to_acct").alias("na")),
        e.select(pl.col("to_bank").alias("bank"), pl.col("to_acct").alias("acct"),
                 pl.col("from_bank").alias("nb"), pl.col("from_acct").alias("na")),
    ]).unique()
    return (pairs.join(involved_accounts(window), on=["nb", "na"], how="left")
            .group_by(["bank", "acct"]).agg(pl.col("inv").fill_null(0.0).mean().alias("share")))


def _attach(rows: pl.DataFrame, share: pl.DataFrame) -> pl.DataFrame:
    out = rows
    for col, (b, a) in (("src_nbr_laund", ("from_bank", "from_acct")), ("dst_nbr_laund", ("to_bank", "to_acct"))):
        out = out.join(share.rename({"bank": b, "acct": a, "share": col}), on=[b, a], how="left") \
                 .with_columns(pl.col(col).fill_null(0.0))
    return out


def neighbour_feature(txn: pl.DataFrame, variant: str, train_last_day: int) -> pl.DataFrame:
    """Return txn_id + NBR_COLS for every row of txn."""
    cols = ["txn_id", "day", "from_bank", "from_acct", "to_bank", "to_acct", "is_laundering"]
    t = txn.select(cols)
    window = lambda lo, hi: t.filter(pl.col("day").is_between(lo, hi))  # noqa: E731
    if variant == "naive":
        out = _attach(t, share_involved(window(1, train_last_day)))
    elif variant == "honest":
        parts = [_attach(t.filter(pl.col("day") == d), share_involved(window(1, d - 1)))
                 for d in range(1, train_last_day + 1)]
        parts.append(_attach(t.filter(pl.col("day") > train_last_day), share_involved(window(1, train_last_day))))
        out = pl.concat(parts)
    else:
        raise ValueError(f"variant must be naive or honest, not {variant!r}")
    return out.select("txn_id", *NBR_COLS).sort("txn_id")
