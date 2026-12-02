"""Baseline arm: transaction-level features only.

FX rates (D-02) and category vocabularies are learned from the training window only, so
no information from later days enters the features.
"""

from __future__ import annotations

import polars as pl

USD = "US Dollar"
CAT_COLS = ["pay_format", "cur_paid", "cur_recv"]


def fx_rates(df: pl.DataFrame, train_last_day: int) -> dict[str, float]:
    """USD per unit of each currency: median implied rate over cross-currency rows with
    USD on one side, days <= train_last_day."""
    tr = df.filter((pl.col("day") <= train_last_day) & (pl.col("amt_paid") > 0) & (pl.col("amt_recv") > 0))
    to_usd = tr.filter((pl.col("cur_recv") == USD) & (pl.col("cur_paid") != USD)).select(
        pl.col("cur_paid").alias("cur"), (pl.col("amt_recv") / pl.col("amt_paid")).alias("usd_per"))
    from_usd = tr.filter((pl.col("cur_paid") == USD) & (pl.col("cur_recv") != USD)).select(
        pl.col("cur_recv").alias("cur"), (pl.col("amt_paid") / pl.col("amt_recv")).alias("usd_per"))
    med = pl.concat([to_usd, from_usd]).group_by("cur").agg(pl.col("usd_per").median()).sort("cur")
    return {USD: 1.0, **{c: float(r) for c, r in med.iter_rows()}}


def category_vocab(df: pl.DataFrame, train_last_day: int) -> dict[str, list[str]]:
    tr = df.filter(pl.col("day") <= train_last_day)
    return {c: sorted(tr[c].unique().drop_nulls().to_list()) for c in CAT_COLS}


def baseline_feature_names(weekday: str) -> list[str]:
    names = ["log_amount", *CAT_COLS, "cur_mismatch", "same_bank", "hour", "self_transfer"]
    if weekday == "keep":
        names.append("weekday")
    elif weekday == "weekend":
        names.append("is_weekend")
    return names


def transaction_features(df: pl.DataFrame, rates: dict[str, float], vocab: dict[str, list[str]],
                         weekday: str) -> pl.DataFrame:
    """Return df with the baseline feature columns added. Categories become integer codes
    from the training vocabulary; an unseen category becomes null."""
    if weekday not in ("keep", "weekend", "drop"):
        raise ValueError(f"weekday must be keep/weekend/drop, not {weekday!r}")
    usd_per = pl.col("cur_paid").replace_strict(rates, default=None, return_dtype=pl.Float64)
    wd = pl.col("ts").dt.weekday() - 1  # polars: Monday = 1
    out = df.with_columns(
        (pl.col("amt_paid") * usd_per).alias("amount_usd"),
        (pl.col("amt_paid") * usd_per).log1p().alias("log_amount"),
        *[pl.col(c).replace_strict({v: i for i, v in enumerate(vocab[c])}, default=None,
                                   return_dtype=pl.Int16).alias(c) for c in CAT_COLS],
        (pl.col("cur_paid") != pl.col("cur_recv")).cast(pl.Int8).alias("cur_mismatch"),
        (pl.col("from_bank") == pl.col("to_bank")).cast(pl.Int8).alias("same_bank"),
        pl.col("ts").dt.hour().cast(pl.Int8).alias("hour"),
        ((pl.col("from_bank") == pl.col("to_bank")) & (pl.col("from_acct") == pl.col("to_acct")))
        .cast(pl.Int8).alias("self_transfer"),
    )
    if weekday == "keep":
        out = out.with_columns(wd.cast(pl.Int8).alias("weekday"))
    elif weekday == "weekend":
        out = out.with_columns((wd >= 5).cast(pl.Int8).alias("is_weekend"))
    return out
