"""Calendar-day index and train/validation/test split.

Day 1 is the first calendar date in the data. Boundaries are at 00:00, so a transaction
at 23:59 on day 6 is train and one at 00:00 on day 7 is validation.
"""

from __future__ import annotations

from datetime import date

import polars as pl


def add_day(df: pl.DataFrame, start_date: date | None = None) -> pl.DataFrame:
    d = pl.col("ts").dt.date()
    start = start_date or df.select(d.min()).item()
    return df.with_columns(((d - pl.lit(start)).dt.total_days() + 1).cast(pl.Int16).alias("day"))


def assign_split(df: pl.DataFrame, split_cfg: dict, after_last: str = "drop") -> pl.DataFrame:
    """Add a `split` column from the `day` column only.

    after_last: what to do with days after the last test day (D-05):
      "drop" removes them, "test" adds them to the test split.
    """
    if after_last not in ("drop", "test"):
        raise ValueError(f"after_last must be 'drop' or 'test', not {after_last!r}")
    (tr0, tr1), (va0, va1), (te0, te1) = (split_cfg[k] for k in ("train_days", "val_days", "test_days"))
    if not (tr0 <= tr1 < va0 <= va1 < te0 <= te1):
        raise ValueError(f"split days must be ordered and disjoint: {split_cfg}")
    last = None if after_last == "test" else te1
    day = pl.col("day")
    split = (
        pl.when(day.is_between(tr0, tr1)).then(pl.lit("train"))
        .when(day.is_between(va0, va1)).then(pl.lit("val"))
        .when((day >= te0) & (day <= last) if last is not None else (day >= te0)).then(pl.lit("test"))
        .otherwise(None)
    )
    return df.with_columns(split.alias("split")).filter(pl.col("split").is_not_null())
