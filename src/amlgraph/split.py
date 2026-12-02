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
