"""Leakage-critical: the time split.

A row's split must depend only on its calendar day, boundaries are at 00:00, the splits
are disjoint, and every training timestamp is earlier than every validation/test one.
"""

from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from amlgraph.split import add_day, assign_split

SPLIT = {"train_days": [1, 6], "val_days": [7, 8], "test_days": [9, 10]}


def _frame(stamps: list[str]) -> pl.DataFrame:
    return pl.DataFrame({"ts": [datetime.fromisoformat(s) for s in stamps]})


def test_day_one_is_first_calendar_date():
    df = add_day(_frame(["2022-09-01 13:00", "2022-09-01 00:00", "2022-09-02 00:00"]))
    assert df["day"].to_list() == [1, 1, 2]


def test_explicit_start_date():
    df = add_day(_frame(["2022-09-03 10:00"]), start_date=date(2022, 9, 1))
    assert df["day"].to_list() == [3]


def test_midnight_boundaries():
    stamps = ["2022-09-01 00:00", "2022-09-06 23:59", "2022-09-07 00:00",
              "2022-09-08 23:59", "2022-09-09 00:00", "2022-09-10 23:59"]
    df = assign_split(add_day(_frame(stamps)), SPLIT)
    assert df["split"].to_list() == ["train", "train", "val", "val", "test", "test"]


@pytest.mark.parametrize("after_last, expected_rows, expected_tail", [("drop", 2, None), ("test", 4, "test")])
def test_days_after_last_test_day(after_last, expected_rows, expected_tail):
    stamps = ["2022-09-01 08:00", "2022-09-10 08:00", "2022-09-11 08:00", "2022-09-15 08:00"]
    df = assign_split(add_day(_frame(stamps)), SPLIT, after_last=after_last)
    assert df.height == expected_rows
    if expected_tail:
        assert df.filter(pl.col("day") > 10)["split"].unique().to_list() == [expected_tail]


def test_random_timestamps_disjoint_and_ordered():
    rng = np.random.default_rng(0)
    start = datetime(2022, 9, 1)
    minutes = rng.integers(0, 10 * 24 * 60, size=5000)
    df = pl.DataFrame({"ts": [start + timedelta(minutes=int(m)) for m in minutes]})
    df = assign_split(add_day(df), SPLIT)
    assert df.height == 5000  # every row assigned exactly once
    assert set(df["split"].unique()) == {"train", "val", "test"}
    by = {s: df.filter(pl.col("split") == s)["ts"] for s in ("train", "val", "test")}
    assert by["train"].max() < by["val"].min() <= by["val"].max() < by["test"].min()
    assert by["train"].max() < datetime(2022, 9, 7)
    assert by["test"].min() >= datetime(2022, 9, 9)
