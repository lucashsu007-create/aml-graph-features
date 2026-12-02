"""Baseline features. The leakage-critical parts: FX rates and category vocabularies are
learned from the training window only."""

from datetime import datetime

import polars as pl
import pytest

from amlgraph.features_txn import USD, category_vocab, fx_rates, transaction_features


def _rows(rows):
    cols = ["day", "ts", "from_bank", "from_acct", "to_bank", "to_acct",
            "amt_recv", "cur_recv", "amt_paid", "cur_paid", "pay_format"]
    return pl.DataFrame(rows, schema=cols, orient="row")


T = datetime(2022, 9, 1, 14, 30)  # a Thursday
TRAIN = _rows([
    (1, T, 1, "A", 2, "B", 110.0, USD, 100.0, "Euro", "Wire"),       # 1 EUR = 1.10 USD
    (2, T, 2, "B", 1, "A", 100.0, "Euro", 110.0, USD, "Wire"),       # same rate, other direction
    (3, T, 1, "A", 1, "A", 50.0, USD, 50.0, USD, "Reinvestment"),    # self-transfer
])


def test_fx_rates_from_both_directions():
    rates = fx_rates(TRAIN, train_last_day=6)
    assert rates[USD] == 1.0
    assert rates["Euro"] == pytest.approx(1.10)


def test_fx_rates_ignore_rows_after_cutoff():
    later = _rows([(7, T, 1, "A", 2, "B", 999.0, USD, 1.0, "Euro", "Wire")])
    assert fx_rates(pl.concat([TRAIN, later]), train_last_day=6) == fx_rates(TRAIN, train_last_day=6)


def test_vocab_from_train_only_and_unseen_category_is_null():
    vocab = category_vocab(TRAIN, train_last_day=6)
    assert "Bitcoin" not in vocab["pay_format"]
    later = _rows([(9, T, 1, "A", 2, "B", 1.0, USD, 1.0, USD, "Bitcoin")])
    feats = transaction_features(later, fx_rates(TRAIN, 6), vocab, weekday="keep")
    assert feats["pay_format"].to_list() == [None]


def test_transaction_features_values():
    feats = transaction_features(TRAIN, fx_rates(TRAIN, 6), category_vocab(TRAIN, 6), weekday="keep")
    assert feats["cur_mismatch"].to_list() == [1, 1, 0]
    assert feats["same_bank"].to_list() == [0, 0, 1]
    assert feats["self_transfer"].to_list() == [0, 0, 1]
    assert feats["hour"].to_list() == [14, 14, 14]
    assert feats["weekday"].to_list() == [3, 3, 3]  # Monday = 0
    # 100 EUR paid = 110 USD; 110 USD paid = 110 USD
    assert feats["log_amount"][0] == pytest.approx(feats["log_amount"][1])


@pytest.mark.parametrize("mode, present, absent", [
    ("keep", "weekday", "is_weekend"), ("weekend", "is_weekend", "weekday"), ("drop", None, "weekday")])
def test_weekday_modes(mode, present, absent):
    feats = transaction_features(TRAIN, fx_rates(TRAIN, 6), category_vocab(TRAIN, 6), weekday=mode)
    if present:
        assert present in feats.columns
    assert absent not in feats.columns
