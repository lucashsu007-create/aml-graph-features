import numpy as np
import polars as pl
import pytest

from amlgraph.errors import alert_flags, pattern_table, repeat_actor_table


def test_alert_flags_take_top_share():
    s = np.array([0.1, 0.9, 0.5, 0.7, 0.3, 0.2, 0.8, 0.4, 0.6, 0.0])
    assert alert_flags(s, 0.2).tolist() == [False, True, False, False, False, False, True, False, False, False]


def test_repeat_actor_groups_and_global_recall():
    test = pl.DataFrame({
        "from_bank": [1, 1, 1, 1], "from_acct": ["bad", "x", "y", "z"],
        "to_bank": [1, 1, 1, 1], "to_acct": ["q", "bad", "w", "v"],
        "is_laundering": [1, 1, 1, 0],
        "score_baseline": [0.9, 0.1, 0.8, 0.2], "score_graph": [0.9, 0.8, 0.1, 0.2],
        "alert_baseline": [True, False, True, False], "alert_graph": [True, True, False, False],
    })
    involved = pl.DataFrame({"nb": [1], "na": ["bad"]})
    t = {r["group"].split()[0]: r for r in repeat_actor_table(test, involved, 0.5).iter_rows(named=True)}
    assert t["sender"]["rows"] == 2 and t["sender"]["laundering"] == 2   # rows 0 and 1 touch "bad"
    assert t["sender"]["recall_baseline"] == pytest.approx(0.5) and t["sender"]["recall_graph"] == pytest.approx(1.0)
    assert t["neither"]["rows"] == 2 and t["neither"]["recall_baseline"] == pytest.approx(1.0)


def test_pattern_table_marks_unlisted_and_attempts():
    key = {"ts": [1, 2, 3], "from_bank": [1, 1, 1], "from_acct": ["a", "b", "c"], "to_bank": [1, 1, 1],
           "to_acct": ["b", "c", "d"], "amt_recv": [1.0, 2.0, 3.0], "cur_recv": ["E"] * 3, "amt_paid": [1.0, 2.0, 3.0],
           "cur_paid": ["E"] * 3, "pay_format": ["ACH"] * 3, "is_laundering": [1, 1, 1]}
    txn = pl.DataFrame({**key, "txn_id": [10, 11, 12]})
    pat = pl.DataFrame({k: v[:2] for k, v in key.items()} | {"attempt_id": [0, 0], "pattern": ["FAN-OUT", "FAN-OUT"]})
    test = pl.DataFrame({"txn_id": [10, 11, 12], "is_laundering": [1, 1, 1],
                         "alert_baseline": [True, False, False], "alert_graph": [False, False, True]})
    table, _ = pattern_table(test, txn, pat, "exact")
    rows = {r["pattern"]: r for r in table.iter_rows(named=True)}
    assert rows["FAN-OUT"]["test_txns"] == 2 and rows["FAN-OUT"]["attempt_recall_baseline"] == 1.0
    assert rows["FAN-OUT"]["attempt_recall_graph"] == 0.0
    assert rows["UNLISTED"]["test_txns"] == 1 and rows["UNLISTED"]["txn_recall_graph"] == 1.0
