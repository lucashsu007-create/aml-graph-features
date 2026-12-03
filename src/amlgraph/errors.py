"""Error analysis by laundering pattern type (D-07 exact join, D-13 both levels).

Alert = a test transaction in the top `budget` share of scores for that arm (hard cut,
ties broken by row order; ties at the cut are rare with continuous scores).
- transaction level: share of the pattern type's test transactions that are alerted
- attempt level: share of attempts (with >= 1 test-day transaction) that have >= 1 alert
Laundering rows in no listed pattern are reported as UNLISTED (transaction level only).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .evaluate import budget_rows
from .patterns import EXACT_KEY, LOOSE_KEY


def alert_flags(scores: np.ndarray, budget: float) -> np.ndarray:
    k = budget_rows(budget, len(scores))
    flag = np.zeros(len(scores), dtype=bool)
    flag[np.argsort(-scores, kind="stable")[:k]] = True
    return flag


def pattern_table(test: pl.DataFrame, txn: pl.DataFrame, pat: pl.DataFrame, join_key: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """test: txn_id, is_laundering, alert_baseline, alert_graph (test rows only).
    txn: the typed transaction table (for the join key columns)."""
    key = EXACT_KEY if join_key == "exact" else LOOSE_KEY
    link = pat.select(*key, "attempt_id", "pattern").join(txn.select(list(dict.fromkeys([*key, "txn_id"]))), on=key)
    pos = test.filter(pl.col("is_laundering") == 1).join(link.select("txn_id", "attempt_id", "pattern"), on="txn_id", how="left") \
        .with_columns(pl.col("pattern").fill_null("UNLISTED"))
    txn_level = pos.group_by("pattern").agg(
        pl.len().alias("test_txns"),
        pl.col("alert_baseline").mean().alias("txn_recall_baseline"),
        pl.col("alert_graph").mean().alias("txn_recall_graph"))
    att = pos.filter(pl.col("attempt_id").is_not_null()).group_by(["pattern", "attempt_id"]).agg(
        pl.col("alert_baseline").any(), pl.col("alert_graph").any())
    att_level = att.group_by("pattern").agg(
        pl.len().alias("test_attempts"),
        pl.col("alert_baseline").mean().alias("attempt_recall_baseline"),
        pl.col("alert_graph").mean().alias("attempt_recall_graph"))
    table = txn_level.join(att_level, on="pattern", how="left").sort("test_txns", descending=True)
    total = pos.select(pl.lit("ALL LAUNDERING").alias("pattern"), pl.len().alias("test_txns"),
                       pl.col("alert_baseline").mean().alias("txn_recall_baseline"),
                       pl.col("alert_graph").mean().alias("txn_recall_graph"))
    table = pl.concat([table, total], how="diagonal")
    overlap = pos.group_by("pattern").agg(
        (pl.col("alert_baseline") & pl.col("alert_graph")).sum().alias("both"),
        (pl.col("alert_baseline") & ~pl.col("alert_graph")).sum().alias("baseline_only"),
        (~pl.col("alert_baseline") & pl.col("alert_graph")).sum().alias("graph_only"),
        (~pl.col("alert_baseline") & ~pl.col("alert_graph")).sum().alias("neither")).sort("pattern")
    return table, overlap


def errors_markdown(table: pl.DataFrame, overlap: pl.DataFrame, budget: float) -> str:
    pct = lambda v: "–" if v is None else f"{v:.0%}"  # noqa: E731
    L = [f"Alert = top {budget:.1%} of test transactions by score. Attempt level counts an attempt as "
         "caught if at least one of its test-day transactions is alerted.", "",
         "| Pattern | Test txns | Txn recall: transaction features | Txn recall: + graph | Test attempts | Attempt recall: transaction features | Attempt recall: + graph |",
         "|---|---|---|---|---|---|---|"]
    for r in table.iter_rows(named=True):
        att = "–" if r.get("test_attempts") is None else str(r["test_attempts"])
        L.append(f"| {r['pattern']} | {r['test_txns']} | {pct(r['txn_recall_baseline'])} | {pct(r['txn_recall_graph'])} | "
                 f"{att} | {pct(r.get('attempt_recall_baseline'))} | {pct(r.get('attempt_recall_graph'))} |")
    L += ["", "Which arm alerts each laundering transaction (counts):", "",
          "| Pattern | Both | Transaction features only | Graph arm only | Neither |", "|---|---|---|---|---|"]
    for r in overlap.iter_rows(named=True):
        L.append(f"| {r['pattern']} | {r['both']} | {r['baseline_only']} | {r['graph_only']} | {r['neither']} |")
    return "\n".join(L) + "\n"


def repeat_actor_table(test: pl.DataFrame, involved: pl.DataFrame, budget: float) -> pl.DataFrame:
    """D-15 diagnostic. Split test rows by whether the sender or the receiver was involved in
    laundering in the training window (labels of days 1-6 group the rows; they are never a
    feature). Recall uses the global alert set (top `budget` of ALL test rows); PR-AUC ranks
    rows within the group.

    test needs: is_laundering, score_*, alert_*, from_bank, from_acct, to_bank, to_acct.
    involved: columns nb, na (accounts), from neighbour.involved_accounts.
    """
    from .evaluate import SortedScores

    inv = involved.select("nb", "na").with_columns(pl.lit(True).alias("flag"))
    t = (test.join(inv.rename({"nb": "from_bank", "na": "from_acct", "flag": "src_known"}), on=["from_bank", "from_acct"], how="left")
         .join(inv.rename({"nb": "to_bank", "na": "to_acct", "flag": "dst_known"}), on=["to_bank", "to_acct"], how="left")
         .with_columns((pl.col("src_known").fill_null(False) | pl.col("dst_known").fill_null(False)).alias("known")))
    rows = []
    for known, name in ((True, "sender or receiver laundered in days 1–6"), (False, "neither endpoint laundered in days 1–6")):
        g = t.filter(pl.col("known") == known)
        y = g["is_laundering"].to_numpy()
        pos = g.filter(pl.col("is_laundering") == 1)
        row = {"group": name, "rows": g.height, "laundering": int(y.sum()),
               "share_of_test_laundering": int(y.sum()) / max(int(t["is_laundering"].sum()), 1)}
        for arm in ("baseline", "graph"):
            row[f"ap_{arm}"] = SortedScores(g[f"score_{arm}"].to_numpy(), y).ap() if y.sum() else None
            row[f"recall_{arm}"] = float(pos[f"alert_{arm}"].mean()) if pos.height else None
        rows.append(row)
    return pl.DataFrame(rows)


def repeat_actor_markdown(table: pl.DataFrame, budget: float) -> str:
    f = lambda v, p=False: "–" if v is None else (f"{v:.0%}" if p else f"{v:.3f}")  # noqa: E731
    L = ["Rows grouped by whether the sender or the receiver sent or received laundering in the training "
         f"window (days 1–6). Recall = share of the group's laundering inside the global top {budget:.1%} alert "
         "set; PR-AUC ranks rows within the group.", "",
         "| Group | Rows | Laundering (share of test laundering) | PR-AUC: transaction features | PR-AUC: + graph | Recall: transaction features | Recall: + graph |",
         "|---|---|---|---|---|---|---|"]
    for r in table.iter_rows(named=True):
        L.append(f"| {r['group']} | {r['rows']:,} | {r['laundering']} ({r['share_of_test_laundering']:.0%}) | "
                 f"{f(r['ap_baseline'])} | {f(r['ap_graph'])} | {f(r['recall_baseline'], True)} | {f(r['recall_graph'], True)} |")
    return "\n".join(L) + "\n"
