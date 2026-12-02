"""Parse HI-Small_Patterns.txt and join its transactions to the transaction table.

File format: blocks of
    BEGIN LAUNDERING ATTEMPT - <TYPE>[: free text]
    <csv row with the same 11 fields as the transaction CSV>
    ...
    END LAUNDERING ATTEMPT - <TYPE>
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .data import RAW_SCHEMA, parse_transactions

EXACT_KEY = list(RAW_SCHEMA.keys())  # all 11 columns
LOOSE_KEY = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amt_paid"]


def parse_patterns_raw(path: str | Path) -> pl.DataFrame:
    """All fields as strings, plus attempt_id and pattern type."""
    rows: list[list] = []
    attempt, ptype = -1, None
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith("BEGIN LAUNDERING ATTEMPT"):
                attempt += 1
                rest = line.split(" - ", 1)[1] if " - " in line else "UNKNOWN"
                ptype = rest.split(":")[0].strip()
                continue
            if line.startswith("END LAUNDERING ATTEMPT"):
                ptype = None
                continue
            parts = line.split(",")
            if ptype is None or len(parts) != len(RAW_SCHEMA):
                raise ValueError(f"{path}:{lineno}: unexpected line {line!r}")
            rows.append([attempt, ptype, *parts])
    cols = ["attempt_id", "pattern", *RAW_SCHEMA.keys()]
    return pl.DataFrame(rows, schema=cols, orient="row").with_columns(
        pl.col("attempt_id").cast(pl.Int32)
    )


def load_patterns(path: str | Path) -> pl.DataFrame:
    raw = parse_patterns_raw(path)
    typed = raw.with_columns(
        pl.col("amt_recv").cast(pl.Float64),
        pl.col("amt_paid").cast(pl.Float64),
        pl.col("is_laundering").cast(pl.Int8),
    )
    return parse_transactions(typed)


def match_stats(txn: pl.DataFrame, pat: pl.DataFrame, key: list[str]) -> dict:
    """How well a join key links pattern rows to transaction rows."""
    t = txn.select(list(dict.fromkeys([*key, "txn_id", "is_laundering"])))
    p = pat.select([*key, "attempt_id"])
    j = p.join(t, on=key, how="left")
    per_pattern_row = j.group_by([*key, "attempt_id"]).agg(pl.col("txn_id").drop_nulls().len())
    matched = j.filter(pl.col("txn_id").is_not_null())
    laund_ids = set(txn.filter(pl.col("is_laundering") == 1)["txn_id"].to_list())
    covered = set(matched["txn_id"].to_list())
    return {
        "pattern_rows": p.height,
        "pattern_rows_matched": int((per_pattern_row["txn_id"] > 0).sum()),
        "pattern_rows_multi_match": int((per_pattern_row["txn_id"] > 1).sum()),
        "matched_txn_not_laundering": len(covered - laund_ids),
        "laundering_txn_covered": len(covered & laund_ids),
        "laundering_txn_total": len(laund_ids),
    }
