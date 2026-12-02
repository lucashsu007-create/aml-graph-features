"""Build the feature table: split + baseline features + graph features (cached parquet)."""

from __future__ import annotations

import polars as pl

from .config import stage_path
from .data import load_transactions
from .features_txn import baseline_feature_names, category_vocab, fx_rates, transaction_features
from .graph import graph_feature_names, point_in_time_features
from .split import add_day, assign_split

KEEP = ["txn_id", "day", "split", "fit", "is_laundering", "ts",
        "from_bank", "from_acct", "to_bank", "to_acct", "amount_usd"]


def graph_opts(cfg: dict) -> dict:
    return {k: cfg["graph"][k] for k in ("self_loops", "pagerank_weight", "scale_counts")}


def base_table(cfg: dict) -> pl.DataFrame:
    """Split + baseline features for every kept row (no graph features)."""
    if cfg["features"]["amount_unit"] != "usd":
        raise NotImplementedError("only amount_unit: usd is implemented (D-02)")
    s = cfg["split"]
    txn = assign_split(add_day(load_transactions(cfg)), s, after_last=s["after_last"])
    train_last = s["train_days"][1]
    rates = fx_rates(txn, train_last)
    missing = sorted(set(txn["cur_paid"].unique()) - rates.keys())
    if missing:
        print(f"warning: no train-window USD rate for {missing}; their amount_usd is null")
    txn = transaction_features(txn, rates, category_vocab(txn, train_last), cfg["features"]["weekday"])
    return txn.with_columns(
        ((pl.col("split") == "train") & (pl.col("day") >= s["fit_first_day"])).alias("fit"))


def build_features(cfg: dict, graph_mode: str | None = None) -> pl.DataFrame:
    mode = graph_mode or cfg["graph"]["mode"]
    out = stage_path(cfg, f"features-{mode}", "split", "features", "graph")
    if out.exists():
        return pl.read_parquet(out)
    txn = base_table(cfg)
    txn = point_in_time_features(txn, graph_opts(cfg), cfg["split"]["train_days"][1], mode=mode)
    cols = list(dict.fromkeys([*KEEP, *baseline_feature_names(cfg["features"]["weekday"]),
                               *graph_feature_names()]))
    txn = txn.select(cols)
    txn.write_parquet(out)
    return txn


def summary(df: pl.DataFrame) -> pl.DataFrame:
    return (df.group_by("split").agg(
        pl.len().alias("rows"), pl.col("is_laundering").sum().alias("laundering"),
        pl.col("fit").sum().alias("fit_rows"),
        (pl.col("fit") & (pl.col("is_laundering") == 1)).sum().alias("fit_laundering"),
        pl.col("src_unseen").mean().alias("src_unseen"), pl.col("dst_unseen").mean().alias("dst_unseen"),
        pl.col("day").min().alias("first_day"), pl.col("day").max().alias("last_day"))
        .sort("first_day"))
