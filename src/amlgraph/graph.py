"""Graph arm: account-level features from a transaction graph.

Leakage rule: `account_features` uses every edge it is given and nothing else. The cutoff
is applied by the caller (`snapshot_edges`), so a test can prove that edges or labels
after the cutoff cannot change any feature.

Nodes are accounts (bank, account). Edges are transactions (a directed multigraph).
"""

from __future__ import annotations

import igraph as ig
import numpy as np
import polars as pl

KEY = ["bank", "acct"]
GRAPH_FEATURES = ["in_deg", "out_deg", "in_amt", "out_amt", "in_cp", "out_cp",
                  "fan_ratio", "pagerank", "triangles"]
COUNT_FEATURES = ["in_deg", "out_deg", "in_amt", "out_amt", "in_cp", "out_cp", "triangles"]


def snapshot_edges(txn: pl.DataFrame, first_day: int, last_day: int) -> pl.DataFrame:
    """Edges with first_day <= day <= last_day. The only place a cutoff is applied."""
    return txn.filter(pl.col("day").is_between(first_day, last_day)).select(
        "from_bank", "from_acct", "to_bank", "to_acct", "amount_usd")


def account_features(edges: pl.DataFrame, opts: dict, history_days: int) -> pl.DataFrame:
    """One row per account seen in `edges`, with GRAPH_FEATURES.

    opts:
      self_loops: "drop" | "keep"           self-transfers in the graph or not
      pagerank_weight: "none" | "count" | "amount"
      scale_counts: "total" | "per_day"     per_day divides count features by history_days
    """
    if opts["self_loops"] == "drop":
        edges = edges.filter(~((pl.col("from_bank") == pl.col("to_bank"))
                               & (pl.col("from_acct") == pl.col("to_acct"))))
    nodes = (pl.concat([
        edges.select(pl.col("from_bank").alias("bank"), pl.col("from_acct").alias("acct")),
        edges.select(pl.col("to_bank").alias("bank"), pl.col("to_acct").alias("acct")),
    ]).unique().sort(KEY).with_row_index("nid"))
    n = nodes.height
    if n == 0:
        return nodes.drop("nid").with_columns([pl.lit(0.0).alias(f) for f in GRAPH_FEATURES])

    e = (edges
         .join(nodes.rename({"bank": "from_bank", "acct": "from_acct", "nid": "s"}), on=["from_bank", "from_acct"])
         .join(nodes.rename({"bank": "to_bank", "acct": "to_acct", "nid": "t"}), on=["to_bank", "to_acct"])
         .select("s", "t", "amount_usd"))

    out_s = e.group_by("s").agg(pl.len().alias("out_deg"), pl.col("amount_usd").sum().alias("out_amt"),
                                pl.col("t").n_unique().alias("out_cp")).rename({"s": "nid"})
    in_s = e.group_by("t").agg(pl.len().alias("in_deg"), pl.col("amount_usd").sum().alias("in_amt"),
                               pl.col("s").n_unique().alias("in_cp")).rename({"t": "nid"})

    simple = e.group_by(["s", "t"]).agg(pl.len().alias("cnt"), pl.col("amount_usd").sum().alias("amt")).sort(["s", "t"])
    st = simple.select("s", "t").to_numpy()
    g = ig.Graph(n=n, edges=st.tolist(), directed=True)
    weights = {"none": None, "count": simple["cnt"].to_list(),
               "amount": simple["amt"].fill_null(0.0).to_list()}[opts["pagerank_weight"]]
    pr = np.asarray(g.pagerank(weights=weights, directed=True, damping=0.85)) * n  # mean 1

    und = st[st[:, 0] != st[:, 1]]
    gu = ig.Graph(n=n, edges=und.tolist(), directed=False)
    gu.simplify()
    tri_list = np.asarray(gu.list_triangles(), dtype=np.int64).reshape(-1, 3)
    tri = np.bincount(tri_list.ravel(), minlength=n)

    feats = (nodes
             .with_columns(pl.Series("pagerank", pr), pl.Series("triangles", tri.astype(np.float64)))
             .join(out_s, on="nid", how="left").join(in_s, on="nid", how="left")
             .with_columns(pl.col(["in_deg", "out_deg", "in_cp", "out_cp"]).fill_null(0).cast(pl.Float64),
                           pl.col(["in_amt", "out_amt"]).fill_null(0.0)))
    feats = feats.with_columns(
        ((pl.col("out_cp") + 1) / (pl.col("in_cp") + 1)).log().alias("fan_ratio"))
    if opts["scale_counts"] == "per_day":
        feats = feats.with_columns([(pl.col(c) / history_days) for c in COUNT_FEATURES])
    feats = feats.with_columns(pl.col(["in_amt", "out_amt"]).log1p())
    return feats.select(*KEY, *GRAPH_FEATURES)


def attach(rows: pl.DataFrame, feats: pl.DataFrame) -> pl.DataFrame:
    """Join account features to rows as src_* (sender) and dst_* (receiver).
    Accounts not in `feats` get zeros and src_unseen / dst_unseen = 1."""
    out = rows
    for side, (b, a) in (("src", ("from_bank", "from_acct")), ("dst", ("to_bank", "to_acct"))):
        f = feats.rename({"bank": b, "acct": a, **{c: f"{side}_{c}" for c in GRAPH_FEATURES}})
        f = f.with_columns(pl.lit(0, dtype=pl.Int8).alias(f"{side}_unseen"))
        out = out.join(f, on=[b, a], how="left").with_columns(
            pl.col([f"{side}_{c}" for c in GRAPH_FEATURES]).fill_null(0.0),
            pl.col(f"{side}_unseen").fill_null(1))
    return out


def graph_feature_names() -> list[str]:
    return [f"{s}_{c}" for s in ("src", "dst") for c in [*GRAPH_FEATURES, "unseen"]]


def point_in_time_features(txn: pl.DataFrame, opts: dict, train_last_day: int,
                           mode: str = "point_in_time") -> pl.DataFrame:
    """Graph features for every row of txn (which must carry `day` and `amount_usd`).

    mode="point_in_time": a row on day d <= train_last_day uses edges of days 1..d-1;
        every later row uses days 1..train_last_day.
    mode="static": every row uses days 1..train_last_day (used only by experiments).
    mode="all_days": every row uses all days in txn (leakage experiment 2).
    """
    parts = []
    if mode == "point_in_time":
        for d in range(1, train_last_day + 1):
            rows = txn.filter(pl.col("day") == d)
            feats = account_features(snapshot_edges(txn, 1, d - 1), opts, history_days=max(d - 1, 1))
            parts.append(attach(rows, feats))
        later = txn.filter(pl.col("day") > train_last_day)
        feats = account_features(snapshot_edges(txn, 1, train_last_day), opts, history_days=train_last_day)
        parts.append(attach(later, feats))
    elif mode == "static":
        feats = account_features(snapshot_edges(txn, 1, train_last_day), opts, history_days=train_last_day)
        parts.append(attach(txn, feats))
    elif mode == "all_days":
        last = int(txn["day"].max())
        feats = account_features(snapshot_edges(txn, 1, last), opts, history_days=last)
        parts.append(attach(txn, feats))
    else:
        raise ValueError(f"unknown graph mode {mode!r}")
    return pl.concat(parts).sort("txn_id")
