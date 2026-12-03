"""The three leakage experiments. Each reuses the configuration that the arm chose in the
main search, so the only thing that changes is the leak."""

from __future__ import annotations

import numpy as np
import polars as pl

from .evaluate import SortedScores, paired_bootstrap
from .features import base_table, build_features, graph_opts
from .graph import account_features, attach, graph_feature_names
from .model import arm_features, fit_one, importance, predict
from .neighbour import NBR_COLS, neighbour_feature


def _metrics(y, s, budget) -> dict:
    ss = SortedScores(s, y)
    return {"ap": ss.ap(), "recall": ss.recall_at(budget)}


def _ci_one(y, s, budget, n_boot, seed) -> dict:
    """Per-arm CI (unpaired), used where the test sets differ (random vs time split)."""
    b = paired_bootstrap(y, s, s, budget, n_boot, seed)
    return {"ap_ci": b["ap"]["a_ci"], "recall_ci": b["rec"]["a_ci"]}


def exp_random_split(cfg: dict, chosen: dict, log=print) -> list[dict]:
    """Exp 1: random 60/20/20 split of days 1-10 vs the time split. Graph features come
    from the random training rows (all days); every row sees that one graph."""
    budget, seed, n_boot = cfg["eval"]["alert_budget"], cfg["seed"], cfg["eval"]["n_bootstrap"]
    f_tr, f_va, _ = cfg["experiments"]["random_split"]
    df = base_table(cfg)
    u = np.random.default_rng(seed).random(df.height)
    df = df.with_columns(pl.Series("rsplit", np.where(u < f_tr, "train", np.where(u < f_tr + f_va, "val", "test"))))
    tr = df.filter(pl.col("rsplit") == "train")
    edges = tr.select("from_bank", "from_acct", "to_bank", "to_acct", "amount_usd")
    days = int(df["day"].max())
    df = attach(df, account_features(edges, graph_opts(cfg), history_days=days))
    df = df.with_columns((pl.col("rsplit") == "train").alias("fit"), pl.col("rsplit").alias("split"))
    fit, val, test = (df.filter(pl.col("rsplit") == s) for s in ("train", "val", "test"))
    y = test["is_laundering"].to_numpy()
    out = []
    for arm, cols in arm_features(cfg).items():
        params = {k: v for k, v in chosen[arm].items() if k not in ("config", "val_ap")}
        s = predict(fit_one(fit, val, cols, params, cfg, seed), test, cols)
        m = _metrics(y, s, budget) | _ci_one(y, s, budget, n_boot, seed)
        log(f"[exp1 random split] {arm}: AP {m['ap']:.3f} recall {m['recall']:.3f}")
        out.append({"experiment": "random_split", "arm": arm, **m, "test_rows": len(y), "test_pos": int(y.sum())})
    return out


def _graph_arm_scores(df: pl.DataFrame, cols: list[str], params: dict, cfg: dict):
    fit, val = df.filter(pl.col("fit")), df.filter(pl.col("split") == "val")
    test = df.filter(pl.col("split") == "test").sort("txn_id")
    bst = fit_one(fit, val, cols, params, cfg, cfg["seed"])
    return predict(bst, test, cols), test["is_laundering"].to_numpy(), bst


def exp_all_days_graph(cfg: dict, chosen: dict, ref_score: np.ndarray, log=print) -> list[dict]:
    """Exp 2: graph features from all 10 days (incl. validation and test) vs point-in-time."""
    budget, seed, n_boot = cfg["eval"]["alert_budget"], cfg["seed"], cfg["eval"]["n_bootstrap"]
    params = {k: v for k, v in chosen["graph"].items() if k not in ("config", "val_ap")}
    df = build_features(cfg, graph_mode="all_days")
    s, y, _ = _graph_arm_scores(df, arm_features(cfg)["graph"], params, cfg)
    b = paired_bootstrap(y, ref_score, s, budget, n_boot, seed)
    log(f"[exp2 all-days graph] AP {b['ap']['b']:.3f} vs {b['ap']['a']:.3f}")
    return [{"experiment": "graph_all_days", "arm": "graph", "ap": b["ap"]["b"], "recall": b["rec"]["b"],
             "ap_ci": b["ap"]["b_ci"], "recall_ci": b["rec"]["b_ci"],
             "ap_diff_vs_ref": b["ap"]["diff"], "ap_diff_ci": b["ap"]["diff_ci"],
             "recall_diff_vs_ref": b["rec"]["diff"], "recall_diff_ci": b["rec"]["diff_ci"]}]


def exp_neighbour(cfg: dict, chosen: dict, ref_score: np.ndarray, log=print) -> tuple[list[dict], dict]:
    """Exp 3: graph arm + neighbour-label feature (naive / honest) vs graph arm alone."""
    budget, seed, n_boot = cfg["eval"]["alert_budget"], cfg["seed"], cfg["eval"]["n_bootstrap"]
    params = {k: v for k, v in chosen["graph"].items() if k not in ("config", "val_ap")}
    df = build_features(cfg)
    cols = [*arm_features(cfg)["graph"], *NBR_COLS]
    out, imps = [], {}
    for variant in cfg["experiments"]["neighbour_variants"]:
        nb = neighbour_feature(df, variant, cfg["split"]["train_days"][1])
        dv = df.join(nb, on="txn_id")
        s, y, bst = _graph_arm_scores(dv, cols, params, cfg)
        fit = dv.filter(pl.col("fit"))
        in_sample = _metrics(fit["is_laundering"].to_numpy(), predict(bst, fit, cols), budget)
        b = paired_bootstrap(y, ref_score, s, budget, n_boot, seed)
        imp = importance(bst).with_row_index("rank", offset=1)
        imps[variant] = imp
        nbr_rank = [imp.filter(pl.col("feature") == c)["rank"].item() for c in NBR_COLS]  # [src, dst]
        log(f"[exp3 neighbour {variant}] AP {b['ap']['b']:.3f} vs {b['ap']['a']:.3f}; fit-rows AP {in_sample['ap']:.3f}")
        out.append({"experiment": f"neighbour_{variant}", "arm": "graph", "ap": b["ap"]["b"], "recall": b["rec"]["b"],
                    "ap_ci": b["ap"]["b_ci"], "recall_ci": b["rec"]["b_ci"],
                    "ap_diff_vs_ref": b["ap"]["diff"], "ap_diff_ci": b["ap"]["diff_ci"],
                    "recall_diff_vs_ref": b["rec"]["diff"], "recall_diff_ci": b["rec"]["diff_ci"],
                    "fit_rows_ap": in_sample["ap"], "nbr_importance_ranks": nbr_rank})
    return out, imps


def neighbour_fit_rows_ap_reference(cfg: dict, model_file) -> float:
    """In-sample AP of the reported graph-arm model on its fit rows (to compare the leak against)."""
    import lightgbm as lgb

    bst = lgb.Booster(model_file=str(model_file))  # saved at its best iteration
    df = build_features(cfg)
    cols = arm_features(cfg)["graph"]
    assert bst.feature_name() == cols, "saved model does not match the graph-arm features"
    fit = df.filter(pl.col("fit"))
    return _metrics(fit["is_laundering"].to_numpy(), predict(bst, fit, cols), cfg["eval"]["alert_budget"])["ap"]


__all__ = ["exp_random_split", "exp_all_days_graph", "exp_neighbour", "neighbour_fit_rows_ap_reference",
           "graph_feature_names"]
