"""LightGBM for both arms with the same random-search budget (D-04).

The 20 configurations are sampled once from the config seed, so both arms see exactly the
same configurations. Each fit uses the `fit` rows, early-stops on validation PR-AUC, and
the configuration with the best validation PR-AUC wins. No refit on train + validation.
"""

from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import polars as pl

from .features_txn import CAT_COLS, baseline_feature_names
from .graph import graph_feature_names


def arm_features(cfg: dict) -> dict[str, list[str]]:
    base = baseline_feature_names(cfg["features"]["weekday"])
    return {"baseline": base, "graph": [*base, *graph_feature_names()]}


def sample_configs(n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append({
            "num_leaves": int(rng.choice([15, 31, 63, 127])),
            "learning_rate": float(np.exp(rng.uniform(np.log(0.03), np.log(0.2)))),
            "min_child_samples": int(rng.choice([20, 50, 100, 200, 500])),
            "feature_fraction": float(rng.uniform(0.5, 1.0)),
            "bagging_fraction": float(rng.uniform(0.5, 1.0)),
            "lambda_l2": float(np.exp(rng.uniform(np.log(1e-3), np.log(10.0)))),
        })
    return out


def base_params(seed: int, num_threads: int) -> dict:
    return {"objective": "binary", "metric": "average_precision", "verbosity": -1,
            "seed": seed, "deterministic": True, "force_col_wise": True,
            "num_threads": num_threads, "bagging_freq": 1}


def matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return df.select(pl.col(cols).cast(pl.Float32)).to_numpy()


def fit_one(train: pl.DataFrame, val: pl.DataFrame, cols: list[str], params: dict,
            cfg: dict, seed: int) -> lgb.Booster:
    cats = [c for c in CAT_COLS if c in cols]
    dtr = lgb.Dataset(matrix(train, cols), train["is_laundering"].to_numpy(), feature_name=cols,
                      categorical_feature=cats, free_raw_data=True)
    dva = lgb.Dataset(matrix(val, cols), val["is_laundering"].to_numpy(), reference=dtr)
    m = cfg["model"]
    return lgb.train({**base_params(seed, m["num_threads"]), **params}, dtr, num_boost_round=m["max_rounds"],
                     valid_sets=[dva], valid_names=["val"],
                     callbacks=[lgb.early_stopping(m["early_stopping_rounds"], verbose=False)])


def search(df: pl.DataFrame, cfg: dict, cols: list[str], arm: str, log=print) -> tuple[lgb.Booster, pl.DataFrame]:
    """Random search for one arm. Returns the best booster and the search log."""
    train, val = df.filter(pl.col("fit")), df.filter(pl.col("split") == "val")
    rows, best, best_ap = [], None, -1.0
    for i, params in enumerate(sample_configs(cfg["model"]["n_configs"], cfg["seed"])):
        t0 = time.time()
        bst = fit_one(train, val, cols, params, cfg, cfg["seed"])
        ap = float(bst.best_score["val"]["average_precision"])
        rows.append({"arm": arm, "config": i, **params, "best_iter": bst.best_iteration,
                     "val_ap": ap, "seconds": round(time.time() - t0, 1)})
        log(f"[{arm}] config {i:2d}: val AP {ap:.4f}  iters {bst.best_iteration:4d}  {time.time() - t0:5.0f}s")
        if ap > best_ap:
            best, best_ap = bst, ap
    return best, pl.DataFrame(rows)


def predict(bst: lgb.Booster, df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return bst.predict(matrix(df, cols), num_iteration=bst.best_iteration)


def save_booster(bst: lgb.Booster, path) -> None:
    bst.save_model(str(path), num_iteration=bst.best_iteration)


def importance(bst: lgb.Booster) -> pl.DataFrame:
    return pl.DataFrame({"feature": bst.feature_name(),
                         "gain": bst.feature_importance("gain")}).sort(["gain", "feature"], descending=[True, False])


def dump_json(obj, path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
