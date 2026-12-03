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


def search(df: pl.DataFrame, cfg: dict, cols: list[str], arm: str, ckpt=None,
           log=print) -> tuple[lgb.Booster, pl.DataFrame]:
    """Random search for one arm. Returns the best booster and the search log.

    ckpt: optional JSON-lines file. Each finished config is appended, and configs already in
    the file are skipped, so a stopped search can resume. If the best config came from the
    file, it is fit again and must reproduce the recorded validation AP and best iteration
    (LightGBM is deterministic here); otherwise the run stops with an error.
    """
    train, val = df.filter(pl.col("fit")), df.filter(pl.col("split") == "val")
    configs = sample_configs(cfg["model"]["n_configs"], cfg["seed"])
    done = {}
    if ckpt is not None and ckpt.exists():
        for line in ckpt.read_text().splitlines():
            r = json.loads(line)
            if r["arm"] == arm:
                done[r["config"]] = r
    rows, boosters = [], {}
    for i, params in enumerate(configs):
        if i in done:
            rows.append(done[i])
            log(f"[{arm}] config {i:2d}: val AP {done[i]['val_ap']:.4f}  (checkpoint)")
            continue
        t0 = time.time()
        bst = fit_one(train, val, cols, params, cfg, cfg["seed"])
        ap = float(bst.best_score["val"]["average_precision"])
        row = {"arm": arm, "config": i, **params, "best_iter": bst.best_iteration,
               "val_ap": ap, "seconds": round(time.time() - t0, 1), "source": "run"}
        rows.append(row)
        boosters[i] = bst
        if ckpt is not None:
            with open(ckpt, "a") as f:
                f.write(json.dumps(row) + "\n")
        log(f"[{arm}] config {i:2d}: val AP {ap:.4f}  iters {bst.best_iteration:4d}  {time.time() - t0:5.0f}s")
    best_i = max(range(len(rows)), key=lambda j: (rows[j]["val_ap"], -rows[j]["config"]))
    if best_i not in boosters:
        bst = fit_one(train, val, cols, configs[best_i], cfg, cfg["seed"])
        ap = float(bst.best_score["val"]["average_precision"])
        rec = rows[best_i]
        if abs(ap - rec["val_ap"]) > 5e-5 or bst.best_iteration != rec["best_iter"]:
            raise RuntimeError(f"[{arm}] refit of config {best_i} gives val AP {ap:.6f} / iter "
                               f"{bst.best_iteration}, checkpoint says {rec['val_ap']} / {rec['best_iter']}")
        log(f"[{arm}] config {best_i:2d} refit reproduces the checkpoint: val AP {ap:.6f}, iters {bst.best_iteration}")
        rows[best_i] = {**rec, "val_ap": ap}
        boosters[best_i] = bst
    return boosters[best_i], pl.DataFrame(rows)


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
