"""Pipeline entry point: `python run.py <stage>` or `python run.py all`.

Stages read config.yaml, cache intermediate parquet under data/interim/, and write
results/ and figures/.
"""

from __future__ import annotations

import argparse
import sys
import time

from amlgraph.config import load_config


def stage_data(cfg: dict) -> None:
    from amlgraph.data import download, load_transactions
    from amlgraph.profile import profile

    download(cfg)
    load_transactions(cfg)
    print(profile(cfg))


def stage_features(cfg: dict) -> None:
    import polars as pl

    from amlgraph.features import build_features, summary

    df = build_features(cfg)
    with pl.Config(tbl_cols=-1, tbl_width_chars=200):
        print(summary(df))


TRAIN_SECTIONS = ("split", "features", "graph", "model")


def train_paths(cfg: dict) -> dict:
    """Every artefact of the train stage carries the same cache key, so eval and leakage can
    never mix the predictions of one config with the search log of another."""
    from amlgraph.config import stage_path

    preds = stage_path(cfg, "preds", *TRAIN_SECTIONS)
    key = preds.stem.split("-", 1)[1]
    return {"preds": preds, "key": key,
            "search_log": preds.with_name(f"search_log-{key}.csv"),
            "ckpt": preds.with_name(f"search_ckpt-{key}.jsonl"),
            "model": {arm: preds.with_name(f"model-{arm}-{key}.txt") for arm in ("baseline", "graph")}}


def stage_train(cfg: dict) -> None:
    import shutil

    import polars as pl

    from amlgraph.config import cfg_path
    from amlgraph.features import build_features
    from amlgraph.model import arm_features, importance, predict, save_booster, search

    paths = train_paths(cfg)
    out = paths["preds"]
    if out.exists():
        print(f"cached: {out.name}")
        return
    df = build_features(cfg)
    ev = df.filter(pl.col("split").is_in(["val", "test"])).select("txn_id", "split", "is_laundering")
    logs = []
    for arm, cols in arm_features(cfg).items():
        bst, log = search(df, cfg, cols, arm, ckpt=paths["ckpt"], log=lambda s: print(s, flush=True))
        logs.append(log)
        ev = ev.with_columns(pl.Series(f"score_{arm}", predict(bst, df.filter(pl.col("split").is_in(["val", "test"])), cols)))
        save_booster(bst, paths["model"][arm])
        importance(bst).write_csv(cfg_path(cfg, "results") / f"importance_{arm}.csv")
    pl.concat(logs).write_csv(paths["search_log"])
    shutil.copy(paths["search_log"], cfg_path(cfg, "results") / "search_log.csv")  # for display
    ev.write_parquet(out)


def best_configs(cfg: dict) -> dict:
    """Chosen configuration of each arm, read back from the search log."""
    import polars as pl

    log = pl.read_csv(train_paths(cfg)["search_log"])
    keys = ["num_leaves", "learning_rate", "min_child_samples", "feature_fraction", "bagging_fraction", "lambda_l2"]
    out = {}
    for arm in ("baseline", "graph"):
        row = log.filter(pl.col("arm") == arm).sort(["val_ap", "config"], descending=[True, False]).row(0, named=True)
        out[arm] = {k: row[k] for k in keys} | {"config": row["config"], "val_ap": row["val_ap"]}
    return out


def stage_eval(cfg: dict) -> None:
    import numpy as np
    import polars as pl

    from amlgraph.config import cfg_path
    from amlgraph.evaluate import SortedScores, budget_rows, paired_bootstrap
    from amlgraph.features import build_features
    from amlgraph.model import arm_features, dump_json, fit_one, predict
    from amlgraph.plots import pr_curves, recall_bars

    res_dir, fig_dir = cfg_path(cfg, "results"), cfg_path(cfg, "figures")
    budget, n_boot, seed = cfg["eval"]["alert_budget"], cfg["eval"]["n_bootstrap"], cfg["seed"]
    preds_path = train_paths(cfg)["preds"]
    preds = pl.read_parquet(preds_path)
    df = build_features(cfg)
    test = preds.filter(pl.col("split") == "test").join(
        df.select("txn_id", "from_bank", "from_acct"), on="txn_id").sort("txn_id")
    y = test["is_laundering"].to_numpy()
    sb, sg = test["score_baseline"].to_numpy(), test["score_graph"].to_numpy()
    sender = test.select(pl.struct("from_bank", "from_acct").rank("dense").cast(pl.Int64) - 1).to_series().to_numpy()

    print("bootstrap (transactions)...", flush=True)
    boot_txn = paired_bootstrap(y, sb, sg, budget, n_boot, seed)
    print("bootstrap (sender clusters)...", flush=True)
    boot_clu = paired_bootstrap(y, sb, sg, budget, n_boot, seed, cluster=sender)

    print("seed refits...", flush=True)
    chosen = best_configs(cfg)
    cols = arm_features(cfg)
    fit_rows, val_rows = df.filter(pl.col("fit")), df.filter(pl.col("split") == "val")
    test_rows = df.filter(pl.col("split") == "test").sort("txn_id")
    seeds = [seed + i for i in range(cfg["model"]["n_seeds"])]
    seed_rows = []
    for arm in ("baseline", "graph"):
        params = {k: v for k, v in chosen[arm].items() if k not in ("config", "val_ap")}
        for s in seeds:
            score = (sb if arm == "baseline" else sg) if s == seed else \
                predict(fit_one(fit_rows, val_rows, cols[arm], params, cfg, s), test_rows, cols[arm])
            ss = SortedScores(score, y)
            seed_rows.append({"arm": arm, "seed": s, "test_ap": ss.ap(), "test_recall": ss.recall_at(budget)})
    seeds_df = pl.DataFrame(seed_rows)
    seeds_df.write_csv(res_dir / "seeds.csv")
    gaps = seeds_df.pivot(on="arm", index="seed", values=["test_ap", "test_recall"])
    gaps = gaps.with_columns((pl.col("test_ap_graph") - pl.col("test_ap_baseline")).alias("ap_gap"),
                             (pl.col("test_recall_graph") - pl.col("test_recall_baseline")).alias("recall_gap"))

    metrics = {"test_rows": int(len(y)), "test_positives": int(y.sum()), "alert_budget": budget,
               "alerts": budget_rows(budget, len(y)), "n_bootstrap": n_boot,
               "bootstrap_transactions": boot_txn, "bootstrap_sender_clusters": boot_clu,
               "chosen_configs": chosen, "seed_gaps": gaps.to_dicts(), "preds_file": preds_path.name}
    dump_json(metrics, res_dir / "metrics.json")
    (res_dir / "results.md").write_text(results_table(metrics))
    # figures
    budget_points = {}
    for arm, s in (("baseline", sb), ("graph", sg)):
        k = budget_rows(budget, len(s))
        top = np.argsort(-s, kind="stable")[:k]
        budget_points[arm] = (y[top].sum() / y.sum(), y[top].mean())
    pr_curves(y, {"baseline": sb, "graph": sg}, budget_points,
              {"baseline": boot_txn["ap"]["a"], "graph": boot_txn["ap"]["b"]}, fig_dir / "pr_curves.png")
    recall_bars(boot_txn, boot_clu, budget, fig_dir / "recall_at_budget.png")

    print(results_table(metrics))


def _ci(c) -> str:
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def results_table(m: dict) -> str:
    t, c = m["bootstrap_transactions"], m["bootstrap_sender_clusters"]
    lines = [
        f"Test = days 9–10: {m['test_rows']:,} transactions, {m['test_positives']:,} laundering. "
        f"Alert budget = top {m['alert_budget']:.1%} = {m['alerts']:,} alerts. "
        f"95% CIs from {m['n_bootstrap']:,} paired bootstrap resamples.",
        "",
        "| Metric | Transaction features | + Graph features | Difference (graph − baseline) | CI of difference: transactions | CI of difference: sender accounts |",
        "|---|---|---|---|---|---|",
    ]
    for key, name in (("ap", "PR-AUC (average precision)"), ("rec", f"Recall at top {m['alert_budget']:.1%}")):
        lines.append(f"| {name} | {t[key]['a']:.3f} {_ci(t[key]['a_ci'])} | {t[key]['b']:.3f} {_ci(t[key]['b_ci'])} | "
                     f"{t[key]['diff']:+.3f} | {_ci(t[key]['diff_ci'])} | {_ci(c[key]['diff_ci'])} |")
    lines += ["", "Gap per training seed (same chosen configuration, different LightGBM seed):", "",
              "| Seed | PR-AUC gap | Recall gap |", "|---|---|---|"]
    for g in m["seed_gaps"]:
        lines.append(f"| {g['seed']} | {g['ap_gap']:+.3f} | {g['recall_gap']:+.3f} |")
    return "\n".join(lines) + "\n"


def stage_leakage(cfg: dict) -> None:
    import json

    import polars as pl

    from amlgraph.config import cfg_path
    from amlgraph.experiments import (exp_all_days_graph, exp_neighbour, exp_random_split,
                                      neighbour_fit_rows_ap_reference)
    from amlgraph.model import dump_json

    res_dir = cfg_path(cfg, "results")
    chosen = best_configs(cfg)
    metrics = json.loads((res_dir / "metrics.json").read_text())
    paths = train_paths(cfg)
    if metrics.get("preds_file") != paths["preds"].name:
        raise RuntimeError(f"results/metrics.json belongs to {metrics.get('preds_file')}, not "
                           f"{paths['preds'].name}: run `run.py eval` first")
    preds = pl.read_parquet(paths["preds"])
    ref = preds.filter(pl.col("split") == "test").sort("txn_id")["score_graph"].to_numpy()
    log = lambda s: print(s, flush=True)  # noqa: E731

    rows = exp_random_split(cfg, chosen, log)
    rows += exp_all_days_graph(cfg, chosen, ref, log)
    nbr_rows, imps = exp_neighbour(cfg, chosen, ref, log)
    rows += nbr_rows
    ref_fit_ap = neighbour_fit_rows_ap_reference(cfg, paths["model"]["graph"])
    for v, imp in imps.items():
        imp.write_csv(res_dir / f"importance_graph_plus_neighbour_{v}.csv")
    out = {"rows": rows, "time_split": metrics["bootstrap_transactions"], "graph_fit_rows_ap": ref_fit_ap}
    dump_json(out, res_dir / "leakage.json")
    (res_dir / "leakage.md").write_text(leakage_table(out, cfg["eval"]["alert_budget"]))
    print(leakage_table(out, cfg["eval"]["alert_budget"]))


def leakage_table(out: dict, budget: float) -> str:
    t = out["time_split"]
    by = {(r["experiment"], r["arm"]): r for r in out["rows"]}
    f = lambda v, c: f"{v:.3f} {_ci(c)}"  # noqa: E731
    L = ["### 1 · Random split vs time split\n",
         "| Split | Arm | PR-AUC | Recall at top 0.5% |", "|---|---|---|---|",
         f"| time (days 9–10) | transaction features | {f(t['ap']['a'], t['ap']['a_ci'])} | {f(t['rec']['a'], t['rec']['a_ci'])} |",
         f"| time (days 9–10) | + graph features | {f(t['ap']['b'], t['ap']['b_ci'])} | {f(t['rec']['b'], t['rec']['b_ci'])} |"]
    for arm, name in (("baseline", "transaction features"), ("graph", "+ graph features")):
        r = by[("random_split", arm)]
        L.append(f"| random 60/20/20 | {name} | {f(r['ap'], r['ap_ci'])} | {f(r['recall'], r['recall_ci'])} |")
    L += ["", "### 2 · Graph built on all 10 days vs on the training window (point-in-time)\n",
          "| Graph arm | PR-AUC | Recall at top 0.5% | PR-AUC difference vs point-in-time | Recall difference |",
          "|---|---|---|---|---|",
          f"| point-in-time (reported) | {f(t['ap']['b'], t['ap']['b_ci'])} | {f(t['rec']['b'], t['rec']['b_ci'])} | – | – |"]
    r = by[("graph_all_days", "graph")]
    L.append(f"| all 10 days | {f(r['ap'], r['ap_ci'])} | {f(r['recall'], r['recall_ci'])} | "
             f"{r['ap_diff_vs_ref']:+.3f} {_ci(r['ap_diff_ci'])} | {r['recall_diff_vs_ref']:+.3f} {_ci(r['recall_diff_ci'])} |")
    L += ["", "### 3 · Neighbour-label feature\n",
          "| Graph arm | PR-AUC (test) | Recall at top 0.5% (test) | PR-AUC difference vs no feature | PR-AUC on its own fit rows | Rank of the feature by gain (src, dst) |",
          "|---|---|---|---|---|---|",
          f"| no neighbour-label feature | {f(t['ap']['b'], t['ap']['b_ci'])} | {f(t['rec']['b'], t['rec']['b_ci'])} | – | {out['graph_fit_rows_ap']:.3f} | – |"]
    for v in ("naive", "honest"):
        r = by.get((f"neighbour_{v}", "graph"))
        if r:
            L.append(f"| + {v} | {f(r['ap'], r['ap_ci'])} | {f(r['recall'], r['recall_ci'])} | "
                     f"{r['ap_diff_vs_ref']:+.3f} {_ci(r['ap_diff_ci'])} | {r['fit_rows_ap']:.3f} | {r['nbr_importance_ranks']} |")
    return "\n".join(L) + "\n"


def stage_errors(cfg: dict) -> None:
    import polars as pl

    from amlgraph.config import cfg_path
    from amlgraph.data import load_transactions
    from amlgraph.errors import (alert_flags, errors_markdown, pattern_table, repeat_actor_markdown,
                                 repeat_actor_table)
    from amlgraph.features import build_features
    from amlgraph.neighbour import involved_accounts
    from amlgraph.patterns import load_patterns

    budget = cfg["eval"]["alert_budget"]
    preds = pl.read_parquet(train_paths(cfg)["preds"])
    test = preds.filter(pl.col("split") == "test").sort("txn_id")
    test = test.with_columns(
        pl.Series("alert_baseline", alert_flags(test["score_baseline"].to_numpy(), budget)),
        pl.Series("alert_graph", alert_flags(test["score_graph"].to_numpy(), budget)))
    pat = load_patterns(cfg_path(cfg, "raw") / cfg["data"]["patterns_file"])
    table, overlap = pattern_table(test, load_transactions(cfg), pat, cfg["patterns"]["join_key"])
    table.write_csv(cfg_path(cfg, "results") / "errors_by_pattern.csv")
    md = errors_markdown(table, overlap, budget)

    # D-15: repeat actors vs the rest
    df = build_features(cfg)
    train_window = df.filter(pl.col("split") == "train")
    test_keys = test.join(df.select("txn_id", "from_bank", "from_acct", "to_bank", "to_acct"), on="txn_id")
    rep = repeat_actor_table(test_keys, involved_accounts(train_window), budget)
    rep.write_csv(cfg_path(cfg, "results") / "repeat_actors.csv")
    md += "\n### Repeat actors (D-15)\n\n" + repeat_actor_markdown(rep, budget)
    (cfg_path(cfg, "results") / "errors.md").write_text(md)
    print(md)


STAGES = {
    "data": stage_data,
    "features": stage_features,
    "train": stage_train,
    "eval": stage_eval,
    "leakage": stage_leakage,
    "errors": stage_errors,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=[*STAGES, "all"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for name in STAGES if args.stage == "all" else [args.stage]:
        t0 = time.time()
        print(f"== {name}", flush=True)
        STAGES[name](cfg)
        print(f"== {name} done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
