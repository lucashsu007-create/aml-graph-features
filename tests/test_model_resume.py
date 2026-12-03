"""A stopped search resumes from its checkpoint and gives the same chosen model."""

import json

import numpy as np
import polars as pl

from amlgraph.model import search


def _toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(2 * x1 - 3)))).astype(np.int8)
    split = np.where(np.arange(n) < 2000, "train", "val")
    return pl.DataFrame({"x1": x1, "x2": x2, "is_laundering": y, "split": split,
                         "fit": split == "train"})


CFG = {"seed": 7, "model": {"n_configs": 3, "max_rounds": 60, "early_stopping_rounds": 10, "num_threads": 2}}


def test_resume_skips_done_configs_and_reproduces_best(tmp_path):
    df, ck = _toy(), tmp_path / "ckpt.jsonl"
    best_a, log_a = search(df, CFG, ["x1", "x2"], "baseline", ckpt=ck, log=lambda s: None)
    assert len(ck.read_text().splitlines()) == 3

    msgs = []
    best_b, log_b = search(df, CFG, ["x1", "x2"], "baseline", ckpt=ck, log=msgs.append)
    assert all("(checkpoint)" in m for m in msgs[:3])       # no config was fit again
    assert any("reproduces the checkpoint" in m for m in msgs)
    assert log_a["val_ap"].to_list() == log_b["val_ap"].to_list()
    x = df.select(pl.col(["x1", "x2"]).cast(pl.Float32)).to_numpy()
    assert np.allclose(best_a.predict(x, num_iteration=best_a.best_iteration),
                       best_b.predict(x, num_iteration=best_b.best_iteration))


def test_resume_refuses_a_checkpoint_it_cannot_reproduce(tmp_path):
    df, ck = _toy(), tmp_path / "ckpt.jsonl"
    search(df, CFG, ["x1", "x2"], "baseline", ckpt=ck, log=lambda s: None)
    rows = [json.loads(line) for line in ck.read_text().splitlines()]
    best = max(rows, key=lambda r: (r["val_ap"], -r["config"]))
    best["val_ap"] += 0.01  # a record that does not match what the code produces
    ck.write_text("".join(json.dumps(r) + "\n" for r in rows))
    try:
        search(df, CFG, ["x1", "x2"], "baseline", ckpt=ck, log=lambda s: None)
    except RuntimeError as e:
        assert "refit of config" in str(e)
    else:
        raise AssertionError("a non-reproducible checkpoint was accepted")
