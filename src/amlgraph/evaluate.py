"""Metrics and the paired bootstrap.

PR-AUC is average precision (step-wise, as in scikit-learn), not the trapezoid area,
which is optimistic for PR curves. Recall at budget = share of all positives that fall in
the top `budget` share of rows by score.

The bootstrap is written with row weights (how many times each row is drawn), so one sort
per arm serves all resamples. Transaction resampling and cluster resampling (all rows of a
sender account move together, D-09) only differ in how the weights are drawn.
"""

from __future__ import annotations

import math

import numpy as np


def budget_rows(budget: float, n: float) -> int:
    """Alert budget in rows: ceil(budget * n), robust to float error (0.3 * 10 -> 3)."""
    return math.ceil(budget * n - 1e-9)


class SortedScores:
    """Scores sorted once (descending), with tie groups, for fast weighted metrics."""

    def __init__(self, scores: np.ndarray, y: np.ndarray):
        order = np.argsort(-scores, kind="stable")
        self.order = order
        self.y = y[order].astype(np.float64)
        s = scores[order]
        # last index of each group of equal scores
        self.group_end = np.flatnonzero(np.r_[s[1:] != s[:-1], True])

    def ap(self, w: np.ndarray | None = None) -> float:
        w = np.ones_like(self.y) if w is None else w[self.order].astype(np.float64)
        tp = np.cumsum(w * self.y)[self.group_end]
        n = np.cumsum(w)[self.group_end]
        total_pos = tp[-1]
        if total_pos == 0:
            return float("nan")
        # groups with zero weight (not drawn) add no recall, so their precision is irrelevant
        precision = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        recall_step = np.diff(np.r_[0.0, tp]) / total_pos
        return float(np.sum(recall_step * precision))

    def recall_at(self, budget: float, w: np.ndarray | None = None) -> float:
        """A tie group that straddles the budget edge gets credit in proportion to the
        share of its weight inside the budget (the expected value over random tie-breaks)."""
        w = np.ones_like(self.y) if w is None else w[self.order].astype(np.float64)
        gw = np.r_[0.0, np.cumsum(w)[self.group_end]]
        gtp = np.r_[0.0, np.cumsum(w * self.y)[self.group_end]]
        if gtp[-1] == 0:
            return float("nan")
        k = budget_rows(budget, gw[-1])
        g = int(np.searchsorted(gw, k, side="right"))  # first group end beyond the budget
        if g >= len(gw):
            return 1.0
        frac = (k - gw[g - 1]) / (gw[g] - gw[g - 1])
        inside = gtp[g - 1] + frac * (gtp[g] - gtp[g - 1])
        return float(inside / gtp[-1])


def transaction_weights(rng: np.random.Generator, n: int) -> np.ndarray:
    return np.bincount(rng.integers(0, n, n), minlength=n)


def cluster_weights(rng: np.random.Generator, cluster: np.ndarray) -> np.ndarray:
    """cluster: integer cluster id per row, 0..C-1. Draw C clusters with replacement."""
    c = int(cluster.max()) + 1
    draws = np.bincount(rng.integers(0, c, c), minlength=c)
    return draws[cluster]


def paired_bootstrap(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray, budget: float,
                     n_boot: int, seed: int, cluster: np.ndarray | None = None) -> dict:
    """Bootstrap the metrics of both arms on the SAME resamples; CI of (b - a)."""
    a, b = SortedScores(score_a, y), SortedScores(score_b, y)
    rng = np.random.default_rng(seed)
    res = {k: np.empty(n_boot) for k in ("ap_a", "ap_b", "rec_a", "rec_b")}
    for i in range(n_boot):
        w = transaction_weights(rng, len(y)) if cluster is None else cluster_weights(rng, cluster)
        res["ap_a"][i], res["ap_b"][i] = a.ap(w), b.ap(w)
        res["rec_a"][i], res["rec_b"][i] = a.recall_at(budget, w), b.recall_at(budget, w)
    point = {"ap_a": a.ap(), "ap_b": b.ap(), "rec_a": a.recall_at(budget), "rec_b": b.recall_at(budget)}

    def ci(x):
        return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]

    out = {}
    for m in ("ap", "rec"):
        d = res[f"{m}_b"] - res[f"{m}_a"]
        out[m] = {"a": point[f"{m}_a"], "b": point[f"{m}_b"], "diff": point[f"{m}_b"] - point[f"{m}_a"],
                  "a_ci": ci(res[f"{m}_a"]), "b_ci": ci(res[f"{m}_b"]), "diff_ci": ci(d),
                  "p_diff_le_0": float(np.mean(d <= 0))}
    return out
