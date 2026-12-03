import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from amlgraph.evaluate import SortedScores, cluster_weights, paired_bootstrap


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ap_matches_sklearn_with_ties(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(5000) < 0.02).astype(int)
    s = np.round(rng.random(5000) + y * 0.3, 2)  # rounding creates many ties
    assert SortedScores(s, y).ap() == pytest.approx(average_precision_score(y, s))


def test_weighted_ap_equals_ap_on_repeated_rows():
    rng = np.random.default_rng(3)
    y = (rng.random(2000) < 0.05).astype(int)
    s = rng.random(2000) + y * 0.2
    w = rng.integers(0, 4, 2000)
    expected = average_precision_score(np.repeat(y, w), np.repeat(s, w))
    assert SortedScores(s, y).ap(w) == pytest.approx(expected)


def test_recall_at_budget_simple():
    s = np.arange(10, dtype=float)[::-1]          # row 0 has the top score
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    assert SortedScores(s, y).recall_at(0.2) == pytest.approx(1 / 3)  # top 2 rows: one positive
    assert SortedScores(s, y).recall_at(0.3) == pytest.approx(2 / 3)


def test_recall_at_budget_tie_at_edge_gets_proportional_credit():
    s = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1])
    y = np.array([0, 1, 0, 0, 0, 0])
    # budget = 3 rows: the top row + 2 of the 4 tied rows -> half of the tied positive
    assert SortedScores(s, y).recall_at(0.5) == pytest.approx(0.5)


def test_identical_arms_have_zero_difference():
    rng = np.random.default_rng(4)
    y = (rng.random(3000) < 0.03).astype(int)
    s = rng.random(3000) + y * 0.2
    out = paired_bootstrap(y, s, s.copy(), budget=0.05, n_boot=50, seed=0)
    assert out["ap"]["diff_ci"] == [0.0, 0.0] and out["rec"]["diff_ci"] == [0.0, 0.0]


def test_better_arm_has_positive_difference():
    rng = np.random.default_rng(5)
    y = (rng.random(20000) < 0.02).astype(int)
    weak = rng.random(20000) + y * 0.1
    strong = rng.random(20000) + y * 1.0
    out = paired_bootstrap(y, weak, strong, budget=0.05, n_boot=100, seed=0)
    assert out["ap"]["diff_ci"][0] > 0 and out["rec"]["diff_ci"][0] > 0


def test_cluster_weights_move_whole_clusters():
    cluster = np.array([0, 0, 1, 1, 1, 2])
    w = cluster_weights(np.random.default_rng(0), cluster)
    assert w[0] == w[1] and w[2] == w[3] == w[4]


def test_weighted_ap_when_top_rows_are_not_drawn():
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    y = np.array([1, 0, 1, 0, 1])
    w = np.array([0, 2, 1, 1, 1])  # the top row is not in this resample
    expected = average_precision_score(np.repeat(y, w), np.repeat(s, w))
    assert SortedScores(s, y).ap(w) == pytest.approx(expected)


def test_budget_rows_is_float_safe():
    from amlgraph.evaluate import budget_rows
    assert budget_rows(0.3, 10) == 3          # 0.3 * 10 = 3.0000000000000004 in floats
    assert budget_rows(0.005, 862_792) == 4314
