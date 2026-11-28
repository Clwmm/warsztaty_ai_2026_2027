import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from banking77 import confusability
from banking77.confusability import (
    cached_oof, cluster_intents, compare_models, confused_examples, errors_inside, merge_groups, oof_proba,
    pair_scores, plot_pair_scores, top_pairs)

LABELS = ["a", "b", "c"]
DEPT = {"a": "cards", "b": "cards", "c": "transfers"}
Y = np.array([0, 0, 1, 2])
PROBA = np.array([
    [.8, .2, .0],
    [.3, .5, .2],  # a predicted as b
    [.1, .9, .0],
    [.0, .6, .4],  # c predicted as b
])


def sym(n, values):
    """Symmetric n×n matrix with zero diagonal from {(i, j): value}."""
    s = np.zeros((n, n))
    for (i, j), v in values.items():
        s[i, j] = s[j, i] = v
    return s


def test_pair_scores():
    s = pair_scores(PROBA, Y)
    assert np.allclose(s, s.T)
    assert np.all(np.diag(s) == 0)
    # mean P(b | a) = (.2 + .5) / 2 = .35, mean P(a | b) = .1 -> (.35 + .1) / 2
    assert s[0, 1] == pytest.approx(.225)
    assert s[0, 2] == pytest.approx(.05)
    assert s[1, 2] == pytest.approx(.3)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_top_pairs_order_and_k(k):
    table = top_pairs(PROBA, Y, LABELS, DEPT, k=k)
    expected = [("b", "c"), ("a", "b"), ("a", "c")][:k]
    assert list(zip(table["intent_a"], table["intent_b"])) == expected
    assert table["pair_score"].is_monotonic_decreasing


def test_top_pairs_counts():
    table = top_pairs(PROBA, Y, LABELS, DEPT).set_index(["intent_a", "intent_b"])
    assert table.loc[("a", "b"), ["a_to_b", "b_to_a"]].tolist() == [1, 0]
    assert table.loc[("a", "b"), "mixup_rate"] == pytest.approx(1 / 3)  # 1 error among 2 a's + 1 b
    assert table.loc[("b", "c"), ["a_to_b", "b_to_a"]].tolist() == [0, 1]
    assert table.loc[("b", "c"), "mixup_rate"] == pytest.approx(1 / 2)
    assert table["same_department"].to_dict() == {("b", "c"): False, ("a", "b"): True, ("a", "c"): False}


def test_cluster_intents():
    labels = ["A", "B", "C", "D", "E"]
    s = sym(5, {(i, j): .01 for i in range(5) for j in range(i + 1, 5)} | {(0, 1): .5, (2, 3): .4})
    _, groups = cluster_intents(s, labels, min_score=.1)
    assert sorted(sorted(g) for g in groups) == [["A", "B"], ["C", "D"]]
    assert cluster_intents(s, labels, min_score=.9)[1] == []


def test_compare_models():
    scores = {"m1": sym(3, {(0, 1): .3, (0, 2): .1, (1, 2): .02}),
              "m2": sym(3, {(0, 1): .2, (0, 2): .02, (1, 2): .05})}
    table = compare_models(scores, LABELS, DEPT, min_score=.04)
    assert list(zip(table["intent_a"], table["intent_b"])) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert table["mean_score"].tolist() == pytest.approx([.25, .06, .035])
    assert table["confused_by"].tolist() == ["m1, m2", "m1", "m2"]
    assert table["n_confused"].tolist() == [2, 1, 1]
    assert table["candidate"].tolist() == [True, False, False]
    assert table["rank_m1"].tolist() == [1, 2, 3]
    assert table["rank_m2"].tolist() == [1, 3, 2]
    assert compare_models(scores, LABELS, DEPT, min_score=.04, min_models=1)["candidate"].all()


def test_merge_groups():
    labels = ["a", "b", "c", "d", "e"]
    g, groups = merge_groups([("a", "b"), ("b", "c")], labels)
    assert g[0] == g[1] == g[2]
    assert len({g[0], g[3], g[4]}) == 3
    assert groups == [["a", "b", "c"]]
    ids, groups = merge_groups([], labels)
    assert len(set(ids)) == 5 and groups == []


def test_errors_inside():
    group, _ = merge_groups([("a", "b"), ("b", "c")], ["a", "b", "c", "d"])
    y = np.array([0, 1, 2, 3, 0, 1, 3])
    pred = np.array([2, 0, 2, 0, 0, 1, 3])  # errors: a→c (chained), b→a, d→a (outside)
    assert errors_inside(y, pred, group) == (2, 3)


def test_confused_examples():
    y = np.array([0, 0, 0, 1, 1, 2])
    proba = np.array([[.9, .1, 0], [.6, .4, 0], [.7, .3, 0], [.2, .8, 0], [.5, .5, 0], [0, 0, 1]])
    table = confused_examples(proba, y, LABELS, ["t0", "t1", "t2", "t3", "t4", "t5"], "a", "b", k=2)
    assert table["text"].tolist() == ["t1", "t2", "t4", "t3"]
    assert table["true"].tolist() == ["a", "a", "b", "b"]
    assert table["P(other)"].tolist() == [.4, .3, .5, .2]


def test_oof_proba():
    X, y = make_classification(n_samples=150, n_features=6, n_informative=4, n_classes=3, random_state=0)
    proba, tuning = oof_proba(lambda c: LogisticRegression(C=c, max_iter=1000), X, y, [.001, 1, 100], cv=3)
    assert proba.shape == (150, 3)
    assert np.allclose(proba.sum(axis=1), 1)
    assert tuning["chosen"].sum() == 1
    assert tuning.index[tuning["chosen"]][0] == tuning["log_loss"].idxmin()


def test_cached_oof_key_includes_grid(tmp_path, monkeypatch):
    monkeypatch.setattr(confusability, "cached", lambda name, compute: name)
    assert cached_oof("lr", None, None, None, grid=(1, 10), cv=3) == "oof_lr_1-10"


def test_plot_pair_scores_needs_two_models():
    with pytest.raises(ValueError):
        plot_pair_scores(compare_models({"m1": np.zeros((3, 3))}, LABELS, DEPT, .05), ["m1"], .05)
