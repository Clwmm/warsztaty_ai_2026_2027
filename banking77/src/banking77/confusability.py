"""Which intents do classifiers confuse? Out-of-fold probabilities, pair scores and comparison across models.

Pair score of intents i and j: s(i, j) = (mean P(j | true i) + mean P(i | true j)) / 2, averaged per class so class
size does not dominate. s = 0.05: averaged over both directions, 5% of an intent's probability goes to the other one.
"""
import pickle
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import cross_val_predict

from .style import GRAY, ORANGE, TEXT

CACHE_DIR = Path(__file__).resolve().parents[2] / "cache"  # banking77/cache


def cached(name, compute):
    """Return compute() and store it in cache/<name>.pkl; later calls load the file.

    The file is not invalidated automatically: delete it after changing anything compute() depends on
    (data, cleaning, model, hyperparameter grid).
    """
    path = CACHE_DIR / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = compute()
    CACHE_DIR.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(result))
    return result


def oof_proba(make_model, X, y, grid, cv):
    """Out-of-fold probabilities for the grid value with the lowest log loss, plus a table of every grid value.

    make_model(value) returns an unfitted classifier with predict_proba. Log loss (not accuracy) picks the value
    because pair scores use the probabilities; check calibration via mean top prob ≈ accuracy.
    """
    probas, rows = {}, []
    for value in grid:
        p = cross_val_predict(make_model(value), X, y, method="predict_proba", cv=cv)
        pred = p.argmax(1)
        probas[value] = p
        rows.append({"value": value, "log loss": log_loss(y, p), "accuracy": accuracy_score(y, pred),
                     "macro-F1": f1_score(y, pred, average="macro"), "mean top prob": p.max(1).mean()})
    tuning = pd.DataFrame(rows).set_index("value")
    best = tuning["log loss"].idxmin()
    tuning["chosen"] = tuning.index == best
    return probas[best], tuning


def pair_scores(proba, y):
    """Symmetric matrix of pair scores with a zero diagonal.

    y holds class indices 0..K-1 matching proba's columns; every class must occur in y.
    """
    soft = np.vstack([proba[y == k].mean(axis=0) for k in range(proba.shape[1])])
    s = (soft + soft.T) / 2
    np.fill_diagonal(s, 0)
    return s


def _pairs(labels, intent2dept):
    """Indices of all intent pairs (i < j) and a table with their names and whether they share a department."""
    i, j = np.triu_indices(len(labels), 1)
    a, b = np.asarray(labels)[i], np.asarray(labels)[j]
    table = pd.DataFrame({"intent_a": a, "intent_b": b})
    table["same department"] = [intent2dept[x] == intent2dept[z] for x, z in zip(a, b)]
    return (i, j), table


def top_pairs(proba, y, labels, intent2dept, k=20):
    """The k pairs with the highest pair score, with hard-prediction counts.

    a→b / b→a count messages whose top prediction was the other intent; mix-up rate is their share of both intents.
    """
    (i, j), table = _pairs(labels, intent2dept)
    hard = confusion_matrix(y, proba.argmax(1), labels=range(len(labels)))
    support = hard.sum(axis=1)
    table.insert(2, "pair score", pair_scores(proba, y)[i, j])
    table.insert(3, "a→b", hard[i, j])
    table.insert(4, "b→a", hard[j, i])
    table.insert(5, "mix-up rate", (hard[i, j] + hard[j, i]) / (support[i] + support[j]))
    return table.nlargest(k, "pair score").reset_index(drop=True)


def cluster_intents(s, labels, min_score):
    """Average-linkage clustering on 1 - pair score s.

    Returns the linkage and the groups (size ≥ 2, largest first) whose average pair score is ≥ min_score;
    single pairs inside a group can score lower.
    """
    d = 1 - s
    np.fill_diagonal(d, 0)  # squareform needs a zero diagonal
    z = linkage(squareform(d), method="average")
    groups = pd.Series(labels).groupby(fcluster(z, 1 - min_score, criterion="distance")).apply(list)
    return z, sorted((g for g in groups if len(g) > 1), key=len, reverse=True)


def plot_dendrogram(z, labels, min_score, title):
    """Horizontal dendrogram; the x axis shows pair score (1 - distance), the dashed line marks min_score."""
    _, ax = plt.subplots(figsize=(10, 14))
    cut = 1 - min_score
    dendrogram(z, labels=labels, orientation="right", color_threshold=cut, above_threshold_color=GRAY,
               leaf_font_size=7, ax=ax)
    ax.axvline(cut, color=GRAY, ls="--", lw=1)
    ax.set_xlim(left=max(0, z[:, 2].min() - .03), right=1.002)
    ax.xaxis.set_major_formatter(lambda x, _: f"{1 - x:.2f}")
    ax.set(title=title, xlabel="average pair score")
    ax.grid(axis="y", visible=False)
    plt.show()


def compare_models(scores, labels, intent2dept, min_score, min_models=None):
    """Pair scores of every model side by side, for all pairs, sorted by the mean score across models.

    scores maps model name → pair-score matrix. A model confuses a pair when its score exceeds min_score;
    a pair is a candidate when at least min_models models (default: all) confuse it.
    """
    min_models = len(scores) if min_models is None else min_models
    (i, j), table = _pairs(labels, intent2dept)
    for name, s in scores.items():
        table[name] = s[i, j]
        table[f"rank_{name}"] = table[name].rank(ascending=False, method="min").astype(int)
    confused = table[list(scores)] > min_score
    table["mean score"] = table[list(scores)].mean(axis=1)
    table["confused_by"] = confused.apply(lambda row: ", ".join(row.index[row]), axis=1)
    table["n_confused"] = confused.sum(axis=1)
    table["candidate"] = table["n_confused"] >= min_models
    return table.sort_values("mean score", ascending=False, kind="stable").reset_index(drop=True)


def merge_groups(pairs, labels):
    """Group id per intent after merging every given (intent_a, intent_b) pair; chained pairs share one group."""
    idx = {name: k for k, name in enumerate(labels)}
    rows = [idx[a] for a, _ in pairs]
    cols = [idx[b] for _, b in pairs]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(labels), len(labels)))
    return connected_components(graph, directed=False)[1]


def errors_inside(proba, y, group):
    """(errors whose true and predicted intent share a group, all errors): errors that merging the groups removes."""
    pred = proba.argmax(1)
    err = pred != y
    return int((group[y[err]] == group[pred[err]]).sum()), int(err.sum())


def confused_examples(proba, y, labels, texts, a, b, k=3):
    """The k messages of each intent where the probabilities leaned most towards the other intent."""
    i, j = labels.index(a), labels.index(b)
    rows = []
    for true, other in ((i, j), (j, i)):
        idx = np.where(y == true)[0]
        for m in idx[np.argsort(-proba[idx, other])][:k]:
            rows.append({"text": texts[m], "true": labels[true], "other": labels[other],
                         "P(true)": proba[m, true], "P(other)": proba[m, other]})
    return pd.DataFrame(rows).round(2)


def plot_pair_scores(table, models, min_score, ncols=3):
    """One scatter panel per pair of models, on shared axes; candidates are numbered by their row in `table`."""
    panels = list(combinations(models, 2))
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 4.1 * nrows), squeeze=False)
    lim = table[list(models)].to_numpy().max() * 1.08
    hot = table["candidate"].to_numpy()
    for ax, (mx, my) in zip(axes.flat, panels):
        x, y = table[mx].to_numpy(), table[my].to_numpy()
        ax.scatter(x[~hot], y[~hot], s=8, color=GRAY, alpha=.35, linewidth=0)
        ax.scatter(x[hot], y[hot], s=30, color=ORANGE, edgecolor="white", linewidth=1.2, label="candidate")
        for row in np.flatnonzero(hot):
            ax.annotate(str(row), (x[row], y[row]), fontsize=6.5, color=TEXT, xytext=(4, 2), textcoords="offset points")
        ax.plot([0, lim], [0, lim], color=GRAY, lw=1, ls=":")
        ax.axvline(min_score, color=GRAY, lw=1, ls="--")
        ax.axhline(min_score, color=GRAY, lw=1, ls="--")
        rho = table[mx].corr(table[my], method="spearman")
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel=mx, ylabel=my, title=f"{mx} vs {my}  (ρ = {rho:.2f})")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.suptitle("Pair scores: do the models confuse the same intents?", fontweight="bold")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", frameon=False)
    plt.tight_layout()
    plt.show()
