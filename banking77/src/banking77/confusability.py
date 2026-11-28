"""Which intents do classifiers confuse? Out-of-fold probabilities, pair scores and comparison across models.

Pair score of intents i and j: s(i, j) = (mean P(j | true i) + mean P(i | true j)) / 2, averaged per class so class
size does not dominate. s = 0.05: averaged over both directions, 5% of an intent's probability goes to the other one.
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import cross_val_predict

from .cache import cached
from .style import GRAY, ORANGE, TEXT


def oof_proba(make_model, X, y, grid, cv):
    """Out-of-fold probabilities for the grid value with the lowest log loss, and a tuning table (one row per value).

    make_model(value) returns an unfitted classifier with predict_proba. Log loss, not accuracy, selects the value
    because pair scores use the probabilities; they are calibrated if mean_top_prob ≈ accuracy.
    """
    probas, rows = {}, []
    for value in grid:
        p = cross_val_predict(make_model(value), X, y, method="predict_proba", cv=cv)
        pred = p.argmax(1)
        probas[value] = p
        rows.append({"value": value, "log_loss": log_loss(y, p), "accuracy": accuracy_score(y, pred),
                     "macro_f1": f1_score(y, pred, average="macro"), "mean_top_prob": p.max(1).mean()})
    tuning = pd.DataFrame(rows).set_index("value")
    best = tuning["log_loss"].idxmin()
    tuning["chosen"] = tuning.index == best
    return probas[best], tuning


def cached_oof(name, make_model, X, y, grid, cv):
    """oof_proba() cached under a name that includes the grid, so changing the grid recomputes it."""
    return cached(f"oof_{name}_{'-'.join(map(str, grid))}", lambda: oof_proba(make_model, X, y, grid, cv))


def pair_scores(proba, y):
    """Symmetric matrix of pair scores with a zero diagonal.

    y holds class indices 0..K-1 matching proba's columns; every class must occur in y.
    """
    soft = np.vstack([proba[y == k].mean(axis=0) for k in range(proba.shape[1])])
    s = (soft + soft.T) / 2
    np.fill_diagonal(s, 0)
    return s


def pair_table(labels, intent2dept):
    """Indices (i, j) of all intent pairs with i < j, and a table of their names and whether they share a department."""
    i, j = np.triu_indices(len(labels), 1)
    a, b = np.asarray(labels)[i], np.asarray(labels)[j]
    table = pd.DataFrame({"intent_a": a, "intent_b": b})
    table["same_department"] = [intent2dept[x] == intent2dept[z] for x, z in zip(a, b)]
    return (i, j), table


def top_pairs(proba, y, labels, intent2dept, k=20):
    """The k pairs with the highest pair score (computed from proba), with hard-prediction counts.

    a_to_b / b_to_a count messages whose top prediction was the other intent; mixup_rate is their share of both intents.
    """
    (i, j), table = pair_table(labels, intent2dept)
    hard = confusion_matrix(y, proba.argmax(1), labels=range(len(labels)))
    support = hard.sum(axis=1)
    table.insert(2, "pair_score", pair_scores(proba, y)[i, j])
    table.insert(3, "a_to_b", hard[i, j])
    table.insert(4, "b_to_a", hard[j, i])
    table.insert(5, "mixup_rate", (hard[i, j] + hard[j, i]) / (support[i] + support[j]))
    return table.nlargest(k, "pair_score").reset_index(drop=True)


def _multi_groups(labels, group_ids):
    """Intent lists of the groups with at least two members, largest first."""
    groups = pd.Series(labels).groupby(group_ids).apply(list)
    return sorted((g for g in groups if len(g) > 1), key=len, reverse=True)


def cluster_intents(s, labels, min_score):
    """Average-linkage clustering on 1 - pair score s.

    Returns the linkage and the groups (size ≥ 2, largest first) whose average pair score is ≥ min_score;
    single pairs inside a group can score lower.
    """
    d = 1 - s
    np.fill_diagonal(d, 0)  # squareform needs a zero diagonal
    z = linkage(squareform(d), method="average")
    return z, _multi_groups(labels, fcluster(z, 1 - min_score, criterion="distance"))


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
    """One row per intent pair, sorted by mean_score.

    scores maps model name → pair-score matrix. Columns: intent_a, intent_b, same_department, each model's score and
    rank_<model> (1 = highest), mean_score, confused_by / n_confused (models with score > min_score) and candidate
    (n_confused ≥ min_models, default: all models).
    """
    names = list(scores)
    min_models = len(names) if min_models is None else min_models
    (i, j), table = pair_table(labels, intent2dept)
    for name, s in scores.items():
        table[name] = s[i, j]
        table[f"rank_{name}"] = table[name].rank(ascending=False, method="min").astype(int)
    confused = table[names] > min_score
    table["mean_score"] = table[names].mean(axis=1)
    table["confused_by"] = confused.apply(lambda row: ", ".join(row.index[row]), axis=1)
    table["n_confused"] = confused.sum(axis=1)
    table["candidate"] = table["n_confused"] >= min_models
    return table.sort_values("mean_score", ascending=False, kind="stable").reset_index(drop=True)


def merge_groups(pairs, labels):
    """Merge every given (intent_a, intent_b) pair; chained pairs (A–B, B–C) end up in one group.

    Returns the group id of every intent and the intent lists of groups with at least two members.
    """
    idx = {name: k for k, name in enumerate(labels)}
    rows = [idx[a] for a, _ in pairs]
    cols = [idx[b] for _, b in pairs]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(labels), len(labels)))
    group_ids = connected_components(graph, directed=False)[1]
    return group_ids, _multi_groups(labels, group_ids)


def errors_inside(y, pred, group_ids):
    """(errors whose true and predicted class share a group, all errors): the errors that merging the groups removes."""
    err = pred != y
    return int((group_ids[y[err]] == group_ids[pred[err]]).sum()), int(err.sum())


def confused_examples(proba, y, labels, texts, a, b, k=3):
    """The k messages of each intent where the probabilities leaned most towards the other intent."""
    i, j = labels.index(a), labels.index(b)
    rows = []
    for true, other in ((i, j), (j, i)):
        idx = np.where(y == true)[0]
        for m in idx[np.argsort(-proba[idx, other])][:k]:
            rows.append({"text": texts[m], "true": labels[true], "other": labels[other],
                         "P(true)": proba[m, true], "P(other)": proba[m, other]})
    return pd.DataFrame(rows)


def plot_pair_scores(table, models, min_score, ncols=3):
    """One scatter panel per pair of models, with the same axis limits; candidates are numbered by their row in table."""
    panels = list(combinations(models, 2))
    if not panels:
        raise ValueError("need at least two models")
    ncols = min(ncols, len(panels))
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 4.1 * nrows), squeeze=False)
    lim = table[list(models)].to_numpy().max() * 1.08
    hot = table["candidate"].to_numpy()
    for ax, (mx, my) in zip(axes.flat, panels):
        sx, sy = table[mx].to_numpy(), table[my].to_numpy()
        ax.scatter(sx[~hot], sy[~hot], s=8, color=GRAY, alpha=.35, linewidth=0)
        ax.scatter(sx[hot], sy[hot], s=30, color=ORANGE, edgecolor="white", linewidth=1.2, label="candidate")
        for row in np.flatnonzero(hot):
            ax.annotate(str(row), (sx[row], sy[row]), fontsize=6.5, color=TEXT, xytext=(4, 2), textcoords="offset points")
        ax.plot([0, lim], [0, lim], color=GRAY, lw=1, ls=":")
        ax.axvline(min_score, color=GRAY, lw=1, ls="--")
        ax.axhline(min_score, color=GRAY, lw=1, ls="--")
        rho = table[mx].corr(table[my], method="spearman")
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel=mx, ylabel=my, title=f"{mx} vs {my}  (Spearman ρ = {rho:.2f})")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.suptitle("Pair scores: do the models confuse the same intents?", fontweight="bold")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", frameon=False)
    plt.tight_layout()
    plt.show()
