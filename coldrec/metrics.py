"""Rating error, top-10 ranking metrics, and bootstrap confidence intervals over users.

Ranking protocol (full ranking, no sampled negatives):
  * candidates: every item in the evaluated pool (all cold items, or all warm items the user has not
    rated in training), each scored for every user;
  * relevant: a held-out rating >= 4; any unrated candidate counts as not relevant;
  * only users with at least one relevant held-out item are scored.

NDCG@10 = DCG@10 / ideal DCG@10 with binary gains and 1/log2(rank+1) discounts.
Recall@10 = (relevant items in the top 10) / (all relevant items of that user).
"""
from __future__ import annotations

import numpy as np

RELEVANT_THRESHOLD = 4


def per_user_squared_error(pred: np.ndarray, truth: np.ndarray, lo=1.0, hi=5.0):
    """Per-user (sum of squared errors, count) on entries where truth != 0. Predictions are clipped
    to the rating range. MSE = sum / count, which `bootstrap_ci` can resample by user."""
    mask = truth != 0
    err = np.where(mask, (np.clip(pred, lo, hi) - truth) ** 2, 0.0)
    return err.sum(1), mask.sum(1)


def mse(pred: np.ndarray, truth: np.ndarray) -> float:
    s, c = per_user_squared_error(pred, truth)
    return float(s.sum() / c.sum())


def per_user_ranking(scores: np.ndarray, truth: np.ndarray, exclude: np.ndarray | None = None, k=10):
    """NDCG@k and Recall@k for each user with >= 1 relevant item.

    scores, truth: (users, candidate items). exclude: boolean mask of (user, item) pairs that are
    not candidates (e.g. items the user already rated in training).
    Returns (ndcg, recall, user_index) as arrays over the scored users.
    """
    relevant = truth >= RELEVANT_THRESHOLD
    s = scores.astype(float, copy=True)
    if exclude is not None:
        s[exclude] = -np.inf
        relevant = relevant & ~exclude
    n_rel = relevant.sum(1)
    users = np.flatnonzero(n_rel > 0)
    s, relevant, n_rel = s[users], relevant[users], n_rel[users]

    k = min(k, s.shape[1])
    top = np.argpartition(-s, k - 1, axis=1)[:, :k]                    # unordered top-k
    order = np.argsort(-np.take_along_axis(s, top, 1), axis=1, kind="stable")
    top = np.take_along_axis(top, order, 1)                             # ordered top-k
    hits = np.take_along_axis(relevant, top, 1)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = hits @ disc
    idcg = np.cumsum(disc)[np.minimum(n_rel, k) - 1]
    return dcg / idcg, hits.sum(1) / n_rel, users


def bootstrap_ci(values: np.ndarray, denom: np.ndarray | None = None, n_boot=1000, alpha=0.05, seed=0):
    """Percentile bootstrap over users.

    With `denom`, the statistic is sum(values)/sum(denom) (e.g. MSE from per-user sums and counts);
    otherwise it is the mean of `values`. Returns (point estimate, lower, upper).
    """
    values = np.asarray(values, float)
    denom = np.ones_like(values) if denom is None else np.asarray(denom, float)
    point = values.sum() / denom.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    stats = values[idx].sum(1) / denom[idx].sum(1)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)
