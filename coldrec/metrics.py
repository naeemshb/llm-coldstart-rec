"""Rating error, top-10 ranking metrics, and bootstrap confidence intervals over users.

Ranking protocol (full ranking, no sampled negatives):
  * candidates: every item in the evaluated pool (all cold items, or all warm items the user has not
    rated in training), each scored for every user;
  * relevant: a held-out rating >= 4; any unrated candidate counts as not relevant;
  * only users with at least one relevant held-out item are scored.

NDCG@10 = DCG@10 / ideal DCG@10 with binary gains and 1/log2(rank+1) discounts.
Tied scores share their rank positions equally (see `per_user_ranking`).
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


def per_user_error_rate(pred: np.ndarray, truth: np.ndarray, lo=1.0, hi=5.0, step=0.5):
    """Per-user (number of wrong ratings, count) under the error rate of the RLS paper
    (`er_recover` and the end of `RLS` in Utilities.py of Randomized-matrix-recovery): clip the
    prediction to the rating range, round it to the nearest multiple of `step` (0.5), and count a
    held-out rating as wrong when the rounded prediction differs from it. MovieLens ratings are whole
    stars, so a prediction that rounds to x.5 is always wrong. Error rate = sum / count."""
    mask = truth != 0
    rounded = np.round(np.clip(pred, lo, hi) / step) * step
    return (mask & (rounded != np.round(truth / step) * step)).sum(1), mask.sum(1)


def mse(pred: np.ndarray, truth: np.ndarray) -> float:
    s, c = per_user_squared_error(pred, truth)
    return float(s.sum() / c.sum())


def per_user_ranking(scores: np.ndarray, truth: np.ndarray, exclude: np.ndarray | None = None, k=10, chunk=512):
    """NDCG@k and Recall@k for each user with >= 1 relevant item. Ties are handled exactly.

    scores, truth: (users, candidate items). exclude: boolean mask of (user, item) pairs that are
    not candidates (e.g. items the user already rated in training).
    Returns (ndcg, recall, user_index) as arrays over the scored users.

    Ties: items with exactly equal scores have no defined order, and any fixed rule (first index
    wins, say) quietly favours whatever order the columns happen to be stored in. So a group of
    tied items shares its rank positions equally: each item gets the AVERAGE discount of the
    positions the group occupies (0 for positions beyond k). This is the expected value of the
    metric when ties are broken uniformly at random, computed without any random draw, so the
    result does not depend on column order, machine or seed. With no ties it is the usual metric.
    """
    relevant = truth >= RELEVANT_THRESHOLD
    s = scores.astype(float, copy=True)
    if exclude is not None:
        s[exclude] = -np.inf
        relevant = relevant & ~exclude
    n_rel = relevant.sum(1)
    users = np.flatnonzero(n_rel > 0)
    n = s.shape[1]
    k = min(k, n)
    pos = np.arange(n)
    disc = np.zeros(n)
    disc[:k] = 1.0 / np.log2(np.arange(2, k + 2))
    cum_disc = np.concatenate([[0.0], np.cumsum(disc)])          # cum_disc[j] = sum of discounts of ranks < j
    cum_in = np.concatenate([[0.0], np.cumsum(pos < k)])         # same for "is inside the top k"
    dcg, hits = np.zeros(len(users)), np.zeros(len(users))
    for c0 in range(0, len(users), chunk):
        u = users[c0:c0 + chunk]
        order = np.argsort(-s[u], axis=1, kind="stable")
        ss, rel = np.take_along_axis(s[u], order, 1), np.take_along_axis(relevant[u], order, 1)
        first = np.ones(ss.shape, bool)                           # first position of a tied group
        first[:, 1:] = ss[:, 1:] != ss[:, :-1]
        last = np.ones(ss.shape, bool)                            # last position of a tied group
        last[:, :-1] = first[:, 1:]
        start = np.maximum.accumulate(np.where(first, pos, 0), axis=1)
        end = np.minimum.accumulate(np.where(last, pos, n - 1)[:, ::-1], axis=1)[:, ::-1]
        size = end - start + 1
        dcg[c0:c0 + chunk] = (rel * (cum_disc[end + 1] - cum_disc[start]) / size).sum(1)
        hits[c0:c0 + chunk] = (rel * (cum_in[end + 1] - cum_in[start]) / size).sum(1)
    n_rel = n_rel[users]
    idcg = cum_disc[np.minimum(n_rel, k)]
    return dcg / idcg, hits / n_rel, users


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
