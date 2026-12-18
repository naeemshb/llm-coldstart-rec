"""Phase 2, step 2: prompts and leakage-safe LoRA training examples.

Prompt: a user's most recent liked titles (rating >= 4), oldest first, then one candidate title.
The model answers "Yes" or "No"; at inference the reranking score is log P(Yes) - log P(No).

Leakage rule: training examples come ONLY from training ratings of warm items. The target is one
such rating; its history uses only that user's liked training items rated strictly BEFORE the
target (so the model never learns from the future). No cold item and no held-out rating can appear,
which `check_examples` asserts.

At evaluation the history is the user's latest liked training items (all of them are in the past
relative to the held-out ratings, which are random rather than time-based; see README limitation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .split import ColdSplit

QUESTION = "Would this user like the following movie? Answer Yes or No."


def describe_item(items: pd.DataFrame, j: int) -> str:
    r = items.iloc[j]
    year = f" ({r.year})" if not pd.isna(r.year) else ""
    return f"{r.title}{year}"


def make_prompt(items: pd.DataFrame, history: list[int], candidate: int) -> str:
    liked = "\n".join(f"- {describe_item(items, j)}" for j in history)
    cand = items.iloc[candidate]
    return (f"A user liked these movies, oldest first:\n{liked}\n\n{QUESTION}\n"
            f"Movie: {describe_item(items, candidate)}. Genres: {', '.join(cand.genres)}")


def train_ratings(ratings: pd.DataFrame, sp: ColdSplit) -> pd.DataFrame:
    """Rows of the long ratings table that are in the training matrix (warm, not held out)."""
    keep = sp.train[ratings.user_idx.values, ratings.item_idx.values] != 0
    return ratings[keep].sort_values(["user_idx", "timestamp", "item_idx"]).reset_index(drop=True)


def build_training_examples(ratings: pd.DataFrame, sp: ColdSplit, n_examples: int, history_len=10,
                            min_history=3, per_user_cap=30, seed=0) -> pd.DataFrame:
    """Sample up to `n_examples` (user, target, history, label) rows from training ratings.

    Targets are sampled uniformly within each user (at most `per_user_cap` per user, so heavy raters
    do not dominate), and need at least `min_history` liked items strictly earlier in time.
    """
    rng = np.random.default_rng(seed)
    tr = train_ratings(ratings, sp)
    rows = []
    for u, g in tr.groupby("user_idx", sort=False):
        ts, items, r = g.timestamp.values, g.item_idx.values, g.rating.values
        liked = r >= 4
        # number of liked items strictly before each rating's timestamp
        liked_ts = ts[liked]
        n_before = np.searchsorted(liked_ts, ts, side="left")
        ok = np.flatnonzero(n_before >= min_history)
        if len(ok) == 0:
            continue
        for t in rng.choice(ok, size=min(per_user_cap, len(ok)), replace=False):
            hist = items[liked][:n_before[t]][-history_len:]
            rows.append((u, int(items[t]), [int(x) for x in hist], int(r[t] >= 4), int(r[t]), int(ts[t])))
    ex = pd.DataFrame(rows, columns=["user_idx", "item_idx", "history", "label", "rating", "timestamp"])
    if len(ex) > n_examples:
        ex = ex.sample(n=n_examples, random_state=seed).reset_index(drop=True)
    return ex


def split_examples_by_user(ex: pd.DataFrame, val_frac=0.05, seed=0):
    """Train / validation examples with disjoint users (validation watches for overfitting)."""
    users = ex.user_idx.unique()
    val_users = set(np.random.default_rng(seed).choice(users, size=max(1, int(val_frac * len(users))), replace=False))
    is_val = ex.user_idx.isin(val_users)
    return ex[~is_val].reset_index(drop=True), ex[is_val].reset_index(drop=True)


def check_examples(ex: pd.DataFrame, sp: ColdSplit, ratings: pd.DataFrame) -> None:
    """Assert the leakage rule for every example."""
    cold = set(sp.cold_items.tolist())
    assert not ex.item_idx.isin(cold).any(), "cold item as a training target"
    assert not any(j in cold for h in ex.history for j in h), "cold item in a training history"
    assert (sp.train[ex.user_idx.values, ex.item_idx.values] != 0).all(), "target not a training rating"
    assert (sp.warm_test[ex.user_idx.values, ex.item_idx.values] == 0).all(), "target is a held-out rating"
    ts = ratings.set_index(["user_idx", "item_idx"]).timestamp
    for u, h, t in zip(ex.user_idx, ex.history, ex.timestamp):
        assert all(sp.train[u, j] >= 4 for j in h), "history item not a liked training rating"
        assert all(ts[(u, j)] < t for j in h), "history item not strictly earlier than the target"


def eval_histories(ratings: pd.DataFrame, sp: ColdSplit, users, history_len=10) -> dict[int, list[int]]:
    """Each user's `history_len` most recent liked training items (oldest first)."""
    tr = train_ratings(ratings, sp)
    tr = tr[(tr.rating >= 4) & tr.user_idx.isin(users)]
    return {u: g.item_idx.values[-history_len:].tolist() for u, g in tr.groupby("user_idx")}
