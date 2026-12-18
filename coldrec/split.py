"""Cold-item split with explicit leakage checks.

1. Pick `cold_frac` of the items at random. ALL of their ratings go to `cold_test`; the model never
   sees them, which is what "cold" means.
2. Of the remaining (warm) ratings, hold out `warm_test_frac` as `warm_test`, a sanity check that the
   factor models work on items they have seen.
3. Everything else is `train`.

Lambda for the text-to-factor map is chosen on *pseudo-cold* items: warm items whose columns are
dropped from a second, validation-only fit (`pseudo_cold_split`). The test-cold items are never used
for tuning.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ColdSplit:
    train: np.ndarray       # users x items, cold columns and warm-test entries zeroed
    warm_test: np.ndarray   # users x items, held-out warm ratings only
    cold_test: np.ndarray   # users x items, ratings of cold items only
    warm_items: np.ndarray  # column indices
    cold_items: np.ndarray  # column indices
    seed: int


def make_cold_split(R: np.ndarray, cold_frac=0.2, warm_test_frac=0.1, seed=0) -> ColdSplit:
    rng = np.random.default_rng(seed)
    n_items = R.shape[1]
    perm = rng.permutation(n_items)
    n_cold = int(round(cold_frac * n_items))
    cold_items, warm_items = np.sort(perm[:n_cold]), np.sort(perm[n_cold:])

    cold_test = np.zeros_like(R)
    cold_test[:, cold_items] = R[:, cold_items]

    warm = np.zeros_like(R)
    warm[:, warm_items] = R[:, warm_items]
    rows, cols = np.nonzero(warm)
    held = rng.random(len(rows)) < warm_test_frac
    warm_test = np.zeros_like(R)
    warm_test[rows[held], cols[held]] = R[rows[held], cols[held]]
    train = warm.copy()
    train[rows[held], cols[held]] = 0

    # A warm item must keep at least one training rating, otherwise it silently becomes cold.
    for j in warm_items[(train[:, warm_items] > 0).sum(0) == 0]:
        i = np.flatnonzero(warm_test[:, j])[0]
        train[i, j], warm_test[i, j] = warm_test[i, j], 0

    split = ColdSplit(train, warm_test, cold_test, warm_items, cold_items, seed)
    check_no_leakage(split, R)
    return split


def check_no_leakage(s: ColdSplit, R: np.ndarray) -> None:
    """Raise AssertionError if any rating appears where it must not."""
    assert len(np.intersect1d(s.warm_items, s.cold_items)) == 0, "an item is both warm and cold"
    assert len(s.warm_items) + len(s.cold_items) == R.shape[1], "items lost by the split"
    assert not (s.train[:, s.cold_items] != 0).any(), "cold-item rating in train"
    assert not (s.warm_test[:, s.cold_items] != 0).any(), "cold-item rating in warm_test"
    assert not (s.cold_test[:, s.warm_items] != 0).any(), "warm-item rating in cold_test"
    tr, wt, ct = s.train != 0, s.warm_test != 0, s.cold_test != 0
    assert not (tr & wt).any() and not (tr & ct).any() and not (wt & ct).any(), "parts overlap"
    # Together the three parts are exactly the original data.
    assert np.array_equal(s.train + s.warm_test + s.cold_test, R), "parts do not add up to R"
    assert ((s.train[:, s.warm_items] != 0).sum(0) > 0).all(), "a warm item has no training rating"


def pseudo_cold_split(warm_items: np.ndarray, frac=0.1, seed=0):
    """Split the warm items into (fit_items, val_items) for tuning the text-to-factor map."""
    rng = np.random.default_rng(seed + 10_000)  # independent of the cold split's stream
    perm = rng.permutation(warm_items)
    n_val = max(1, int(round(frac * len(warm_items))))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def validation_split(sp: ColdSplit, val_users, warm_test_frac=0.1, pseudo_cold_frac=0.1, seed=0) -> ColdSplit:
    """A copy of the test protocol built from TRAINING ratings only, for tuning without test labels.

    * pseudo-cold items: the `pseudo_cold_split` titles; all their columns are removed from `train`
      and become `cold_test`, exactly as real cold items are treated.
    * pseudo-warm test: `warm_test_frac` of the remaining training ratings of `val_users` only.
    Items that are cold in `sp` stay all-zero and belong to neither group. The three parts add up to
    `sp.train`, so no rating of the real warm test or cold test can enter.
    """
    fit_items, held = pseudo_cold_split(sp.warm_items, pseudo_cold_frac, seed)
    rng = np.random.default_rng(seed + 20_000)
    cold_test = np.zeros_like(sp.train)
    cold_test[:, held] = sp.train[:, held]
    train = sp.train.copy()
    train[:, held] = 0
    warm_test = np.zeros_like(sp.train)
    for u in np.sort(np.asarray(list(val_users), int)):
        cols = np.flatnonzero(train[u])
        out = cols[rng.random(len(cols)) < warm_test_frac]
        warm_test[u, out], train[u, out] = train[u, out], 0
    v = ColdSplit(train, warm_test, cold_test, fit_items, held, seed)
    assert np.array_equal(v.train + v.warm_test + v.cold_test, sp.train), "validation parts must add up to train"
    assert not (v.train[:, sp.cold_items] != 0).any() and not (v.train[:, held] != 0).any()
    return v
