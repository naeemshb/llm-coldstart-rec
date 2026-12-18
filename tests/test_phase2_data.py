import numpy as np
import pytest

from coldrec.candidates import build_candidates, describe, rerank_metrics
from coldrec.data import make_synthetic
from coldrec.embed import genre_features
from coldrec.examples import (build_training_examples, check_examples, eval_histories, make_prompt,
                              split_examples_by_user)
from coldrec.run import COMMON, CONFIGS
from coldrec.split import make_cold_split


@pytest.fixture(scope="module")
def setup():
    ds = make_synthetic(n_users=300, n_items=200, density=0.15, seed=2)
    sp = make_cold_split(ds.R, seed=0)
    return ds, sp


def test_candidates_exclude_training_items_and_include_cold(setup):
    ds, sp = setup
    cfg = {**COMMON, **CONFIGS["synthetic"]}
    c = build_candidates(sp, genre_features(ds.items), cfg, seed=0, n=50)
    assert c.items.shape == (300, 50)
    assert (sp.train[np.arange(300)[:, None], c.items] == 0).all()      # nothing already rated
    assert (np.diff(c.scores, axis=1) <= 0).all()                         # sorted best first
    assert c.is_cold.any()                                                # cold items do get proposed
    assert np.array_equal(c.is_cold, np.isin(c.items, sp.cold_items))
    d = describe(c)
    assert 0 < d["cold_share"] < 1 and 0 < d["list_recall"] <= 1


def test_rerank_metrics_perfect_order():
    from coldrec.candidates import Candidates
    truth = np.array([[0, 5, 0, 4]], float)
    c = Candidates(np.zeros((1, 4), int), np.zeros((1, 4)), np.zeros((1, 4)),
                   np.array([[False, True, False, False]]), truth, np.array([2]))
    m = rerank_metrics(c, truth.copy())
    assert m["ndcg10_all"] == pytest.approx(1.0)
    assert m["ndcg10_cold"] == pytest.approx(1.0) and m["users_cold"] == 1


def test_training_examples_obey_leakage_rule(setup):
    ds, sp = setup
    ex = build_training_examples(ds.ratings, sp, n_examples=2000, seed=0)
    assert len(ex) > 200
    check_examples(ex, sp, ds.ratings)              # cold items, held-out ratings, time order
    assert set(ex.label) == {0, 1}
    tr, va = split_examples_by_user(ex, 0.1, seed=0)
    assert not set(tr.user_idx) & set(va.user_idx)


def test_leak_check_catches_cold_target(setup):
    ds, sp = setup
    ex = build_training_examples(ds.ratings, sp, n_examples=50, seed=0)
    ex.loc[0, "item_idx"] = sp.cold_items[0]
    with pytest.raises(AssertionError):
        check_examples(ex, sp, ds.ratings)


def test_prompt_and_eval_history(setup):
    ds, sp = setup
    h = eval_histories(ds.ratings, sp, [0, 1, 2])
    u = next(iter(h))
    assert all(sp.train[u, j] >= 4 for j in h[u]) and len(h[u]) <= 10
    p = make_prompt(ds.items, h[u], int(sp.cold_items[0]))
    assert "Answer Yes or No" in p and "Genres:" in p


def test_implicit_negatives_are_unrated_and_respect_held_items(setup):
    from coldrec.examples import add_unrated_negatives
    from coldrec.split import pseudo_cold_split
    ds, sp = setup
    fit_items, held = pseudo_cold_split(sp.warm_items, 0.1, seed=0)
    ex = build_training_examples(ds.ratings, sp, 1500, seed=0, exclude_items=held)
    ex = add_unrated_negatives(ex, sp, fit_items, seed=0)
    check_examples(ex, sp, ds.ratings)
    neg = ex[ex.kind == "unrated"]
    assert len(neg) == (ex.kind == "liked").sum() and (neg.label == 0).all()
    assert not ex.item_idx.isin(held).any()
    assert not any(j in set(held) for h in ex.history for j in h)
    only = build_training_examples(ds.ratings, sp, 500, seed=1, only_items=held)
    assert only.item_idx.isin(held).all()
