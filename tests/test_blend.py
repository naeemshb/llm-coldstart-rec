import numpy as np
import pytest

from coldrec.blend import GRID, blend, ndcg_by_weight, pick_weight, zscore
from coldrec.candidates import build_candidates
from coldrec.data import make_synthetic
from coldrec.embed import genre_features
from coldrec.run import COMMON, CONFIGS
from coldrec.split import make_cold_split, pseudo_cold_split, validation_split


def test_zscore_rows_and_constant_row():
    z = zscore(np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]]))
    assert z[0].mean() == pytest.approx(0) and z[0].std() == pytest.approx(1)
    assert (z[1] == 0).all()


def test_blend_endpoints_reproduce_each_order_and_ignore_scale():
    rng = np.random.default_rng(0)
    h, l = rng.random((20, 30)), rng.random((20, 30))
    assert np.array_equal(np.argsort(-blend(h, l, 0.0), 1), np.argsort(-h, 1))
    assert np.array_equal(np.argsort(-blend(h, l, 1.0), 1), np.argsort(-l, 1))
    assert np.allclose(blend(h, l, 0.3), blend(100 * h + 7, 0.01 * l - 3, 0.3))


def test_pick_weight_finds_the_useful_mix():
    # Truth depends on two independent signals; each score sees one of them, so a mix must win.
    rng = np.random.default_rng(1)
    s1, s2 = rng.normal(size=(300, 40)), rng.normal(size=(300, 40))
    truth = np.where(s1 + s2 + 0.3 * rng.normal(size=s1.shape) > 1.5, 5.0, 0.0)
    pu = ndcg_by_weight(s1, s2, truth)
    p = pick_weight(pu, n_boot=200)
    assert pu.shape[0] == len(GRID) and 0.3 <= p["w"] <= 0.7
    assert p["val_ndcg"] > pu[0].mean() + 0.05 and p["val_ndcg"] > pu[-1].mean() + 0.05
    assert p["share_strictly_between"] == 1.0
    # when the second score is noise, the choice stays at (or next to) the first score alone
    assert pick_weight(ndcg_by_weight(s1 + s2, rng.normal(size=s1.shape), truth), n_boot=50)["w"] <= 0.2


def test_validation_split_uses_training_ratings_only():
    ds = make_synthetic(n_users=300, n_items=200, density=0.15, seed=2)
    sp = make_cold_split(ds.R, seed=0)
    val_users = np.arange(0, 300, 7)
    sv = validation_split(sp, val_users, 0.1, 0.1, seed=0)
    assert np.array_equal(sv.train + sv.warm_test + sv.cold_test, sp.train)        # nothing from the real test
    assert np.array_equal(sv.cold_items, pseudo_cold_split(sp.warm_items, 0.1, 0)[1])
    assert not (sv.train[:, sv.cold_items] != 0).any()                              # pseudo-cold columns removed
    others = np.setdiff1d(np.arange(300), val_users)
    assert not (sv.warm_test[others] != 0).any() and (sv.warm_test[val_users] != 0).any()
    assert not np.intersect1d(np.concatenate([sv.warm_items, sv.cold_items]), sp.cold_items).size

    cfg = {**COMMON, **CONFIGS["synthetic"]}
    c = build_candidates(sv, genre_features(ds.items), cfg, seed=0, n=50, cold_slots=10)
    assert not np.isin(c.items, sp.cold_items).any()                                # real cold items never proposed
    assert (c.is_cold.sum(1) == 10).all() and np.array_equal(c.is_cold, np.isin(c.items, sv.cold_items))
    assert (sv.train[np.arange(300)[:, None], c.items] == 0).all()
