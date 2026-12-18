import numpy as np
import pytest

from coldrec.data import make_synthetic
from coldrec.split import check_no_leakage, make_cold_split, pseudo_cold_split


@pytest.fixture(scope="module")
def ds():
    return make_synthetic(n_users=200, n_items=150, seed=1)


def test_split_has_no_leakage(ds):
    for seed in range(5):
        s = make_cold_split(ds.R, 0.2, 0.1, seed)   # make_cold_split runs check_no_leakage itself
        assert len(s.cold_items) == 30
        assert (s.cold_test[:, s.cold_items] != 0).sum() == (ds.R[:, s.cold_items] != 0).sum()
        assert 0.05 < (s.warm_test != 0).sum() / (ds.R[:, s.warm_items] != 0).sum() < 0.15


def test_leakage_check_catches_a_leak(ds):
    s = make_cold_split(ds.R, 0.2, 0.1, 0)
    i, j = np.argwhere(s.cold_test != 0)[0]
    s.train[i, j] = s.cold_test[i, j]               # plant one cold rating in train
    with pytest.raises(AssertionError):
        check_no_leakage(s, ds.R)


def test_split_is_reproducible_and_seed_dependent(ds):
    a, b, c = (make_cold_split(ds.R, seed=s) for s in (3, 3, 4))
    assert np.array_equal(a.cold_items, b.cold_items) and np.array_equal(a.train, b.train)
    assert not np.array_equal(a.cold_items, c.cold_items)


def test_pseudo_cold_items_are_warm_and_disjoint(ds):
    s = make_cold_split(ds.R, seed=0)
    fit, val = pseudo_cold_split(s.warm_items, 0.1, seed=0)
    assert set(fit) | set(val) == set(s.warm_items)
    assert not set(fit) & set(val)
    assert not set(val) & set(s.cold_items)


def test_synthetic_dataset_shape(ds):
    assert ds.R.shape[1] == len(ds.items)
    assert ((ds.R != 0).sum(0) > 0).all()            # every kept item has a rating
    assert set(np.unique(ds.R[ds.R != 0])) <= {1.0, 2.0, 3.0, 4.0, 5.0}
    assert ds.items.text.str.contains("Genres:").all()
