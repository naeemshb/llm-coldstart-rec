import numpy as np

from coldrec.factor_models import als_factors, rls_factors


def low_rank(m=300, n=200, r=5, seed=0):
    rng = np.random.default_rng(seed)
    return 3 + rng.standard_normal((m, r)) @ rng.standard_normal((r, n)) / np.sqrt(r)


def test_rls_recovers_fully_observed_low_rank_matrix():
    # With every entry observed, L = A S spans the column space of A when k >= rank,
    # so the per-column least squares reproduces A almost exactly.
    A = low_rank()
    F = rls_factors(A, k=10, lam=1e-6, seed=0)
    assert F.user.shape == (300, 10) and F.item.shape == (200, 10)
    assert np.mean((F.predict() - A) ** 2) < 1e-8


def test_rls_and_als_beat_the_mean_on_missing_entries():
    A = low_rank(seed=1)
    rng = np.random.default_rng(1)
    observed = rng.random(A.shape) < 0.5
    train = np.where(observed, A, 0.0)
    test = ~observed
    base = np.mean((A[test] - A[observed].mean()) ** 2)
    # RLS needs a sketch well above the true rank (here 40 vs 5): the random imputation adds
    # noise to L that the extra sketch columns average out. ALS works at the true rank.
    rls = rls_factors(train, k=40, lam=100.0, seed=0).predict()
    als = als_factors(train, k=5, lam=0.1, n_iter=50, seed=0, tol=1e-8).predict()
    assert np.mean((rls[test] - A[test]) ** 2) < 0.6 * base
    assert np.mean((als[test] - A[test]) ** 2) < 0.3 * base


def test_column_without_ratings_gets_zero_factors():
    A = low_rank()
    A[:, 7] = 0
    F = rls_factors(A, k=10, lam=1.0, seed=0)
    assert np.all(F.item[7] == 0)
