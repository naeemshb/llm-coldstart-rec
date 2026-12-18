import numpy as np
import pytest

from coldrec.metrics import bootstrap_ci, mse, per_user_ranking


def test_mse_ignores_missing_and_clips():
    truth = np.array([[4.0, 0.0, 2.0]])
    pred = np.array([[6.0, 9.0, 3.0]])                 # 6 is clipped to 5
    assert mse(pred, truth) == pytest.approx((1 + 1) / 2)


def test_ndcg_and_recall_hand_computed():
    # One user, 5 candidates. Relevant (>= 4): items 1 and 3. A rating of 3 is NOT relevant.
    truth = np.array([[0, 5, 3, 4, 0]], float)
    scores = np.array([[0.9, 0.8, 0.7, 0.1, 0.5]])     # ranking: 0, 1, 2, 4, 3
    ndcg, rec, users = per_user_ranking(scores, truth, k=3)
    # top 3 = items 0, 1, 2 -> one hit at rank 2. DCG = 1/log2(3); IDCG = 1 + 1/log2(3)
    assert ndcg[0] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))
    assert rec[0] == pytest.approx(1 / 2)
    assert list(users) == [0]


def test_perfect_ranking_and_users_without_relevant_items():
    truth = np.array([[5, 4, 0, 0], [2, 0, 0, 1]], float)   # user 1 has nothing relevant
    scores = np.array([[4, 3, 2, 1], [1, 2, 3, 4]], float)
    ndcg, rec, users = per_user_ranking(scores, truth, k=10)
    assert list(users) == [0]
    assert ndcg[0] == pytest.approx(1.0) and rec[0] == pytest.approx(1.0)


def test_excluded_items_are_never_ranked():
    truth = np.array([[0, 0, 5]], float)
    scores = np.array([[9.0, 8.0, 1.0]])
    exclude = np.array([[True, True, False]])
    ndcg, rec, _ = per_user_ranking(scores, truth, exclude, k=1)
    assert ndcg[0] == 1.0 and rec[0] == 1.0


def test_bootstrap_ci_contains_point_and_ratio_form():
    v = np.random.default_rng(0).random(500)
    p, lo, hi = bootstrap_ci(v)
    assert lo < p < hi and p == pytest.approx(v.mean())
    p, lo, hi = bootstrap_ci(np.array([2.0, 4.0]), np.array([1.0, 3.0]))
    assert p == pytest.approx(6 / 4)
