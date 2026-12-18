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


def _random_tiebreak_average(scores, truth, k, draws=4000, seed=0):
    """Reference: break ties at random many times with an ordinary (tie-free) computation."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        jitter = scores + 1e-9 * rng.random(scores.shape)       # far smaller than any real score gap
        out.append([x[0] for x in per_user_ranking(jitter, truth, k=k)[:2]])
    return np.mean(out, 0)


def test_constant_scores_equal_the_expected_random_order():
    truth = np.array([[5, 0, 4, 0, 0, 0, 0, 5]], float)        # 3 relevant of 8
    ndcg, rec, _ = per_user_ranking(np.zeros((1, 8)), truth, k=3)
    disc = 1 / np.log2(np.arange(2, 5))
    # every item is in each top-3 position with probability 1/8
    assert ndcg[0] == pytest.approx(3 * disc.sum() / 8 / disc.sum())
    assert rec[0] == pytest.approx(3 / 8)
    ref = _random_tiebreak_average(np.zeros((1, 8)), truth, k=3)
    assert ndcg[0] == pytest.approx(ref[0], abs=0.01) and rec[0] == pytest.approx(ref[1], abs=0.01)


def test_tied_groups_match_random_tie_breaking_and_ignore_column_order():
    rng = np.random.default_rng(5)
    scores = rng.integers(0, 6, size=(1, 30)).astype(float)    # coarse scores: many ties, like bf16 logits
    truth = np.where(rng.random((1, 30)) < 0.3, 5.0, 0.0)
    truth[0, 0] = 5.0
    ndcg, rec, _ = per_user_ranking(scores, truth, k=10)
    ref = _random_tiebreak_average(scores, truth, k=10)
    assert ndcg[0] == pytest.approx(ref[0], abs=0.01) and rec[0] == pytest.approx(ref[1], abs=0.01)
    for seed in range(5):                                       # shuffling the candidates changes nothing
        perm = np.random.default_rng(seed).permutation(30)
        n2, r2, _ = per_user_ranking(scores[:, perm], truth[:, perm], k=10)
        assert n2[0] == pytest.approx(ndcg[0]) and r2[0] == pytest.approx(rec[0])


def test_tie_straddling_the_cutoff():
    # scores 3 | 2 2 2 | 1 with k = 2: the tied group of three shares rank 2 (and ranks 3, 4 outside).
    truth = np.array([[0, 5, 0, 0, 0]], float)
    ndcg, rec, _ = per_user_ranking(np.array([[3.0, 2, 2, 2, 1]]), truth, k=2)
    assert rec[0] == pytest.approx(1 / 3)
    assert ndcg[0] == pytest.approx((1 / np.log2(3)) / 3)


def test_excluded_items_tie_at_the_bottom_and_never_count():
    truth = np.array([[5, 5, 0, 0]], float)
    ndcg, rec, _ = per_user_ranking(np.zeros((1, 4)), truth, np.array([[False, True, True, True]]), k=3)
    assert ndcg[0] == 1.0 and rec[0] == 1.0                     # one candidate, one relevant item


def test_error_rate_follows_the_paper_definition():
    from coldrec.metrics import per_user_error_rate
    truth = np.array([[4.0, 0.0, 2.0, 5.0, 3.0, 1.0]])
    #                 4.2->4 ok | missing | 2.3->2.5 wrong | 7->clip 5 ok | 3.76->4.0 wrong | 0.2->clip 1 ok
    pred = np.array([[4.2, 9.0, 2.3, 7.0, 3.76, 0.2]])
    wrong, count = per_user_error_rate(pred, truth)
    assert (wrong[0], count[0]) == (2, 5)
    # agrees with the paper's own two steps (clip + round in RLS, comparison in er_recover)
    rec = np.round(np.clip(pred, 1, 5) / 0.5) * 0.5
    mask = truth > 0
    assert wrong[0] / count[0] == pytest.approx(((np.round(truth / 0.5) * 0.5 != rec)[mask]).sum() / mask.sum())
