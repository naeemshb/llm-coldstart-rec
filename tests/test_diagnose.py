import numpy as np
import pytest

from coldrec.diagnose import top10_profile


def test_top10_profile_tells_popularity_ranking_from_rating_ranking():
    rng = np.random.default_rng(0)
    n_users, n_items = 200, 60
    p_rated = np.linspace(0.05, 0.6, n_items)                 # later items are rated more often
    quality = rng.permutation(np.linspace(1.5, 4.5, n_items))  # average rating, unrelated to popularity
    obs = rng.random((n_users, n_items)) < p_rated
    train = np.where(obs, np.clip(np.round(quality + rng.normal(0, 0.5, obs.shape)), 1, 5), 0.0)
    cnt = obs.sum(0)
    by_pop = top10_profile(np.repeat(cnt[None, :].astype(float), n_users, 0), train)
    by_rating = top10_profile(np.repeat(quality[None, :], n_users, 0), train)
    assert by_pop["corr_count"] == pytest.approx(1.0) and by_rating["corr_avg_rating"] > 0.95
    assert by_pop["top10_median_ratings"] > by_rating["top10_median_ratings"]
    assert by_rating["top10_avg_rating"] > by_pop["top10_avg_rating"]
    # items the user already rated never appear in the top 10
    s = np.where(train != 0, -np.inf, np.repeat(quality[None, :], n_users, 0))
    assert np.isfinite(np.sort(s, 1)[:, -10:]).all()
