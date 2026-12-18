import numpy as np

from coldrec.coldstart import RidgeMap, content_knn_scores


def test_ridge_map_recovers_linear_map_primal_and_dual():
    rng = np.random.default_rng(0)
    for d in (5, 80):                                  # d < n (primal) and d > n (dual)
        E = rng.standard_normal((40, d))
        B = rng.standard_normal((d, 3))
        V = E @ B + 2.0                                # intercept 2
        m = RidgeMap(1e-8).fit(E, V)
        assert np.allclose(m.predict(E), V, atol=1e-4)


def test_ridge_map_shrinks_toward_mean_item():
    rng = np.random.default_rng(1)
    E, V = rng.standard_normal((50, 4)), rng.standard_normal((50, 3)) + 5
    pred = RidgeMap(1e12).fit(E, V).predict(rng.standard_normal((7, 4)))
    assert np.allclose(pred, V.mean(0), atol=1e-6)


def test_content_knn_prefers_items_like_the_users_favourites():
    E_hist = np.array([[1, 0], [0, 1]], float)          # two history items
    E_cand = np.array([[1, 0], [0, 1]], float)          # one candidate like each
    R_hist = np.array([[5, 1]], float)                  # user loved item 0, disliked item 1
    s = content_knn_scores(E_cand, E_hist, R_hist, n_neighbors=1)
    assert s[0, 0] > 0 > s[0, 1]
