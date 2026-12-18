"""Give cold items factors from their text, plus a content nearest-neighbour baseline.

Ridge map (attribute-to-factor mapping, as in Gantner et al. 2010, here paired with RLS/ALS):
    B* = argmin_B ||E_warm B - V_warm||^2 + lam ||B||^2
  E_warm (n_warm x d) content features of warm items, V_warm (n_warm x k) their learned factors.
  A cold item's factors are E_cold B*, and its predicted ratings are U (E_cold B*)^T.

The intercept is not penalised (features and factors are centred first). Without it, ridge would
shrink cold-item factors toward zero, i.e. toward predicted ratings of 0 on a 1-5 scale. With it,
shrinkage goes toward the AVERAGE warm item, which is the sensible fallback when text says little.
"""
from __future__ import annotations

import numpy as np


class RidgeMap:
    def __init__(self, lam: float):
        self.lam = lam

    def fit(self, E: np.ndarray, V: np.ndarray) -> "RidgeMap":
        self.e_mean, self.v_mean = E.mean(0), V.mean(0)
        Ec, Vc = E - self.e_mean, V - self.v_mean
        n, d = Ec.shape
        if d <= n:   # primal: (d x d) system
            self.B = np.linalg.solve(Ec.T @ Ec + self.lam * np.eye(d), Ec.T @ Vc)
        else:        # dual: (n x n) system, same solution, cheaper when d > n (e.g. TF-IDF)
            self.B = Ec.T @ np.linalg.solve(Ec @ Ec.T + self.lam * np.eye(n), Vc)
        return self

    def predict(self, E: np.ndarray) -> np.ndarray:
        return (E - self.e_mean) @ self.B + self.v_mean


def content_knn_scores(E_cand: np.ndarray, E_hist: np.ndarray, R_hist: np.ndarray, n_neighbors=50):
    """Item-based content kNN ranking scores (no factor model involved).

    For candidate item j and user u:
        score(u, j) = sum_i s(j, i) (r_ui - mean_u) / sum_i |s(j, i)|
    over the user's rated history items i among j's `n_neighbors` most similar history items
    (cosine similarity of content features). Positive = similar to things the user rated above
    their own average.
    """
    sim = E_cand @ E_hist.T                                     # rows are L2-normalised -> cosine
    if n_neighbors < sim.shape[1]:
        cut = np.partition(sim, -n_neighbors, axis=1)[:, -n_neighbors][:, None]
        sim = np.where(sim >= cut, sim, 0.0)
    obs = (R_hist != 0).astype(float)
    cnt = obs.sum(1, keepdims=True)
    mu = np.divide(R_hist.sum(1, keepdims=True), cnt, out=np.zeros_like(cnt), where=cnt > 0)
    centred = (R_hist - mu) * obs
    num = centred @ sim.T                                       # (users, candidates)
    den = obs @ np.abs(sim).T
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)
