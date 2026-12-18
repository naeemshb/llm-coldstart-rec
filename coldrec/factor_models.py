"""RLS and ALS that return their factors, not just the recovered matrix.

Both follow Utilities.py in github.com/naeemshb/Randomized-matrix-recovery. The arithmetic is the
same; the differences are:
  * they return (user_factors, item_factors) so a cold item can get factors from its text later;
  * no clipping or rounding inside the fit (prediction code clips; rounding hurts ranking);
  * fit time is wall-clock seconds.

Shapes: user_factors is (n_users, k); item_factors is (n_items, k); prediction = offset + U @ V.T.

Centering (optional, `center=True`): subtract each user's mean rating before fitting and add it back
at prediction. Without it, ridge shrinks a rarely rated item's factors toward zero, which means a
predicted rating near 0 on a 1-5 scale; with it, shrinkage goes toward the user's own average.
Note that centered RLS sketches the centered matrix, so it differs from the paper's RLS.
Because a centered rating can be exactly 0, the observed mask is passed explicitly.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class Factors:
    user: np.ndarray        # (n_users, k)
    item: np.ndarray        # (n_items, k)
    fit_seconds: float
    offset: np.ndarray | None = None   # (n_users,) added back to every prediction; None = 0

    def predict(self, item: np.ndarray | None = None) -> np.ndarray:
        """Predicted ratings for the fitted items, or for other item factors (e.g. cold items)."""
        P = self.user @ (self.item if item is None else item).T
        return P if self.offset is None else P + self.offset[:, None]


def impute_random(A: np.ndarray, seed: int, mask: np.ndarray | None = None) -> np.ndarray:
    """Fill missing entries with Gaussian draws matching the observed mean and std."""
    mask = A != 0 if mask is None else mask
    obs = A[mask]
    out = A.copy()
    rng = np.random.default_rng(seed)
    out[~mask] = rng.normal(obs.mean(), obs.std(), size=(~mask).sum())
    return out


def rls_factors(A: np.ndarray, k: int, lam: float, seed: int, mask: np.ndarray | None = None) -> Factors:
    """Randomized least squares.

    1. Impute missing entries at random:            A~ = impute(A)
    2. Sketch the columns with a Gaussian S (n x k): L = A~ S          -> user factors (m x k)
    3. For each item j, ridge-regress its OBSERVED ratings on the matching rows of L:
           w_j = (L_o^T L_o + lam I)^-1 L_o^T a_o                     -> item factors (n x k)

    No iterations: one matrix product and n small k x k solves. An item with no observed ratings
    keeps w_j = 0, which is the cold-start gap this project fills.
    """
    t0 = time.perf_counter()
    mask = A != 0 if mask is None else mask
    A_imp = impute_random(A, seed, mask)
    S = np.random.default_rng(seed).normal(scale=1.0 / np.sqrt(k), size=(A.shape[1], k))
    L = A_imp @ S
    W = np.zeros((A.shape[1], k))
    I = lam * np.eye(k)
    for j in range(A.shape[1]):
        obs = mask[:, j]
        if obs.any():
            Lo = L[obs]
            W[j] = np.linalg.solve(Lo.T @ Lo + I, Lo.T @ A[obs, j])  # A == A_imp on observed entries
    return Factors(L, W, time.perf_counter() - t0)


def als_factors(A: np.ndarray, k: int, lam: float, n_iter: int, seed: int, tol=1e-2,
                mask: np.ndarray | None = None) -> Factors:
    """Alternating least squares: fix V and ridge-solve each user row, then fix U and solve each
    item row, repeat until the training MSE changes by less than `tol` or `n_iter` sweeps."""
    t0 = time.perf_counter()
    mask = A != 0 if mask is None else mask
    rng = np.random.default_rng(seed)
    m, n = A.shape
    U, V = rng.standard_normal((m, k)), rng.standard_normal((n, k))
    I = lam * np.eye(k)
    prev = None
    for _ in range(n_iter):
        for i in range(m):
            obs = mask[i]
            if obs.any():
                Vo = V[obs]
                U[i] = np.linalg.solve(Vo.T @ Vo + I, Vo.T @ A[i, obs])
        for j in range(n):
            obs = mask[:, j]
            if obs.any():
                Uo = U[obs]
                V[j] = np.linalg.solve(Uo.T @ Uo + I, Uo.T @ A[obs, j])
        err = (U @ V.T - A)[mask]
        mse = float(err @ err) / err.size
        if prev is not None and abs(prev - mse) < tol:
            break
        prev = mse
    return Factors(U, V, time.perf_counter() - t0)


def user_means(A: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Each user's mean observed rating; the global mean for a user with no ratings."""
    cnt = mask.sum(1)
    return np.where(cnt > 0, A.sum(1) / np.maximum(cnt, 1), A[mask].mean())


def fit_factor_model(name: str, A: np.ndarray, cfg: dict, seed: int, center=False) -> Factors:
    """Fit RLS or ALS on A (0 = missing). With center=True, fit A minus user means (lambda from
    cfg["rls_lambda_centered"] / cfg["als_lambda_centered"]) and store the means as the offset."""
    t0 = time.perf_counter()
    mask = A != 0
    offset = None
    if center:
        offset = user_means(A, mask)
        A = np.where(mask, A - offset[:, None], 0.0)
    suffix = "_centered" if center else ""
    if name == "RLS":
        F = rls_factors(A, cfg["k"], cfg["rls_lambda" + suffix], seed, mask)
    elif name == "ALS":
        F = als_factors(A, cfg["k"], cfg["als_lambda" + suffix], cfg["als_iter"], seed, mask=mask)
    else:
        raise ValueError(f"unknown factor model {name}")
    F.offset, F.fit_seconds = offset, time.perf_counter() - t0
    return F
