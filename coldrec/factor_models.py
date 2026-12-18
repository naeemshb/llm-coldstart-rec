"""RLS and ALS that return their factors, not just the recovered matrix.

Both follow Utilities.py in github.com/naeemshb/Randomized-matrix-recovery. The arithmetic is the
same; the differences are:
  * they return (user_factors, item_factors) so a cold item can get factors from its text later;
  * no clipping or rounding inside the fit (prediction code clips; rounding hurts ranking);
  * fit time is wall-clock seconds.

Shapes: user_factors is (n_users, k); item_factors is (n_items, k); prediction = U @ V.T.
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

    def predict(self) -> np.ndarray:
        return self.user @ self.item.T


def impute_random(A: np.ndarray, seed: int) -> np.ndarray:
    """Fill missing entries (0) with Gaussian draws matching the observed mean and std."""
    mask = A != 0
    obs = A[mask]
    out = A.copy()
    rng = np.random.default_rng(seed)
    out[~mask] = rng.normal(obs.mean(), obs.std(), size=(~mask).sum())
    return out


def rls_factors(A: np.ndarray, k: int, lam: float, seed: int) -> Factors:
    """Randomized least squares.

    1. Impute missing entries at random:            A~ = impute(A)
    2. Sketch the columns with a Gaussian S (n x k): L = A~ S          -> user factors (m x k)
    3. For each item j, ridge-regress its OBSERVED ratings on the matching rows of L:
           w_j = (L_o^T L_o + lam I)^-1 L_o^T a_o                     -> item factors (n x k)

    No iterations: one matrix product and n small k x k solves. An item with no observed ratings
    keeps w_j = 0, which is the cold-start gap this project fills.
    """
    t0 = time.perf_counter()
    mask = A != 0
    A_imp = impute_random(A, seed)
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


def als_factors(A: np.ndarray, k: int, lam: float, n_iter: int, seed: int, tol=1e-2) -> Factors:
    """Alternating least squares: fix V and ridge-solve each user row, then fix U and solve each
    item row, repeat until the training MSE changes by less than `tol` or `n_iter` sweeps."""
    t0 = time.perf_counter()
    mask = A != 0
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


def fit_factor_model(name: str, A: np.ndarray, cfg: dict, seed: int) -> Factors:
    if name == "RLS":
        return rls_factors(A, cfg["k"], cfg["rls_lambda"], seed)
    if name == "ALS":
        return als_factors(A, cfg["k"], cfg["als_lambda"], cfg["als_iter"], seed)
    raise ValueError(f"unknown factor model {name}")
