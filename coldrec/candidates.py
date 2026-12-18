"""Phase 2, step 1: joint warm + cold candidate lists from the phase 1 hybrid.

Score for user u and item i (items u already rated in training are excluded):
    warm i:  rating predicted by centered ALS          + alpha * log(1 + training rating count)
    cold i:  rating predicted from MiniLM-mapped factors + alpha * text-predicted log-popularity
The top 50 by this score is the candidate list every reranker reorders. With `cold_slots`, the list
is the top (50 - cold_slots) warm items plus the top `cold_slots` cold items, merged in score order. Plain ALS could never
propose a cold item, so without the text map the LLM would never see one.

Everything is tuned on pseudo-cold warm items exactly as in phase 1 (map lambda by rating MSE,
alpha by NDCG@10). Ground truth for reranking = held-out warm ratings + all cold ratings.

Ridge shrinks predicted cold factors and text-predicted popularity, so cold items may be under-ranked
against warm items whose popularity is known. `describe` reports the cold share of the lists, recall of
the lists, and NDCG@10 counted on warm and on cold items separately.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .coldstart import RidgeMap, fit_text_popularity, tune_map_and_alpha
from .factor_models import fit_factor_model
from .metrics import per_user_ranking
from .split import ColdSplit, pseudo_cold_split


@dataclass
class Candidates:
    items: np.ndarray        # (n_users, n) column indices into R, best first
    scores: np.ndarray       # (n_users, n) hybrid scores
    popularity: np.ndarray   # (n_users, n) popularity term alone (known for warm, text-predicted for cold)
    is_cold: np.ndarray      # (n_users, n) bool
    truth: np.ndarray        # (n_users, n) held-out rating of each candidate, 0 if none
    n_relevant: np.ndarray   # (n_users,) relevant held-out items of the user, in the list or not
    meta: dict = field(default_factory=dict)


def build_candidates(sp: ColdSplit, E: np.ndarray, cfg: dict, seed: int, n=50, cold_slots: int | None = None,
                     factor_model="ALS") -> Candidates:
    W, C = sp.warm_items, sp.cold_items
    fit_items, val_items = pseudo_cold_split(W, cfg["pseudo_cold_frac"], seed)
    logpop = np.log1p((sp.train != 0).sum(0).astype(float))

    lam_pop, pop_val = fit_text_popularity(E, logpop, fit_items, val_items, cfg["map_lambdas"])
    pop_cold = RidgeMap(lam_pop).fit(E[W], logpop[W, None]).predict(E[C])[:, 0]

    Fv = fit_factor_model(factor_model, sp.train[:, fit_items], cfg, seed, center=True)
    lam_map, alpha, _ = tune_map_and_alpha(Fv, E, fit_items, val_items, sp.train[:, val_items], pop_val,
                                           cfg["map_lambdas"], cfg["pop_alphas"])
    F = fit_factor_model(factor_model, sp.train[:, W], cfg, seed, center=True)
    V_cold = RidgeMap(lam_map).fit(E[W], F.item).predict(E[C])

    m, n_items = sp.train.shape
    pop = np.zeros(n_items)
    pop[W], pop[C] = logpop[W], pop_cold
    rating = np.zeros((m, n_items))
    rating[:, W], rating[:, C] = F.predict(), F.predict(V_cold)
    score = rating + alpha * pop[None, :]
    score[sp.train != 0] = -np.inf                       # never recommend what the user already rated
    outside = np.ones(n_items, bool)                     # items in neither group (only in a nested
    outside[W], outside[C] = False, False                # validation split) are never candidates
    score[:, outside] = -np.inf

    cold_mask = np.zeros(n_items, bool)
    cold_mask[C] = True
    if cold_slots is None:
        top = np.argpartition(-score, n - 1, axis=1)[:, :n]
    else:   # reserve slots: best warm items and best cold items, each ranked within its own group
        warm_s, cold_s = np.where(cold_mask, -np.inf, score), np.where(cold_mask, score, -np.inf)
        top = np.concatenate([np.argpartition(-warm_s, n - cold_slots - 1, axis=1)[:, :n - cold_slots],
                              np.argpartition(-cold_s, cold_slots - 1, axis=1)[:, :cold_slots]], axis=1)
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(score, top, 1), axis=1, kind="stable"), 1)
    truth_full = sp.warm_test + sp.cold_test
    return Candidates(
        items=top, scores=np.take_along_axis(score, top, 1), popularity=pop[top], is_cold=cold_mask[top],
        truth=np.take_along_axis(truth_full, top, 1), n_relevant=(truth_full >= 4).sum(1),
        meta=dict(seed=seed, n=n, cold_slots=cold_slots, factor_model=factor_model, map_lambda=lam_map, pop_lambda=lam_pop,
                  alpha=alpha, factor_fit_s=F.fit_seconds))


def rerank_metrics(c: Candidates, scores: np.ndarray, k=10) -> dict:
    """NDCG@k / Recall@k of a reordering (`scores`, same shape as c.items) of the candidate lists,
    counting all relevant items, then only warm ones, then only cold ones. Relevance is judged inside
    the list: a reranker cannot recover items the generator missed (see `describe` for list recall)."""
    out = {}
    for name, keep in [("all", None), ("warm", ~c.is_cold), ("cold", c.is_cold)]:
        truth = c.truth if keep is None else np.where(keep, c.truth, 0)
        ndcg, rec, scored = per_user_ranking(scores, truth, k=k)
        mean = (lambda x: float(x.mean())) if len(scored) else (lambda x: float("nan"))
        out[f"ndcg{k}_{name}"], out[f"recall{k}_{name}"], out[f"users_{name}"] = mean(ndcg), mean(rec), len(scored)
    return out


def describe(c: Candidates) -> dict:
    """Candidate-list statistics (all users with at least one relevant held-out item)."""
    users = c.n_relevant > 0
    hits = (c.truth >= 4).sum(1)
    return dict(users=int(users.sum()),
                cold_share=float(c.is_cold[users].mean()),
                users_with_any_cold=float(c.is_cold[users].any(1).mean()),
                list_recall=float((hits[users] / c.n_relevant[users]).mean()),
                **{f"hybrid_{k}": v for k, v in rerank_metrics(subset(c, users), subset(c, users).scores).items()})


def subset(c: Candidates, users) -> Candidates:
    return Candidates(c.items[users], c.scores[users], c.popularity[users], c.is_cold[users],
                      c.truth[users], c.n_relevant[users], c.meta)
