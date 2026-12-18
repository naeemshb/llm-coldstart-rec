"""Phase 2 experiment: rerank the same candidate lists several ways and measure quality and cost.

    python -m coldrec.phase2 --seed 0 --n-train 30000 --n-eval-users 1000

Orders compared on identical lists (40 warm + 10 cold candidates per user from the phase 1 hybrid):
  hybrid      the generator's own order (centered ALS + MiniLM map + text popularity)
  popularity  known log-popularity for warm items, text-predicted for cold items
  random      a lower reference
  llm-base    the untuned instruction model's Yes-minus-No logit
  llm-lora    the same model after one epoch of LoRA on warm training ratings only
Metrics: NDCG@10 / Recall@10 inside the list, counting all, warm-only and cold-only relevant items,
with 95% bootstrap CIs over users. Costs: training time, trainable parameters, peak memory,
seconds per user to rerank.

Stages are cached in the output folder (candidates, scores, adapter), so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .candidates import build_candidates, describe, subset
from .data import load_movielens_1m
from .embed import compute_features
from .examples import (add_unrated_negatives, build_training_examples, check_examples, eval_histories,
                       split_examples_by_user)
from .metrics import bootstrap_ci, per_user_ranking
from .run import COMMON, CONFIGS, environment_info
from .split import make_cold_split, pseudo_cold_split


def per_user_metrics(c, scores) -> dict:
    """Per-user NDCG@10 / Recall@10 arrays, keyed "ndcg10_all", "recall10_cold", ... The users behind
    each array depend only on the ground truth, so two orders of the same lists give paired arrays."""
    out = {}
    for name, keep in [("all", None), ("warm", ~c.is_cold), ("cold", c.is_cold)]:
        truth = c.truth if keep is None else np.where(keep, c.truth, 0)
        ndcg, rec, _ = per_user_ranking(scores, truth)
        out[f"ndcg10_{name}"], out[f"recall10_{name}"] = ndcg, rec
    # NDCG@10 on cold items in the mixed list mostly counts how many cold items reach the top 10
    # (exposure). Two separate questions instead:
    #  * coldonly: keep only the user's cold candidates and rank those among themselves (NDCG@5).
    #    Every order shows the same cold items here, so this is ranking quality alone.
    #  * ncold10: how many cold items the order puts in the top 10 of the mixed list (exposure alone).
    out["ndcg5_coldonly"] = per_user_ranking(scores, c.truth, exclude=~c.is_cold, k=5)[0]
    out["ncold10_list"] = per_user_ranking(scores, np.where(c.is_cold, 5.0, 0.0))[1] * c.is_cold.sum(1)
    return out


def order_metrics(c, scores, seed, n_boot=1000) -> dict:
    out = {}
    for key, v in per_user_metrics(c, scores).items():
        metric, name = key.split("_")
        p, lo, hi = bootstrap_ci(v, n_boot=n_boot, seed=seed) if len(v) else (np.nan,) * 3
        out.update({key: p, f"{key}_lo": lo, f"{key}_hi": hi})
        out[f"users_{name}"] = len(v)
    return out


def prepare(data_dir, seed, n_candidates, cold_slots, history_len, n_eval_users, log=print) -> dict:
    """Data, split, candidate lists and the evaluation users of a phase 2 run. Deterministic in its
    arguments, so the analysis scripts (significance, blend) rebuild exactly the lists a run scored."""
    cfg = {**COMMON, **CONFIGS["movielens-1m"]}
    ds = load_movielens_1m(data_dir)
    sp = make_cold_split(ds.R, cfg["cold_frac"], cfg["warm_test_frac"], seed)
    E, _ = compute_features("minilm", ds.items)
    t0 = time.perf_counter()
    cand = build_candidates(sp, E, cfg, seed, n=n_candidates, cold_slots=cold_slots)
    cand_s = time.perf_counter() - t0
    cand_stats = describe(cand)
    log(f"candidates built in {cand_s:.1f}s: cold share {cand_stats['cold_share']:.2f}, "
        f"list recall {cand_stats['list_recall']:.3f}")
    # evaluation users: a random sample of users with >= 1 relevant item inside their list
    has_rel = np.flatnonzero((cand.truth >= 4).any(1))
    users = np.sort(np.random.default_rng(seed).choice(has_rel, min(n_eval_users, len(has_rel)), replace=False))
    hist = eval_histories(ds.ratings, sp, users, history_len)
    assert all(len(hist.get(u, [])) > 0 for u in users), "an evaluation user has no liked training item"
    return dict(cfg=cfg, ds=ds, sp=sp, E=E, cand=cand, cand_s=cand_s, cand_stats=cand_stats, users=users,
                c=subset(cand, users), hist=hist)


def implicit_examples(ds, sp, n_train, history_len, seed):
    """Run 2 training data. Returns (train, seen-user validation, unseen-title validation, held titles).
    10% of warm titles are held out entirely (never a target, never in a history) to measure how the
    tuned model treats titles it has not seen, the situation of a cold item; 5% of users are held out
    of training (`seen` holds all their examples)."""
    fit_items, held = pseudo_cold_split(sp.warm_items, 0.1, seed)
    ex = build_training_examples(ds.ratings, sp, int(n_train / 1.63), history_len, seed=seed, exclude_items=held)
    ex = add_unrated_negatives(ex, sp, fit_items, seed=seed)
    tr, seen = split_examples_by_user(ex, 0.05, seed=seed)
    unseen = build_training_examples(ds.ratings, sp, 1300, history_len, seed=seed + 1, only_items=held)
    unseen = add_unrated_negatives(unseen, sp, held, seed=seed)
    return tr, seen, unseen, held


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--data-dir", default="data/ml-1m")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-candidates", type=int, default=50)
    ap.add_argument("--cold-slots", type=int, default=10)
    ap.add_argument("--history-len", type=int, default=10)
    ap.add_argument("--n-train", type=int, default=30000)
    ap.add_argument("--n-eval-users", type=int, default=1000)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--stages", nargs="+", default=["base", "lora"], choices=["base", "lora"])
    ap.add_argument("--objective", choices=["rated", "implicit"], default="rated",
                    help="rated: liked vs disliked among rated movies (run 1). implicit: liked vs disliked "
                         "OR never rated, with 10%% of warm titles held out as unseen-title validation")
    ap.add_argument("--base-from", help="folder whose cached untuned-model scores to reuse (same seed)")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    out = args.out or os.path.join("results", "phase2", args.model.split("/")[-1],
                                   f"seed{args.seed}" + ("-implicit" if args.objective == "implicit" else ""))
    os.makedirs(out, exist_ok=True)
    if args.base_from:
        import shutil
        for f in ("scores_llm_base.npy", "cost_llm_base.json"):
            if not os.path.exists(os.path.join(out, f)):
                shutil.copy(os.path.join(args.base_from, f), out)
    log = lambda s: print(s, flush=True)
    started = datetime.now(timezone.utc).isoformat()

    # ---- data, candidates, evaluation users ------------------------------------------------
    P = prepare(args.data_dir, args.seed, args.n_candidates, args.cold_slots, args.history_len,
                args.n_eval_users, log)
    cfg, ds, sp, cand, cand_s, cand_stats, users, c, hist = (P[k] for k in (
        "cfg", "ds", "sp", "cand", "cand_s", "cand_stats", "users", "c", "hist"))

    # "random" is a constant score: the tie-aware metric then returns the exact expected value of a
    # uniformly random order, with no sampling noise.
    orders = {"hybrid": c.scores, "popularity": c.popularity, "random": np.zeros(c.scores.shape)}
    ran_model = False
    costs = {"hybrid": dict(fit_seconds=cand_s)}

    # ---- untuned LLM -------------------------------------------------------------------------
    from .llm import LLMReranker, evaluate_sets, add_lora, train_lora
    rr = None
    base_path = os.path.join(out, "scores_llm_base.npy")
    if "base" in args.stages:
        if os.path.exists(base_path):
            orders["llm-base"] = np.load(base_path)
            costs["llm-base"] = json.load(open(os.path.join(out, "cost_llm_base.json")))
        else:
            rr, ran_model = LLMReranker(args.model, ds.items), True
            log(f"scoring {len(users)} users x {args.n_candidates} candidates with the untuned model")
            s, per_user = rr.score_lists(hist, users, cand.items, log)
            np.save(base_path, s)
            costs["llm-base"] = dict(seconds_per_user=per_user)
            json.dump(costs["llm-base"], open(os.path.join(out, "cost_llm_base.json"), "w"))
            orders["llm-base"] = s

    # ---- LoRA --------------------------------------------------------------------------------
    lora_path = os.path.join(out, "scores_llm_lora.npy")
    if "lora" in args.stages:
        if os.path.exists(lora_path):
            orders["llm-lora"] = np.load(lora_path)
            costs["llm-lora"] = json.load(open(os.path.join(out, "cost_llm_lora.json")))
        else:
            if args.objective == "rated":
                ex = build_training_examples(ds.ratings, sp, args.n_train, args.history_len, seed=args.seed)
                check_examples(ex, sp, ds.ratings)
                tr, va = split_examples_by_user(ex, 0.05, seed=args.seed)
                va = va.sample(n=min(1000, len(va)), random_state=args.seed)
            else:
                tr, seen, unseen, _ = implicit_examples(ds, sp, args.n_train, args.history_len, args.seed)
                check_examples(pd.concat([tr, seen]), sp, ds.ratings)
                check_examples(unseen, sp, ds.ratings)
                va = {"seen": seen.sample(n=min(1000, len(seen)), random_state=args.seed),
                      "unseen": unseen.sample(n=min(1000, len(unseen)), random_state=args.seed)}
                log(f"example kinds: {tr.kind.value_counts().to_dict()}")
            n_va = len(va) if isinstance(va, pd.DataFrame) else {k: len(v) for k, v in va.items()}
            log(f"LoRA training: {len(tr)} examples ({tr.label.mean():.2f} positive), validation {n_va}")
            rr = rr or LLMReranker(args.model, ds.items)
            ran_model = True
            lora_info = add_lora(rr, r=args.lora_r, alpha=2 * args.lora_r)
            cost, train_log = train_lora(rr, tr, va, lr=args.lr, seed=args.seed, log=log)
            train_log.to_csv(os.path.join(out, "train_log.csv"), index=False)
            rr.model.save_pretrained(os.path.join(out, "adapter"))
            log(f"scoring {len(users)} users with the LoRA model")
            s, per_user = rr.score_lists(hist, users, cand.items, log)
            np.save(lora_path, s)
            costs["llm-lora"] = dict(**lora_info, **cost, seconds_per_user=per_user,
                                     final_val=evaluate_sets(rr, va), objective=args.objective)
            json.dump(costs["llm-lora"], open(os.path.join(out, "cost_llm_lora.json"), "w"), indent=2)
            orders["llm-lora"] = s

    # ---- metrics -------------------------------------------------------------------------------
    rows = [dict(order=k, **order_metrics(c, v, args.seed)) for k, v in orders.items()]
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "rerank_metrics.csv"), index=False)
    lines = [f"## Phase 2 reranking: {args.model}, seed {args.seed}\n",
             f"{len(users)} evaluation users, {args.n_candidates} candidates each ({args.cold_slots} cold). "
             f"95% bootstrap CI over users; relevance judged inside the list; tied scores share their rank "
             f"positions (expected value over random tie-breaking). `random` is the exact expectation of a "
             f"random order.\n",
             "Mixed list of all candidates:\n",
             "| Order | NDCG@10 all | NDCG@10 warm | Recall@10 all | Cold items in the top 10 |", "|---|---|---|---|---|"]
    ci = lambda r, m, f=".4f": f"{r[m]:{f}} [{r[m + '_lo']:{f}}, {r[m + '_hi']:{f}}]"
    for _, r in res.iterrows():
        lines.append(f"| {r.order} | {ci(r, 'ndcg10_all')} | {ci(r, 'ndcg10_warm')} | {ci(r, 'recall10_all')} "
                     f"| {r.ncold10_list:.2f} |")
    lines += ["", f"Cold items. `NDCG@5 among cold candidates` ranks each user's {args.cold_slots} cold candidates "
              f"among themselves, so every order shows the same cold items and only their order counts "
              f"({int(res.users_coldonly.iloc[0])} users with a relevant cold candidate). `NDCG@10 cold in the mixed "
              f"list` also depends on how many cold items an order lets into the top 10, so it mostly measures "
              f"exposure: a random order scores well on it.\n",
              "| Order | NDCG@5 among cold candidates | NDCG@10 cold in the mixed list |", "|---|---|---|"]
    for _, r in res.iterrows():
        lines.append(f"| {r.order} | {ci(r, 'ndcg5_coldonly')} | {ci(r, 'ndcg10_cold')} |")
    lines += ["", "Candidate lists (all users): " + json.dumps({k: round(float(v), 4) for k, v in cand_stats.items()}),
              "", "Costs: " + json.dumps(costs, default=float, indent=1)]
    md = "\n".join(lines) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(md)
    info_path = os.path.join(out, "run_info.json")
    info = dict(args=vars(args), config=cfg, candidates=cand.meta, candidate_stats=cand_stats, costs=costs,
                started=started, finished=datetime.now(timezone.utc).isoformat(), environment=environment_info())
    if not ran_model and os.path.exists(info_path):
        # Metrics recomputed from cached scores: keep the record of the run that produced the scores.
        old = json.load(open(info_path))
        info = {**old, "candidate_stats": cand_stats,
                "metrics_recomputed": dict(at=info["finished"], git_commit=info["environment"].get("git_commit"),
                                           git_dirty=info["environment"].get("git_dirty"))}
    json.dump(info, open(info_path, "w"), indent=2, default=float)
    log(md)


if __name__ == "__main__":
    main()
