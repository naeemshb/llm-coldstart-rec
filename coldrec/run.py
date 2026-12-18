"""Phase 1 experiment: one command from raw data to the results table.

    python -m coldrec.run --dataset synthetic
    python -m coldrec.run --dataset movielens-1m --data-dir data/ml-1m

For every split seed:
  1. cold-item split (20% of items cold, 10% of warm ratings held out), leakage checked;
  2. for each factor model (RLS, ALS):
       a. tune the ridge-map lambda on pseudo-cold warm items (a separate fit without their columns),
       b. fit on all warm columns, evaluate on held-out warm ratings (sanity check),
       c. map each content feature to factors for the cold items, evaluate on cold ratings;
  3. baselines: global / user mean (rating error), random and content kNN (cold ranking),
     popularity (warm ranking).
Writes results_raw.csv (one row per seed and method, with bootstrap CIs over users), summary.csv
(mean and std over seeds), summary.md, paired.md / paired.csv (per-seed differences between methods,
see paired.py) and run_info.json (config, versions, hardware).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .coldstart import RidgeMap, content_knn_scores, fit_text_popularity, tune_map_and_alpha
from .data import load_movielens_1m, make_synthetic
from .embed import compute_features
from .factor_models import fit_factor_model
from .metrics import bootstrap_ci, per_user_error_rate, per_user_ranking, per_user_squared_error
from .split import make_cold_split, pseudo_cold_split

CONFIGS = {
    # Settings tuned in the RLS paper for MovieLens-1M (k=25 is the middle of {17, 25, 35}).
    # The *_centered lambdas come from `python -m coldrec.tune` (results/movielens-1m-tuning/tuning.csv):
    # chosen on a validation fold of seed 0's training ratings, never on test ratings.
    "movielens-1m": dict(n_seeds=20, extra_k=[17], k=25, rls_lambda=45000, als_lambda=23, als_iter=30,
                         rls_lambda_centered=100000, als_lambda_centered=23,
                         features=["genre", "tfidf", "minilm"]),
    # Synthetic data is smaller, so RLS's Gram matrices are smaller and lambda scales down with them.
    "synthetic": dict(k=25, rls_lambda=3000, als_lambda=5, als_iter=30, rls_lambda_centered=300, als_lambda_centered=5,
                      features=["genre", "tfidf"],
                      synthetic=dict(n_users=600, n_items=400, rank=8, density=0.08)),
}
COMMON = dict(cold_frac=0.2, warm_test_frac=0.1, pseudo_cold_frac=0.1,
              map_lambdas=[float(x) for x in 10.0 ** np.arange(-5, 5.01, 0.5)],
              pop_alphas=[0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0],
              knn_neighbors=50, n_boot=1000, factor_models=["RLS", "ALS"])


def evaluate(scores, truth, exclude=None, rank=True, boot_seed=0, n_boot=1000):
    """MSE and top-10 metrics with bootstrap CIs. Returns a flat dict."""
    out = {}
    s, c = per_user_squared_error(scores, truth)
    keep = c > 0
    out["mse"], out["mse_lo"], out["mse_hi"] = bootstrap_ci(s[keep], c[keep], n_boot, seed=boot_seed)
    e, c = per_user_error_rate(scores, truth)       # the RLS paper's metric, see metrics.py
    out["er"], out["er_lo"], out["er_hi"] = bootstrap_ci(e[keep], c[keep], n_boot, seed=boot_seed)
    if rank:
        ndcg, rec, users = per_user_ranking(scores, truth, exclude)
        out["ndcg10"], out["ndcg10_lo"], out["ndcg10_hi"] = bootstrap_ci(ndcg, n_boot=n_boot, seed=boot_seed)
        out["recall10"], out["recall10_lo"], out["recall10_hi"] = bootstrap_ci(rec, n_boot=n_boot, seed=boot_seed)
        out["n_users_ranked"] = len(users)
    return out


def ranking_only(scores, truth, exclude=None, boot_seed=0, n_boot=1000):
    ndcg, rec, users = per_user_ranking(scores, truth, exclude)
    out = {}
    out["ndcg10"], out["ndcg10_lo"], out["ndcg10_hi"] = bootstrap_ci(ndcg, n_boot=n_boot, seed=boot_seed)
    out["recall10"], out["recall10_lo"], out["recall10_hi"] = bootstrap_ci(rec, n_boot=n_boot, seed=boot_seed)
    out["n_users_ranked"] = len(users)
    return out


def run_seed(ds, feats, cfg, seed, log):
    rows = []
    sp = make_cold_split(ds.R, cfg["cold_frac"], cfg["warm_test_frac"], seed)
    W, C = sp.warm_items, sp.cold_items
    train_w = sp.train[:, W]
    warm_truth, cold_truth = sp.warm_test[:, W], sp.cold_test[:, C]
    warm_seen = train_w != 0                       # excluded from warm ranking
    nb = cfg["n_boot"]

    def add(section, method, feature, metrics, **extra):
        rows.append(dict(seed=seed, section=section, method=method, feature=feature, **metrics, **extra))

    # ---- baselines -------------------------------------------------------------------------
    obs = train_w != 0
    gmean = train_w[obs].mean()
    cnt = obs.sum(1)
    umean = np.where(cnt > 0, train_w.sum(1) / np.maximum(cnt, 1), gmean)
    m = ds.R.shape[0]
    for name, val in [("global mean", np.full(m, gmean)), ("user mean", umean)]:
        for section, truth in [("warm", warm_truth), ("cold", cold_truth)]:
            pred = np.repeat(val[:, None], truth.shape[1], 1)
            add(section, name, "-", evaluate(pred, truth, rank=False, boot_seed=seed, n_boot=nb))
    pop = np.repeat(obs.sum(0)[None, :].astype(float), m, 0)
    add("warm", "popularity", "-", ranking_only(pop, warm_truth, warm_seen, seed, nb))
    rnd = np.zeros(cold_truth.shape)   # all tied: the tie-aware metric gives the exact expectation of a random order
    add("cold", "random", "-", ranking_only(rnd, cold_truth, None, seed, nb))
    for f, (E, _) in feats.items():
        t0 = time.perf_counter()
        sc = content_knn_scores(E[C], E[W], train_w, cfg["knn_neighbors"])
        add("cold", "content kNN", f, ranking_only(sc, cold_truth, None, seed, nb),
            fit_s=time.perf_counter() - t0)

    # ---- popularity references for cold ranking ---------------------------------------------
    # Is the text map learning taste, or just which cold items will be popular? Two references:
    #  * text popularity: ridge from item text to log(1 + training rating count) of warm items,
    #    the same score for every user (non-personalised). Lambda chosen on pseudo-cold items.
    #  * oracle popularity: the cold items' TRUE rating counts. It uses test data, so it is a
    #    reference for how much popularity alone can score, never a method.
    fit_items, val_items = pseudo_cold_split(W, cfg["pseudo_cold_frac"], seed)
    logpop = np.log1p((sp.train != 0).sum(0).astype(float))      # zero for cold items
    pop_val, pop_cold = {}, {}       # text-predicted popularity, reused by the combined score below
    for f, (E, _) in feats.items():
        lam, pop_val[f] = fit_text_popularity(E, logpop, fit_items, val_items, cfg["map_lambdas"])
        t0 = time.perf_counter()
        p = pop_cold[f] = RidgeMap(lam).fit(E[W], logpop[W, None]).predict(E[C])[:, 0]
        add("cold", "text popularity", f,
            ranking_only(np.repeat(p[None, :], m, 0), cold_truth, None, seed, nb),
            fit_s=time.perf_counter() - t0, map_lambda=lam)
    true_pop = (cold_truth != 0).sum(0).astype(float)
    add("cold", "oracle popularity (uses test)", "-",
        ranking_only(np.repeat(true_pop[None, :], m, 0), cold_truth, None, seed, nb))

    # ---- factor models + ridge map ---------------------------------------------------------
    for fm in cfg["factor_models"]:
        # (a) choose lambda per feature on pseudo-cold items, never on the test-cold items
        Fv = fit_factor_model(fm, sp.train[:, fit_items], cfg, seed, cfg["center"])
        val_truth = sp.train[:, val_items]
        best, alpha = {}, {}
        for f, (E, _) in feats.items():
            # map lambda by rating MSE, and the weight alpha of text popularity in the combined
            # ranking score (predicted rating + alpha * predicted log-popularity) by NDCG@10,
            # both on the pseudo-cold items
            best[f], alpha[f], val_mse = tune_map_and_alpha(Fv, E, fit_items, val_items, val_truth, pop_val[f],
                                                            cfg["map_lambdas"], cfg["pop_alphas"])
            if best[f] in (cfg["map_lambdas"][0], cfg["map_lambdas"][-1]):
                log(f"    WARNING: {fm}/{f} picked the edge of the lambda grid")
            log(f"    seed {seed} {fm}/{f}: lambda={best[f]:g} (val MSE {val_mse:.4f})")

        # (b) fit on all warm items; sanity check on held-out warm ratings
        F = fit_factor_model(fm, train_w, cfg, seed, cfg["center"])
        add("warm", fm, "-", evaluate(F.predict(), warm_truth, warm_seen, boot_seed=seed, n_boot=nb),
            fit_s=F.fit_seconds)

        # The RLS paper reports MovieLens-1M at k = 17; refit at the paper's rank for the warm table only.
        for k in cfg.get("extra_k", []):
            Fk = fit_factor_model(fm, train_w, {**cfg, "k": k}, seed, cfg["center"])
            add("warm", f"{fm} (k={k})", "-", evaluate(Fk.predict(), warm_truth, warm_seen, boot_seed=seed, n_boot=nb),
                fit_s=Fk.fit_seconds)

        # Cold fallback with no content: every cold item gets the mean warm-item factor
        # (the lambda -> infinity limit of the map). Its ranking is all ties, so only MSE is reported.
        pred = np.repeat(F.predict(F.item.mean(0, keepdims=True)), len(C), 1)
        add("cold", fm, "none (mean item)", evaluate(pred, cold_truth, rank=False, boot_seed=seed, n_boot=nb),
            fit_s=F.fit_seconds)

        # (c) map text features to factors for cold items
        for f, (E, feat_s) in feats.items():
            t0 = time.perf_counter()
            V_cold = RidgeMap(best[f]).fit(E[W], F.item).predict(E[C])
            map_s = time.perf_counter() - t0
            P = F.predict(V_cold)
            # Diagnostic only (uses test counts): how closely does the item's average predicted
            # score follow its true popularity? Near 1 means the ranking is mostly popularity.
            pop_corr = spearmanr(P.mean(0), true_pop).statistic
            add("cold", f"{fm} + map", f, evaluate(P, cold_truth, boot_seed=seed, n_boot=nb),
                fit_s=F.fit_seconds + map_s, factor_s=F.fit_seconds, map_s=map_s, feature_s=feat_s,
                map_lambda=best[f], pop_corr=pop_corr)
            # Taste (predicted rating) plus text-predicted popularity. Ranking only: the popularity
            # term shifts scores off the rating scale, so MSE is not meaningful here.
            add("cold", f"{fm} + map + text pop", f,
                ranking_only(P + alpha[f] * pop_cold[f][None, :], cold_truth, None, seed, nb),
                pop_alpha=alpha[f])
        log(f"  seed {seed} {fm} done (fit {F.fit_seconds:.1f}s)")
    return rows


def summarise(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = [c for c in ["mse", "er", "ndcg10", "recall10", "fit_s", "pop_corr"] if c in raw]
    g = raw.groupby(["section", "method", "feature"], sort=False)[metrics]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std"))
    out["n_seeds"] = g.size()
    return out.reset_index()


def to_markdown(summary: pd.DataFrame) -> str:
    def cell(r, m, fmt):
        v = r.get(f"{m}_mean")
        return "" if pd.isna(v) else f"{v:{fmt}} ± {r[f'{m}_std']:{fmt}}"
    lines = []
    for section in ["cold", "warm"]:
        s = summary[summary.section == section]
        lines += [f"\n### {section.capitalize()} items\n",
                  "| Method | Feature | MSE | Error rate (paper) | NDCG@10 | Recall@10 | Fit time (s) | Popularity corr. |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in s.iterrows():
            lines.append(f"| {r.method} | {r.feature} | {cell(r, 'mse', '.4f')} | {cell(r, 'er', '.4f')} | {cell(r, 'ndcg10', '.4f')} "
                         f"| {cell(r, 'recall10', '.4f')} | {cell(r, 'fit_s', '.2f')} | {cell(r, 'pop_corr', '.2f')} |")
    return "\n".join(lines) + "\n"


def environment_info() -> dict:
    pkgs = {}
    for p in ["numpy", "scipy", "pandas", "scikit-learn", "torch", "sentence-transformers", "transformers"]:
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    info = dict(python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(),
                packages=pkgs)
    try:
        if sys.platform == "darwin":
            info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            info["memory_gb"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2**30
        info["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                                     stderr=subprocess.DEVNULL).strip()
        info["git_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain", "--", ".", ":!results"], text=True).strip())
    except Exception:
        pass
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(CONFIGS), default="synthetic")
    ap.add_argument("--data-dir", default="data/ml-1m")
    ap.add_argument("--seeds", type=int, nargs="+",
                    help="split seeds (default: 0..n_seeds-1 of the dataset's config: 20 for MovieLens-1M, "
                         "because the spread between splits is larger than most gaps between methods)")
    ap.add_argument("--features", nargs="+", help="override the dataset's default feature list")
    ap.add_argument("--models", nargs="+", choices=["RLS", "ALS"], help="override the factor models")
    ap.add_argument("--center", action="store_true",
                    help="subtract user means before RLS/ALS (differs from the paper's RLS)")
    ap.add_argument("--out", help="output folder (default results/<dataset>[-centered])")
    args = ap.parse_args(argv)

    cfg = {**COMMON, **CONFIGS[args.dataset]}
    if args.features:
        cfg["features"] = args.features
    if args.models:
        cfg["factor_models"] = args.models
    cfg["center"] = args.center
    args.seeds = args.seeds or list(range(cfg.get("n_seeds", 5)))
    out = args.out or os.path.join("results", args.dataset + ("-centered" if args.center else ""))
    os.makedirs(out, exist_ok=True)
    log = lambda s: print(s, flush=True)

    started = datetime.now(timezone.utc).isoformat()
    ds = make_synthetic(**cfg["synthetic"]) if args.dataset == "synthetic" else load_movielens_1m(args.data_dir)
    log(f"{ds.name}: {ds.R.shape[0]} users x {ds.R.shape[1]} items, {int((ds.R != 0).sum()):,} ratings")
    feats = {f: compute_features(f, ds.items) for f in cfg["features"]}
    for f, (E, s) in feats.items():
        log(f"  feature {f}: dim {E.shape[1]}, {s:.2f}s")

    rows = []
    for seed in args.seeds:
        rows += run_seed(ds, feats, cfg, seed, log)
    raw = pd.DataFrame(rows)
    summary = summarise(raw)
    raw.to_csv(os.path.join(out, "results_raw.csv"), index=False)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    variant = ("centered: user means subtracted before RLS/ALS, so this RLS differs from the paper's"
               if args.center else "uncentered: RLS and ALS as in the paper")
    md = (f"## Phase 1 results: {ds.name} ({variant})\n\nMean ± std over {len(args.seeds)} split seeds "
          f"({ds.R.shape[0]} users, {ds.R.shape[1]} items). Generated by `python -m coldrec.run "
          f"{' '.join(argv if argv is not None else sys.argv[1:])}`. `Error rate (paper)` is the metric of the "
          f"RLS paper: prediction clipped to the rating range and rounded to the 0.5 grid, wrong when it differs "
          f"from the held-out rating. Unless a row says otherwise, k = {cfg['k']}.\n" + to_markdown(summary))
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write(md)
    with open(os.path.join(out, "run_info.json"), "w") as fh:
        json.dump(dict(dataset=ds.name, seeds=args.seeds, config=cfg, started=started,
                       finished=datetime.now(timezone.utc).isoformat(), environment=environment_info()),
                  fh, indent=2)
    log(md)
    from .paired import write as write_paired
    log(write_paired(out, f"Paired per-seed differences: {ds.name} ({variant})"))
    log(f"wrote {out}/")


if __name__ == "__main__":
    main()
