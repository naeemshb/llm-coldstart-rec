"""Paired significance tests between two rerankings of the SAME candidate lists.

    python -m coldrec.significance --run results/phase2/Qwen3-0.6B/seed0-implicit

Why paired: both orders are scored on the same users, and most of the spread in NDCG is between
users (some users are easy for every method). Comparing two separate confidence intervals ignores
that and is far too cautious. A paired test looks at each user's difference d_u = metric_A(u) -
metric_B(u), in which the user's own difficulty cancels.

Three views of the same differences, all over users:
  * paired bootstrap: resample users with replacement, 95% percentile interval of mean(d). If the
    interval excludes 0, the difference is significant at about the 5% level.
  * sign-flip permutation test (the randomization test usual in IR evaluation): if A and B were
    interchangeable, each d_u would be as likely +d_u as -d_u. Flip signs at random many times and
    count how often |mean| is at least the observed one. That share is the two-sided p-value.
  * Wilcoxon signed-rank test: the same question on the ranks of |d_u|, so a few users with huge
    differences cannot decide the outcome. Zero differences keep their rank (Pratt).

What this does NOT cover: variation from the data split and from LoRA training (one seed). The
tests say "on these lists, for users like these, A and B differ"; they do not say the difference
would survive a new split or training seed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

PAIRS = [("llm-lora", "hybrid"), ("llm-lora", "popularity"), ("llm-lora", "llm-base"), ("hybrid", "popularity"),
         ("blend-llm-lora", "hybrid"), ("blend-llm-lora", "llm-lora"), ("blend-llm-base", "hybrid"),
         ("blend-llm-lora", "blend-llm-base"), ("equal-llm-lora", "hybrid"), ("equal-llm-lora", "llm-lora"),
         ("equal-llm-lora", "popularity"), ("blend-llm-lora", "popularity"), ("popularity", "hybrid")]
METRICS = ["ndcg10_all", "recall10_all", "ndcg10_warm", "ndcg5_coldonly", "ncold10_list"]


def paired_comparison(a, b, n_boot=10000, n_perm=10000, seed=0) -> dict:
    """Compare per-user metric arrays `a` and `b` (same users, same order). See the module docstring."""
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 0, "need two paired 1-D arrays"
    d = a - b
    n, rng = len(d), np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boot, [0.025, 0.975])
    obs = abs(d.mean())
    exceed = sum(abs((d * rng.choice([-1.0, 1.0], n)).mean()) >= obs - 1e-15 for _ in range(n_perm))
    p_perm = (1 + exceed) / (1 + n_perm)                # never exactly 0: the observed labelling counts
    p_wil = float(wilcoxon(d, zero_method="pratt").pvalue) if np.any(d != 0) else 1.0
    return dict(users=n, mean_a=float(a.mean()), mean_b=float(b.mean()), diff=float(d.mean()),
                diff_lo=float(lo), diff_hi=float(hi), p_permutation=float(p_perm), p_wilcoxon=p_wil,
                a_better=int((d > 0).sum()), b_better=int((d < 0).sum()), ties=int((d == 0).sum()))


def compare_orders(c, orders: dict, pairs=PAIRS, metrics=METRICS, seed=0, **kw) -> pd.DataFrame:
    """Paired comparisons for every pair whose two orders are both present in `orders`."""
    from .phase2 import per_user_metrics
    per_user = {k: per_user_metrics(c, v) for k, v in orders.items()}
    rows = [dict(a=a, b=b, metric=m, **paired_comparison(per_user[a][m], per_user[b][m], seed=seed, **kw))
            for a, b in pairs if a in orders and b in orders for m in metrics]
    return pd.DataFrame(rows)


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def to_markdown(res: pd.DataFrame, title: str) -> str:
    lines = [f"## {title}\n",
             "Each row compares order A with order B on the same users and lists. `A - B` is the mean "
             "per-user difference with a 95% paired-bootstrap interval; p-values are two-sided. "
             "Variation across data splits and training seeds is not included (one seed).\n",
             "| A | B | Metric | Users | A | B | A - B [95% CI] | p (permutation) | p (Wilcoxon) | A better / B better / tie |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        lines.append(f"| {r.a} | {r.b} | {r.metric} | {r.users} | {r.mean_a:.4f} | {r.mean_b:.4f} | "
                     f"{r['diff']:+.4f} [{r.diff_lo:+.4f}, {r.diff_hi:+.4f}] | {fmt_p(r.p_permutation)} | "
                     f"{fmt_p(r.p_wilcoxon)} | {r.a_better} / {r.b_better} / {r.ties} |")
    return "\n".join(lines) + "\n"


def load_orders(run: str, c, seed: int) -> dict:
    """The orders of a finished run: the generator's, popularity, and every saved `scores_*.npy`."""
    orders = {"hybrid": c.scores, "popularity": c.popularity}
    for f in sorted(glob.glob(os.path.join(run, "scores_*.npy"))):
        name = os.path.basename(f)[len("scores_"):-len(".npy")].replace("llm_", "llm-").replace("blend_", "blend-").replace("equal_", "equal-")
        orders[name] = np.load(f)
        assert orders[name].shape == c.scores.shape, f"{f} does not match the rebuilt candidate lists"
    return orders


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="output folder of a finished coldrec.phase2 run")
    ap.add_argument("--n-resamples", type=int, default=10000)
    args = ap.parse_args(argv)
    from .phase2 import prepare
    info = json.load(open(os.path.join(args.run, "run_info.json")))
    a = info["args"]
    P = prepare(a["data_dir"], a["seed"], a["n_candidates"], a["cold_slots"], a["history_len"], a["n_eval_users"])
    orders = load_orders(args.run, P["c"], a["seed"])
    res = compare_orders(P["c"], orders, seed=a["seed"], n_boot=args.n_resamples, n_perm=args.n_resamples)
    res.to_csv(os.path.join(args.run, "significance.csv"), index=False)
    md = to_markdown(res, f"Paired significance tests: {a['model']}, seed {a['seed']}, {len(P['users'])} users, "
                          f"{args.n_resamples} resamples")
    open(os.path.join(args.run, "significance.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
