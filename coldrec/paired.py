"""Paired per-seed differences between phase 1 methods.

    python -m coldrec.paired --run results/movielens-1m

Why: the spread of a metric across split seeds (which items happen to be cold) is larger than most
gaps between methods, so "mean ± std" columns overlap and cannot settle a comparison. But every
method is run on the same splits, so for each seed we take the difference A - B. The split's own
difficulty cancels, and the questions become: is the mean difference away from zero, and in how many
seeds does A win? The interval is a paired bootstrap over seeds and the p-value a sign-flip
permutation test (`significance.paired_comparison`), here with seeds as the unit instead of users.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from .significance import fmt_p, paired_comparison

# (question, section, metric, (method A, feature A), (method B, feature B)); {fm} = RLS and ALS, {f} = features
CONTRASTS = [
    ("Does the personalised score add to text popularity?", "cold", "ndcg10",
     ("{fm} + map + text pop", "{f}"), ("text popularity", "{f}")),
    ("Personalised score alone vs text popularity", "cold", "ndcg10", ("{fm} + map", "{f}"), ("text popularity", "{f}")),
    ("Text popularity vs random", "cold", "ndcg10", ("text popularity", "{f}"), ("random", "-")),
    ("MiniLM vs genre features", "cold", "ndcg10", ("{fm} + map", "minilm"), ("{fm} + map", "genre")),
    ("MiniLM vs genre features", "cold", "ndcg10", ("text popularity", "minilm"), ("text popularity", "genre")),
    ("MiniLM vs TF-IDF features", "cold", "ndcg10", ("{fm} + map", "minilm"), ("{fm} + map", "tfidf")),
    ("Does the map lower cold rating error below the user mean?", "cold", "mse",
     ("{fm} + map", "{f}"), ("user mean", "-")),
    ("Does the map lower cold rating error below the no-content fallback?", "cold", "mse",
     ("{fm} + map", "{f}"), ("{fm}", "none (mean item)")),
    ("RLS vs ALS on warm items", "warm", "mse", ("RLS", "-"), ("ALS", "-")),
    ("RLS vs ALS on warm items", "warm", "ndcg10", ("RLS", "-"), ("ALS", "-")),
    ("RLS vs ALS on warm items", "warm", "er", ("RLS", "-"), ("ALS", "-")),
    ("RLS vs ALS on warm items", "warm", "er", ("RLS (k=17)", "-"), ("ALS (k=17)", "-")),
    ("RLS vs ALS on warm items", "warm", "mse", ("RLS (k=17)", "-"), ("ALS (k=17)", "-")),
    ("Rank 17 (the paper's) vs rank 25 on warm items", "warm", "er", ("{fm} (k=17)", "-"), ("{fm}", "-")),
    ("Factor model vs user mean on warm items", "warm", "mse", ("{fm}", "-"), ("user mean", "-")),
    ("Factor model vs popularity on warm items", "warm", "ndcg10", ("{fm}", "-"), ("popularity", "-")),
]


def paired_table(raw: pd.DataFrame, contrasts=CONTRASTS, n_resamples=10000) -> pd.DataFrame:
    """One row per contrast that exists in `raw` (a results_raw.csv: one row per seed and method)."""
    features = [f for f in raw.feature.unique() if f not in ("-", "none (mean item)")]
    def col(sec, m, f, metric):
        if metric not in raw:
            return pd.Series(dtype=float)
        return raw[(raw.section == sec) & (raw.method == m) & (raw.feature == f)].set_index("seed")[metric].dropna()
    rows, seen = [], set()
    for question, sec, metric, a, b in contrasts:
        for fm in ("RLS", "ALS"):
            for f in features:
                A, B = tuple(x.format(fm=fm, f=f) for x in a), tuple(x.format(fm=fm, f=f) for x in b)
                if (sec, metric, A, B) in seen:
                    continue
                seen.add((sec, metric, A, B))
                x, y = col(sec, *A, metric), col(sec, *B, metric)
                seeds = x.index.intersection(y.index)
                if len(seeds) < 2:
                    continue
                r = paired_comparison(x[seeds].values, y[seeds].values, n_boot=n_resamples, n_perm=n_resamples)
                lower_is_better = metric in ("mse", "er")
                rows.append(dict(question=question, section=sec, metric=metric, a=" / ".join(A).replace(" / -", ""),
                                 b=" / ".join(B).replace(" / -", ""), seeds=len(seeds), mean_a=r["mean_a"],
                                 mean_b=r["mean_b"], diff=r["diff"], diff_lo=r["diff_lo"], diff_hi=r["diff_hi"],
                                 p_permutation=r["p_permutation"],
                                 a_wins=r["b_better"] if lower_is_better else r["a_better"]))
    return pd.DataFrame(rows)


def to_markdown(t: pd.DataFrame, title: str) -> str:
    lines = [f"## {title}\n",
             "Each row compares A with B on the same split seeds. `A - B` is the mean per-seed difference with a "
             "95% paired-bootstrap interval over seeds; p is a two-sided sign-flip permutation test. For MSE and "
             "error rate (er) a negative difference means A is better; `A wins` counts the seeds where A is the better one.\n"]
    for q, g in t.groupby("question", sort=False):
        lines += [f"\n**{q}**\n", "| A | B | Metric | A | B | A - B [95% CI] | p | A wins |", "|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            lines.append(f"| {r.a} | {r.b} | {r.section} {r.metric} | {r.mean_a:.4f} | {r.mean_b:.4f} | "
                         f"{r['diff']:+.4f} [{r.diff_lo:+.4f}, {r.diff_hi:+.4f}] | {fmt_p(r.p_permutation)} | "
                         f"{r.a_wins} of {r.seeds} |")
    return "\n".join(lines) + "\n"


def write(run: str, title: str | None = None) -> str:
    raw = pd.read_csv(os.path.join(run, "results_raw.csv"))
    t = paired_table(raw)
    t.to_csv(os.path.join(run, "paired.csv"), index=False)
    md = to_markdown(t, title or f"Paired per-seed differences: {os.path.basename(os.path.normpath(run))}")
    open(os.path.join(run, "paired.md"), "w").write(md)
    return md


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="output folder of a coldrec.run run")
    print(write(ap.parse_args(argv).run))


if __name__ == "__main__":
    main()
