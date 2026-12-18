"""Side-by-side table of the uncentered (paper) and centered runs, read from their summary.csv files.

    python -m coldrec.compare --dataset movielens-1m
"""
from __future__ import annotations

import argparse
import os

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="movielens-1m")
    args = ap.parse_args(argv)
    runs = {"uncentered (paper)": f"results/{args.dataset}", "centered": f"results/{args.dataset}-centered"}
    parts = []
    for label, folder in runs.items():
        s = pd.read_csv(os.path.join(folder, "summary.csv"))
        s = s[s.method.str.contains("RLS|ALS")].copy()
        s["variant"] = label
        parts.append(s)
    df = pd.concat(parts)

    def fmt(r, m):
        if f"{m}_mean" not in r or pd.isna(r[f"{m}_mean"]):
            return ""
        return f"{r[f'{m}_mean']:.4f} ± {r[f'{m}_std']:.4f}"

    lines = [f"## Uncentered vs centered factor models: {args.dataset}\n",
             "Centered = user means subtracted before fitting and added back at prediction. Centered RLS "
             "therefore sketches the centered matrix and is NOT the RLS of the paper. Mean ± std over split "
             "seeds. Baselines (user mean, random, popularity, content kNN) are identical in both runs; see "
             "each run's summary.md.\n"]
    for section in ["cold", "warm"]:
        lines += [f"\n### {section.capitalize()} items\n",
                  "| Method | Feature | Variant | MSE | Error rate (paper) | NDCG@10 | Recall@10 | Fit time (s) | Popularity corr. |",
                  "|---|---|---|---|---|---|---|---|---|"]
        d = df[df.section == section].sort_values(["method", "feature", "variant"], ascending=[False, True, False])
        for _, r in d.iterrows():
            lines.append(f"| {r.method} | {r.feature} | {r.variant} | {fmt(r, 'mse')} | {fmt(r, 'er')} | {fmt(r, 'ndcg10')} "
                         f"| {fmt(r, 'recall10')} | {fmt(r, 'fit_s')} | {fmt(r, 'pop_corr')} |")
    path = f"results/{args.dataset}-comparison.md"
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(open(path).read())


if __name__ == "__main__":
    main()
