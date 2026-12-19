"""Combine finished phase 2 runs (one per seed) into one table.

    python -m coldrec.aggregate --runs results/phase2/Qwen3-0.6B/seed*-implicit

Each seed is a different cold-item split, different candidate lists, different evaluation users and
a separately trained LoRA adapter, so the spread across seeds covers what the per-seed paired tests
cannot: would the result survive a new split and a new training run?

Reads each run's rerank_metrics.csv, blend_metrics.csv, significance.csv and blend_info.json, and
writes aggregate.md / aggregate_metrics.csv / aggregate_pairs.csv next to the run folders:
  * every order's metrics per seed, with mean and std over seeds;
  * for the key comparisons, the paired difference and permutation p-value inside each seed (over
    users), the mean difference over seeds, and in how many seeds A is ahead.
With only a few seeds no test over seeds is attempted; the per-seed sign and size are reported as is.
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

METRICS = {"ndcg10_all": "NDCG@10", "recall10_all": "Recall@10", "ndcg10_warm": "NDCG@10 warm",
           "ncold10_list": "Cold items in top 10", "ndcg5_coldonly": "NDCG@5 among cold candidates"}
ORDERS = ["hybrid", "popularity", "random", "llm-base", "llm-lora", "blend-llm-lora", "equal-llm-lora", "blend-llm-base"]
PAIRS = [("llm-lora", "hybrid"), ("llm-lora", "popularity"), ("llm-lora", "llm-base"), ("blend-llm-lora", "hybrid"),
         ("equal-llm-lora", "hybrid"), ("equal-llm-lora", "popularity"), ("blend-llm-lora", "popularity"),
         ("popularity", "hybrid"), ("equal-llm-lora", "llm-lora"), ("blend-llm-base", "hybrid")]
PAIR_METRICS = ["ndcg10_all", "ndcg5_coldonly"]


def load(runs: list[str]):
    metrics, pairs, info = [], [], []
    for run in runs:
        seed = json.load(open(os.path.join(run, "run_info.json")))["args"]["seed"]
        m = pd.concat([pd.read_csv(os.path.join(run, "rerank_metrics.csv")),
                       pd.read_csv(os.path.join(run, "blend_metrics.csv"))]).drop_duplicates("order")
        metrics.append(m.assign(seed=seed))
        s = pd.concat([pd.read_csv(os.path.join(run, "significance.csv")),
                       pd.read_csv(os.path.join(run, "blend_significance.csv"))]).drop_duplicates(["a", "b", "metric"])
        pairs.append(s.assign(seed=seed))
        b = json.load(open(os.path.join(run, "blend_info.json")))
        cost = json.load(open(os.path.join(run, "cost_llm_lora.json")))
        info.append(dict(seed=seed, chosen_w=b["picks"]["llm-lora"]["w"], w_lo=b["picks"]["llm-lora"]["w_lo"],
                         w_hi=b["picks"]["llm-lora"]["w_hi"], validation_users=b["validation_users"],
                         train_minutes=cost["train_seconds"] / 60, peak_memory_gb=cost["peak_memory_gb"],
                         seconds_per_user=cost["seconds_per_user"], unseen_val_auc=cost["final_val"]["unseen_val_auc"]))
    return pd.concat(metrics), pd.concat(pairs), pd.DataFrame(info).sort_values("seed")


def summarise(metrics: pd.DataFrame, pairs: pd.DataFrame):
    seeds = sorted(metrics.seed.unique())
    rows = []
    for o in [o for o in ORDERS if o in set(metrics.order)]:
        for m in METRICS:
            v = metrics[metrics.order == o].set_index("seed")[m].reindex(seeds)
            rows.append(dict(order=o, metric=m, mean=v.mean(), std=v.std(ddof=0), **{f"seed{s}": v[s] for s in seeds}))
    prow = []
    for a, b in PAIRS:
        for m in PAIR_METRICS:
            p = pairs[(pairs.a == a) & (pairs.b == b) & (pairs.metric == m)].set_index("seed").reindex(seeds)
            if p["diff"].isna().all():
                continue
            prow.append(dict(a=a, b=b, metric=m, mean_diff=p["diff"].mean(), a_ahead=int((p["diff"] > 0).sum()),
                             seeds=len(seeds), **{f"diff_seed{s}": p["diff"][s] for s in seeds},
                             **{f"p_seed{s}": p["p_permutation"][s] for s in seeds}))
    return pd.DataFrame(rows), pd.DataFrame(prow)


def to_markdown(summ, prs, info, model) -> str:
    seeds = list(info.seed)
    fp = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
    lines = [f"## Phase 2 over {len(seeds)} seeds: {model}\n",
             "Each seed has its own cold-item split, candidate lists, 1,000 evaluation users and LoRA adapter. "
             "Mean ± std over seeds, then each seed's value. Tied scores share rank positions. "
             "Seed 0's LLM scores were saved in bfloat16 (many ties), later seeds in float32.\n"]
    for m, label in METRICS.items():
        fmt = ".2f" if m == "ncold10_list" else ".3f"
        lines += [f"\n**{label}**\n", "| Order | Mean ± std | " + " | ".join(f"Seed {s}" for s in seeds) + " |",
                  "|---|---|" + "---|" * len(seeds)]
        for _, r in summ[summ.metric == m].iterrows():
            lines.append(f"| {r.order} | {r['mean']:{fmt}} ± {r['std']:{fmt}} | "
                         + " | ".join(f"{r[f'seed{s}']:{fmt}}" for s in seeds) + " |")
    lines += ["\n**Paired differences inside each seed** (A - B over the same users; permutation p in brackets)\n",
              "| A | B | Metric | Mean difference | " + " | ".join(f"Seed {s}" for s in seeds) + " | Seeds with A ahead |",
              "|---|---|---|---|" + "---|" * len(seeds) + "---|"]
    for _, r in prs.iterrows():
        lines.append(f"| {r.a} | {r.b} | {METRICS[r.metric]} | {r.mean_diff:+.4f} | "
                     + " | ".join(f"{r[f'diff_seed{s}']:+.4f} ({fp(r[f'p_seed{s}'])})" for s in seeds)
                     + f" | {r.a_ahead} of {r.seeds} |")
    lines += ["\n**Blend weight and LoRA cost per seed**\n",
              "| Seed | Validation-chosen w | 95% range of w when validation users are resampled | Validation users | "
              "Training minutes | Peak memory (GB) | Seconds per user | AUC on unseen titles |", "|---|---|---|---|---|---|---|---|"]
    for _, r in info.iterrows():
        lines.append(f"| {int(r.seed)} | {r.chosen_w:.2f} | {r.w_lo:.2f} to {r.w_hi:.2f} | {int(r.validation_users)} | "
                     f"{r.train_minutes:.0f} | {r.peak_memory_gb:.1f} | {r.seconds_per_user:.2f} | {r.unseen_val_auc:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args(argv)
    runs = sorted(os.path.normpath(r) for r in args.runs)
    metrics, pairs, info = load(runs)
    summ, prs = summarise(metrics, pairs)
    out = os.path.dirname(runs[0])
    summ.to_csv(os.path.join(out, "aggregate_metrics.csv"), index=False)
    prs.to_csv(os.path.join(out, "aggregate_pairs.csv"), index=False)
    info.to_csv(os.path.join(out, "aggregate_runs.csv"), index=False)
    md = to_markdown(summ, prs, info, os.path.basename(out))
    open(os.path.join(out, "aggregate.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
