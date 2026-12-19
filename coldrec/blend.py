"""Blend the LLM's score with the hybrid's score. No new training; the weight is tuned on validation only.

    python -m coldrec.blend --run results/phase2/Qwen3-0.6B/seed0-implicit

Blend for user u and candidate i:
    blend(u, i) = (1 - w) * z_u(hybrid score) + w * z_u(LLM Yes-minus-No logit)
z_u standardises a score inside the user's own 50-item list (subtract the list mean, divide by the
list standard deviation), because the two scores live on different scales. w = 0 is the hybrid's
order, w = 1 is the LLM's order.

How w is chosen without touching test labels. A validation copy of the test task is built from
training ratings alone (`split.validation_split`):
  * validation users = the 5% of users whose examples were held out of LoRA training, so the tuned
    model has never been trained on any of their ratings;
  * pseudo-cold items = the 10% of warm titles that were held out of LoRA training entirely (never a
    target, never in a history), the same titles the hybrid's own tuning treats as pseudo-cold;
  * pseudo-warm test = 10% of the validation users' remaining training ratings.
The hybrid is refit on what is left (its own hyperparameters retuned inside), 40 warm + 10 pseudo-cold
candidates are built per validation user exactly as at test time, both LLMs score them, and w is the
grid value with the best validation NDCG@10. Only then is w applied once to the test lists.

Because few users are available for validation, the chosen w is noisy; the output reports how often
each w wins when validation users are resampled, and the test NDCG at every w is saved for reference
only (`blend_validation.csv`, column `test_ndcg10_all`): it is never used to choose w.
`equal-llm-lora` (w = 0.5, no tuning) is reported next to it: post hoc on seed 0, fixed in advance for later seeds.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from .candidates import build_candidates, subset
from .examples import eval_histories
from .metrics import per_user_ranking
from .split import validation_split

GRID = np.round(np.arange(0, 1.0001, 0.05), 2)


def zscore(s: np.ndarray) -> np.ndarray:
    """Standardise each row (one user's list). A constant row becomes all zeros."""
    s = np.asarray(s, float)
    sd = s.std(1, keepdims=True)
    return (s - s.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)


def blend(hybrid: np.ndarray, llm: np.ndarray, w: float) -> np.ndarray:
    return (1 - w) * zscore(hybrid) + w * zscore(llm)


def ndcg_by_weight(hybrid, llm, truth, grid=GRID) -> np.ndarray:
    """Per-user NDCG@10 of the blend at every weight: array (len(grid), users)."""
    return np.stack([per_user_ranking(blend(hybrid, llm, w), truth)[0] for w in grid])


def pick_weight(per_user: np.ndarray, grid=GRID, n_boot=1000, seed=0) -> dict:
    """Best mean NDCG over the grid (ties go to the smaller weight, i.e. toward the cheap hybrid), and
    the 95% range of the winner when users are resampled."""
    best = int(np.argmax(per_user.mean(1)))
    rng = np.random.default_rng(seed)
    n = per_user.shape[1]
    wins = np.array([grid[np.argmax(per_user[:, rng.integers(0, n, n)].mean(1))] for _ in range(n_boot)])
    lo, hi = np.quantile(wins, [0.025, 0.975])
    return dict(w=float(grid[best]), val_ndcg=float(per_user[best].mean()), w_lo=float(lo), w_hi=float(hi),
                share_strictly_between=float(((wins > 0) & (wins < 1)).mean()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="output folder of a finished `--objective implicit` phase 2 run")
    args = ap.parse_args(argv)
    from .phase2 import implicit_examples, order_metrics, prepare
    from .significance import compare_orders, to_markdown
    run, log = args.run, lambda s: print(s, flush=True)
    info = json.load(open(os.path.join(run, "run_info.json")))
    a = info["args"]
    assert a["objective"] == "implicit", "the validation design relies on run 2's held-out users and titles"
    seed = a["seed"]
    P = prepare(a["data_dir"], seed, a["n_candidates"], a["cold_slots"], a["history_len"], a["n_eval_users"], log)
    ds, sp, cfg, c = P["ds"], P["sp"], P["cfg"], P["c"]

    # ---- validation task from training ratings only ------------------------------------------
    tr, seen, _, held = implicit_examples(ds, sp, a["n_train"], a["history_len"], seed)
    assert len(tr) == info["costs"]["llm-lora"]["train_examples"], "could not rebuild the run's training set"
    val_users = np.sort(seen.user_idx.unique())
    assert not set(val_users) & set(tr.user_idx), "a validation user was used for LoRA training"
    assert not tr.item_idx.isin(held).any() and not any(j in set(held) for h in tr.history for j in h)
    sv = validation_split(sp, val_users, cfg["warm_test_frac"], 0.1, seed)
    assert np.array_equal(sv.cold_items, held)
    cand_v = build_candidates(sv, P["E"], cfg, seed, n=a["n_candidates"], cold_slots=a["cold_slots"])
    users_v = val_users[(cand_v.truth[val_users] >= 4).any(1)]
    cv = subset(cand_v, users_v)
    assert np.isin(cv.items, np.concatenate([sv.warm_items, sv.cold_items])).all()
    hist_v = eval_histories(ds.ratings, sv, users_v, a["history_len"])
    users_v = np.array([u for u in users_v if hist_v.get(u)])
    cv = subset(cand_v, users_v)
    log(f"validation: {len(val_users)} users held out of LoRA training, {len(users_v)} with a relevant item in "
        f"their list; {len(held)} pseudo-cold titles; hybrid alpha {cand_v.meta['alpha']}")

    # ---- LLM scores on the validation lists (cached) -------------------------------------------
    from .llm import LLMReranker
    val_llm = {}
    for name, adapter in [("llm-lora", os.path.join(run, "adapter")), ("llm-base", None)]:
        path = os.path.join(run, f"val_scores_{name.replace('-', '_')}.npy")
        if os.path.exists(path) and np.load(path).shape == cv.scores.shape:
            val_llm[name] = np.load(path)
            continue
        log(f"scoring {len(users_v)} validation users with {name}")
        rr = LLMReranker(a["model"], ds.items, adapter_path=adapter)
        val_llm[name], _ = rr.score_lists(hist_v, users_v, cand_v.items, log)
        np.save(path, val_llm[name])
        del rr

    # ---- choose w on validation, apply once to test -----------------------------------------
    test_llm = {k: np.load(os.path.join(run, f"scores_{k.replace('-', '_')}.npy")) for k in val_llm}
    rows, picks, orders = [], {}, {"hybrid": c.scores, **test_llm}
    for name in val_llm:
        pu = ndcg_by_weight(cv.scores, val_llm[name], cv.truth)
        picks[name] = pick_weight(pu, seed=seed)
        test_pu = ndcg_by_weight(c.scores, test_llm[name], c.truth)
        rows += [dict(llm=name, w=w, val_ndcg10_all=pu[i].mean(), val_se=pu[i].std(ddof=1) / np.sqrt(pu.shape[1]),
                      test_ndcg10_all=test_pu[i].mean()) for i, w in enumerate(GRID)]
        orders[f"blend-{name}"] = blend(c.scores, test_llm[name], picks[name]["w"])
        np.save(os.path.join(run, f"scores_blend_{name.replace('-', '_')}.npy"), orders[f"blend-{name}"])
    # The equal mix w = 0.5, the choice one would make with no validation data at all. Post hoc on seed 0
    # (first tried after a blend result had been seen); fixed in advance for every later seed.
    orders["equal-llm-lora"] = blend(c.scores, test_llm["llm-lora"], 0.5)
    np.save(os.path.join(run, "scores_equal_llm_lora.npy"), orders["equal-llm-lora"])
    curve = pd.DataFrame(rows)
    curve.to_csv(os.path.join(run, "blend_validation.csv"), index=False)
    res = pd.DataFrame([dict(order=k, **order_metrics(c, v, seed)) for k, v in orders.items()])
    res.to_csv(os.path.join(run, "blend_metrics.csv"), index=False)
    sig = compare_orders(c, orders, seed=seed)
    sig.to_csv(os.path.join(run, "blend_significance.csv"), index=False)
    json.dump(dict(picks=picks, validation_users=len(users_v), users_held_out_of_lora=len(val_users),
                   pseudo_cold_titles=len(held), validation_candidates=cand_v.meta, grid=GRID.tolist()),
              open(os.path.join(run, "blend_info.json"), "w"), indent=2, default=float)

    ci = lambda r, m: f"{r[m]:.4f} [{r[m + '_lo']:.4f}, {r[m + '_hi']:.4f}]"
    lines = [f"## Score blending: {a['model']}, seed {seed}\n",
             "`blend = (1 - w) * z(hybrid) + w * z(LLM)`, scores standardised inside each user's list. "
             f"w chosen by NDCG@10 on {len(users_v)} validation users (held out of LoRA training; truth from "
             f"training ratings only, {len(held)} pseudo-cold titles the LoRA never saw), then applied once to "
             f"the {len(c.scores)} test users.\n",
             "| LLM in the blend | chosen w | validation NDCG@10 at w | at w=0 (hybrid) | at w=1 (LLM) | "
             "95% range of the chosen w when validation users are resampled |", "|---|---|---|---|---|---|"]
    for name, p in picks.items():
        cu = curve[curve.llm == name].set_index("w").val_ndcg10_all
        lines.append(f"| {name} | {p['w']:.2f} | {p['val_ndcg']:.4f} | {cu[0.0]:.4f} | {cu[1.0]:.4f} | "
                     f"{p['w_lo']:.2f} to {p['w_hi']:.2f} |")
    lines += ["", "### Test users\n",
              "| Order | NDCG@10 all | NDCG@10 warm | Recall@10 all | Cold items in the top 10 | "
              "NDCG@5 among cold candidates |", "|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        lines.append(f"| {r.order} | {ci(r, 'ndcg10_all')} | {ci(r, 'ndcg10_warm')} | {ci(r, 'recall10_all')} "
                     f"| {r.ncold10_list:.2f} | {ci(r, 'ndcg5_coldonly')} |")
    lines += ["", "`blend-*` rows use the validation-chosen w. `equal-llm-lora` is the untuned equal mix (w = 0.5). On "
              "seed 0 it was first tried after a blend result had been seen (post hoc); for every later seed both "
              "rules were fixed in advance. The test NDCG at every w is in `blend_validation.csv` for reference only "
              "and is never used to choose w."]
    md = "\n".join(lines) + "\n\n" + to_markdown(sig, "Paired tests on the test users").replace("## ", "### ")
    open(os.path.join(run, "blend.md"), "w").write(md)
    log(md)


if __name__ == "__main__":
    main()
