# Efficient cold-start recommendation with randomized matrix recovery and language-model adaptation

**Question.** How much recommendation quality can language models add while keeping the computational
efficiency of randomized matrix recovery?

- **Phase 1 (this code):** for *cold* items (no ratings at all), can text features map an item to the
  latent factors of RLS or ALS, and does a pretrained text encoder beat simple genre and TF-IDF features?
- **Phase 2 (first runs done, one seed):** does LoRA fine-tuning a small LLM improve a reranker over the same candidate
  list, and at what cost in time, memory and latency?

## Method (phase 1)

1. **Split.** 20% of items are cold: all their ratings are removed from training. 10% of the remaining
   ratings are held out as a warm sanity check. `coldrec/split.py` asserts that no rating leaks.
2. **Factor models** (`coldrec/factor_models.py`), fit on warm columns only:
   - **RLS** (randomized least squares, from
     [Randomized-matrix-recovery](https://github.com/naeemshb/Randomized-matrix-recovery)): impute missing
     entries at random, sketch `L = A~ S` with a Gaussian `S`, then one k x k ridge solve per item.
     `L` are the user factors, the ridge weights are the item factors. No iterations.
   - **ALS**: alternating ridge solves for user and item factors.
3. **Text-to-factor map** (`coldrec/coldstart.py`): ridge regression from item features `E` to warm-item
   factors, `B* = argmin ||E_warm B - V_warm||^2 + lambda ||B||^2` with an unpenalised intercept.
   A cold item's predicted ratings are `U (E_cold B*)^T`. Lambda is chosen on *pseudo-cold* warm items
   (a separate fit without their columns), never on the test-cold items.
4. **Features** (`coldrec/embed.py`), all built from `"Title (Year). Genres: A, B"`: genre multi-hot,
   TF-IDF, and `sentence-transformers/all-MiniLM-L6-v2`.
5. **Baselines:** global and user mean (rating error), random and content kNN (cold ranking),
   popularity (warm ranking), and the factor model with no content (every cold item gets the mean
   item factor).
6. **Metrics** (`coldrec/metrics.py`): MSE, and NDCG@10 / Recall@10 with "relevant" = rating >= 4,
   ranking all cold items for every user (no sampled negatives). 95% bootstrap CIs over users per seed
   (in `results_raw.csv`), mean and std over 5 split seeds, and fit time for every method.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                                   # split, metrics, RLS, phase 2, significance, blending
.venv/bin/python -m coldrec.run --dataset synthetic          # pipeline check on synthetic data
.venv/bin/python -m coldrec.run --dataset movielens-1m --data-dir data/ml-1m
.venv/bin/python -m coldrec.run --dataset movielens-1m --data-dir data/ml-1m --center
.venv/bin/python -m coldrec.compare --dataset movielens-1m
```

MovieLens-1M comes from <https://grouplens.org/datasets/movielens/1m/> (unzip to `data/ml-1m`). The
MiniLM model must already be in the local Hugging Face cache; the code never downloads it.

Each run writes `results/<dataset>/`: `results_raw.csv`, `summary.csv`, `summary.md` (the results
table) and `run_info.json` (config, seeds, package versions, hardware, git commit). Every number in
this repository comes from those files; none are typed by hand.

## Results

- Synthetic pipeline check: [`results/synthetic/summary.md`](results/synthetic/summary.md). The
  synthetic data only tests that the pipeline runs; its numbers say nothing about real data.
- MovieLens-1M, RLS and ALS exactly as in the paper (uncentered):
  [`results/movielens-1m/summary.md`](results/movielens-1m/summary.md)
- MovieLens-1M, centered variant (`--center`: user means subtracted before fitting, added back at
  prediction): [`results/movielens-1m-centered/summary.md`](results/movielens-1m-centered/summary.md).
  **Centered RLS sketches the centered matrix, so it is not the RLS of the paper.** Its RLS/ALS lambdas
  were re-chosen by `python -m coldrec.tune` on a validation fold of seed 0's training ratings
  ([`results/movielens-1m-tuning/tuning.csv`](results/movielens-1m-tuning/tuning.csv)).
- Both side by side: [`results/movielens-1m-comparison.md`](results/movielens-1m-comparison.md)
  (`python -m coldrec.compare`).

Popularity check: `text popularity` ranks cold items by their popularity as predicted from text alone
(ridge to log rating count, identical for every user); `oracle popularity` uses the cold items' true
test counts and is only a reference, never a method. `+ text pop` rows add predicted popularity to the
predicted rating with a weight chosen on pseudo-cold items. `Popularity corr.` is the Spearman
correlation between a cold item's average predicted score and its true popularity (a diagnostic).

Why two variants: without bias terms, ridge shrinks a rarely rated item toward a predicted rating of
0, and the text map learns from those shrunk factors, so uncentered cold-item rating error is worse
than predicting each user's mean. Centering makes shrinkage go toward the user's own mean.

### Phase 2: LLM reranker (Qwen3-0.6B, seed 0, 1,000 evaluation users)

Every order below reranks the same lists: 50 candidates per user from the centered ALS + MiniLM +
text-popularity hybrid, 40 warm and 10 cold. Ranked jointly, no cold item reaches any user's top 50
(ridge shrinkage), so 10 slots are reserved for the best cold items (`--cold-slots`).

- Run 1, LoRA trained on rated movies only (liked vs disliked):
  [`results/phase2/Qwen3-0.6B/seed0/summary.md`](results/phase2/Qwen3-0.6B/seed0/summary.md).
  **Negative result:** tuning made the reranker worse than the untuned model. Validation AUC rose, but
  the model learned "liked vs disliked given the user rated it", scored unrated movies above liked
  ones, and pushed titles it had not seen in training (the cold items) to the bottom.
- Run 2, LoRA trained on the objective the test rewards (liked vs disliked or never rated, with 10% of
  warm titles held out as unseen-title validation; `--objective implicit`):
  [`results/phase2/Qwen3-0.6B/seed0-implicit/summary.md`](results/phase2/Qwen3-0.6B/seed0-implicit/summary.md).
  Tuning now clearly beats the untuned model and comes close to the hybrid's own order, at a far
  higher cost.

**Paired significance tests** (`python -m coldrec.significance --run <run folder>`,
[`significance.md`](results/phase2/Qwen3-0.6B/seed0-implicit/significance.md)). Both orders are scored
on the same 1,000 users, so the test works on each user's difference (paired bootstrap interval,
sign-flip permutation test, Wilcoxon signed-rank). On run 2:

- LoRA vs hybrid, NDCG@10: -0.011, 95% interval [-0.027, +0.005], permutation p = 0.16. The mean
  difference is **not significant**. Wilcoxon gives p = 0.014 because the hybrid wins for more users
  (384 against 310), so the honest reading is "about equal on average, hybrid slightly more often
  better", not "LoRA matches the hybrid".
- The split by item type is significant in both directions: on warm items the hybrid is better
  (-0.028, p = 0.005); on cold items LoRA is better (+0.025, p < 0.001), where the hybrid scores exactly
  0 because it ranks every cold item below every warm one.
- LoRA vs popularity, NDCG@10: +0.010, p = 0.27, not significant. LoRA vs the untuned model: +0.049,
  p < 0.001.

These tests cover user sampling only. They say nothing about a different data split or training seed.

**Score blending** (`python -m coldrec.blend --run <run folder>`,
[`blend.md`](results/phase2/Qwen3-0.6B/seed0-implicit/blend.md)): `(1 - w) * z(hybrid) + w * z(LLM)`,
scores standardised inside each user's list, no new training. The weight is chosen on a validation
copy of the task built from training ratings only: the 278 users held out of LoRA training, the 296
warm titles the LoRA never saw as pseudo-cold items, and 10% of those users' training ratings as
pseudo-warm test (216 users have a relevant item in their list).

- **Result of the planned procedure: no gain.** Validation chose w = 1.0, the LoRA order alone, so the
  tuned blend equals LoRA (NDCG@10 0.214). With 216 validation users the choice is not reliable: every
  w from 0.4 to 1.0 is within noise on validation, and resampling the validation users moves the chosen
  w anywhere in that range.
- Validation and test disagree on which model is better alone (validation: LoRA 0.230, hybrid 0.200;
  test: LoRA 0.214, hybrid 0.226). The validation hybrid is fit on less data and is weaker, which
  tilts the choice toward the LLM.
- Post hoc reference, **not a tuned result**: the plain equal mix (w = 0.5) reaches NDCG@10 0.243
  against the hybrid's 0.226 on the test users (+0.017 [+0.006, +0.027], permutation p = 0.002), and
  beats LoRA alone by +0.028. It was added after the first blend result had been seen, and it puts
  cold items back at the bottom (cold NDCG 0). It suggests the two scores carry complementary
  information, which needs confirming on new seeds with the rule fixed in advance.
- Blending the hybrid with the *untuned* model (validation w = 0.15) gives +0.003, not significant.

Each folder also holds `rerank_metrics.csv`, `train_log.csv`, the cost files (training time,
trainable parameters, peak memory, seconds per user) and `run_info.json`. Reproduce with
`python -m coldrec.phase2 --seed 0` and `python -m coldrec.phase2 --seed 0 --objective implicit
--base-from results/phase2/Qwen3-0.6B/seed0`. The model must already be in the local Hugging Face cache.
The two analysis commands above then run from the saved scores (blending needs the trained adapter in
the run folder to score the validation lists, about 7 minutes; later runs reuse the cached scores).

Limitations so far: one seed, one model size, one epoch on about 28.5k examples (validation loss was
still falling), and the base model has seen famous film titles in pretraining, so MovieLens may
flatter it.

## Prior work

Mapping item attributes to the latent factors of a factorization model is not new: Gantner et al.,
*Learning Attribute-to-Feature Mappings for Cold-Start Recommendations* (ICDM 2010). Content-based
cold-item recommendation remains active, e.g. Meehan and Pauwels (arXiv:2604.12990, 2026). This
project's contribution is pairing that mapping with RLS and measuring the quality-against-cost
trade-off, then comparing it with a LoRA-tuned LLM reranker.
