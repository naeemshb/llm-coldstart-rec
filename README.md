# Efficient cold-start recommendation with randomized matrix recovery and language-model adaptation

**Question.** How much recommendation quality can language models add while keeping the computational
efficiency of randomized matrix recovery?

- **Phase 1:** for *cold* items (no ratings at all), can text features map an item to the
  latent factors of RLS or ALS, and does a pretrained text encoder beat simple genre and TF-IDF features?
- **Phase 2 (one seed so far):** does LoRA fine-tuning a small LLM improve a reranker over the same candidate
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
   ranking all cold items for every user (no sampled negatives). Items with equal scores share
   their rank positions (the expected value under random tie-breaking), so results do not depend on
   column order. 95% bootstrap CIs over users per seed
   (in `results_raw.csv`), mean and std over 20 split seeds, paired per-seed differences between
   methods (`paired.md`), and fit time for every method.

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

### Phase 1 conclusions (MovieLens-1M, 20 split seeds)

NDCG@10 on cold items varies by about 0.03 to 0.04 from one split to the next, which is more than
most gaps between methods. So the conclusions rest on per-seed paired differences (`paired.md` in
each results folder, written by the run; `python -m coldrec.paired --run <folder>`), not on the
mean ± std columns.

1. **Ranking cold items is mostly popularity prediction.** Text-predicted popularity, the same list
   for every user, reaches NDCG@10 0.119 with MiniLM (random: 0.027; popularity with the true test
   counts: 0.343). The best personalised method, ALS + MiniLM map + text popularity, reaches 0.134.
   About nine tenths of what the best method achieves is available with no personalisation.
2. **Personal taste adds a small, reliable gain with ALS, and none with RLS.** Adding the ALS
   text-to-factor score to text popularity gives +0.015 with MiniLM (95% interval [+0.006, +0.025],
   p = 0.004 uncentered; +0.015, p = 0.009 centered; better in 13 and 16 of 20 seeds) and a similar
   gain with TF-IDF, but nothing with genre features. For RLS the same addition is within noise for
   every feature (MiniLM: +0.007, p = 0.23 uncentered; +0.002, p = 0.36 centered).
3. **Rating error is where the map clearly helps, and only when centered.** Centered ALS with the
   MiniLM map reaches cold MSE 1.017 against 1.079 for the user mean, better in all 20 seeds.
   Centered RLS with the map reaches 1.074: better in all 20 seeds, but by 0.005, which has no
   practical value. Uncentered, both are far worse than the user mean (RLS 1.39, ALS 2.03).
4. **MiniLM against simpler features is mixed.** For predicting popularity from text, MiniLM beats
   genre features by +0.019 (p = 0.013, but only 12 of 20 seeds). For the uncentered ALS map it
   beats genre by +0.029 and TF-IDF by +0.027 (17 of 20 seeds each). For the centered maps alone,
   genre and TF-IDF are slightly better than MiniLM. A pretrained encoder is not a uniform win here.
5. **RLS against ALS on warm items, under this protocol.** RLS fits in 0.31 s against 3.3 s for ALS,
   in one pass. Its warm rating error is 0.998 against 0.805 for ALS (user mean: 1.073), and its warm
   NDCG@10 is 0.036 against 0.129 for ALS and 0.123 for plain popularity. The reason is measured in
   [`results/movielens-1m-diagnostics/top10.md`](results/movielens-1m-diagnostics/top10.md)
   (`python -m coldrec.diagnose`): an item's RLS score follows its average rating (rank correlation
   0.90) more than its number of ratings (0.58), while for ALS it is the reverse (0.66 and 0.89).
   RLS fills the top 10 with well-rated movies of middling popularity (about 630 training ratings
   each, against about 1,590 for ALS and 2,380 for the ten most rated movies), and full-ranking
   NDCG rewards popularity because an unrated movie counts as a miss.

6. **Comparison with the RLS paper** (arXiv:2611.40333, Table 2). The paper reports error rate at
   k = 17 on an 80/20 split of all ratings (RLS 0.7967, ALS 0.7705); this project reports MSE at
   k = 25 on warm items only, so the numbers are close but not identical. To connect the two, the
   warm table also gives the paper's error rate (prediction clipped to 1-5, rounded to the 0.5 grid,
   wrong when it differs from the held-out rating) at k = 25 and at k = 17. At k = 17 this project
   gets RLS 0.809 and ALS 0.772: ALS agrees with the paper to 0.002, RLS is 0.012 higher here. The
   direction is the same as in the paper (ALS more accurate, RLS about ten times faster). For scale,
   predicting each user's mean rating has error rate 0.810, so on this metric RLS is only slightly
   better than the user mean (0.805 at k = 25), while its MSE gain over the user mean is clearer
   (0.998 against 1.073).

Caveat: the ridge-map lambda for genre features sits on the lower edge of the grid in almost every
seed (the map wants essentially no regularisation with 18 genre columns), and the MiniLM lambda
touches a grid edge in a few seeds; the run log prints a warning each time.

### Phase 2: LLM reranker (Qwen3-0.6B, seed 0, 1,000 evaluation users)

Every order below reranks the same lists: 50 candidates per user from the centered ALS + MiniLM +
text-popularity hybrid, 40 warm and 10 cold. Ranked jointly, no cold item reaches any user's top 50
(ridge shrinkage), so 10 slots are reserved for the best cold items (`--cold-slots`).

**One seed only. Nothing here is a confirmed result yet.**

- Run 1, LoRA trained on rated movies only (liked vs disliked):
  [`results/phase2/Qwen3-0.6B/seed0/summary.md`](results/phase2/Qwen3-0.6B/seed0/summary.md).
  **Negative result:** NDCG@10 0.150 against 0.167 for the untuned model and 0.226 for the hybrid.
  Validation AUC rose, but the model learned "liked vs disliked given the user rated it" and scored
  unrated movies above liked ones.
- Run 2, LoRA trained on the objective the test rewards (liked vs disliked or never rated, with 10% of
  warm titles held out as unseen-title validation; `--objective implicit`):
  [`results/phase2/Qwen3-0.6B/seed0-implicit/summary.md`](results/phase2/Qwen3-0.6B/seed0-implicit/summary.md).

| Order (run 2) | NDCG@10 | Recall@10 | Cold items in the top 10 | NDCG@5 among the 10 cold candidates |
|---|---|---|---|---|
| hybrid (the generator's order) | 0.226 | 0.290 | 0.00 | 0.458 |
| popularity | 0.205 | 0.260 | 0.00 | 0.463 |
| random (exact expectation) | 0.134 | 0.200 | 2.00 | 0.340 |
| untuned Qwen3-0.6B | 0.167 | 0.244 | 1.14 | 0.397 |
| LoRA | 0.216 | 0.303 | 0.34 | 0.481 |
| blend, w = 0.6 chosen on validation | 0.242 | 0.316 | 0.00 | 0.493 |

**Paired significance tests** (`python -m coldrec.significance --run <run folder>`,
[`significance.md`](results/phase2/Qwen3-0.6B/seed0-implicit/significance.md)). Both orders are scored
on the same 1,000 users, so the test works on each user's difference (paired bootstrap interval,
sign-flip permutation test, Wilcoxon signed-rank). They cover user sampling only, not a different
data split or training seed.

- LoRA vs hybrid, NDCG@10: -0.010, 95% interval [-0.026, +0.006], permutation p = 0.21. The mean
  difference is **not significant**. Wilcoxon gives p = 0.026 because the hybrid wins for more users
  (391 against 326), so the honest reading is "about equal on average, hybrid slightly more often
  better". On warm items alone the hybrid is better (-0.026, p = 0.008).
- LoRA vs popularity, NDCG@10: +0.011, p = 0.20, not significant. LoRA vs the untuned model: +0.049,
  p < 0.001, so tuning clearly helps.

**Cold items: two separate questions.** NDCG@10 on cold items inside the mixed list mostly counts how
many cold items an order lets into the top 10: a random order scores highest on it (0.104) simply
because it shows two cold items per list. That number is kept in `summary.md` but is not a measure of
ranking quality. Instead:

- *Exposure.* The hybrid and popularity never put a cold item in the top 10. LoRA shows 0.34 per list,
  the untuned model 1.14, random 2.0. LoRA training made the model show fewer cold items than before.
- *Ranking quality* (each user's 10 cold candidates ranked among themselves, NDCG@5, 603 users).
  LoRA 0.481 against the hybrid's 0.458: +0.023 [-0.011, +0.057], p = 0.18, **not significant**. LoRA
  against the untuned model: +0.083, p < 0.001. Every method beats random (0.340).

So the supported statements are: LoRA is the only competitive order that shows any cold item, tuning
improved the LLM's ordering of cold items, and it is not shown to order them better than the hybrid.

**Score blending** (`python -m coldrec.blend --run <run folder>`,
[`blend.md`](results/phase2/Qwen3-0.6B/seed0-implicit/blend.md)): `(1 - w) * z(hybrid) + w * z(LLM)`,
scores standardised inside each user's list, no new training. The weight is chosen on a validation
copy of the task built from training ratings only: the 278 users held out of LoRA training, the 296
warm titles the LoRA never saw as pseudo-cold items, and 10% of those users' training ratings as
pseudo-warm test (216 users have a relevant item in their list).

- Validation chose w = 0.6. On the test users the blend reaches NDCG@10 0.242 against the hybrid's
  0.226: +0.016 [+0.004, +0.028], permutation p = 0.007 (Wilcoxon p = 0.24: the gain comes from a
  minority of users with large improvements, wins and losses are about even at 330 against 315). It
  beats LoRA alone by +0.026 (p < 0.001). Among cold candidates it is +0.036 over the hybrid (p = 0.03).
- The blend puts cold items back at the bottom (0 in the top 10), because the hybrid's score for a
  cold item is far below its score for any warm item.
- The weight is poorly determined: with 216 validation users every w from 0.4 to 1.0 is within noise,
  and resampling the validation users moves the choice across that whole range. The equal mix
  (w = 0.5, no tuning) gives 0.243. **The rule for further seeds is fixed now: report the
  validation-chosen w and the equal mix on every seed.**
- Blending the hybrid with the *untuned* model (validation w = 0.15) gives +0.003, not significant,
  so the blend's gain comes from the tuning.

History of this result, for honesty: before the metric handled ties correctly (see below), validation
chose w = 1.0 and the blend showed no gain; the equal mix was then tried after seeing test results.
The tie fix changed the validation choice to 0.6 with no change to the procedure.

**Ties.** The saved LLM scores are bfloat16 logit differences and take only about 17 (untuned) or 30
(LoRA) distinct values in a 50-item list, so almost every list has ties near the top. The first
version of the metric broke ties by candidate position, which is the hybrid's order, and so lent the
LLM part of the hybrid's ranking. The metric now gives tied items the average of the rank positions
they share (`coldrec/metrics.py`); all numbers here were recomputed from the saved scores. Future
runs compute the Yes-minus-No score in float32, which removes the ties at the source.

Each folder also holds `rerank_metrics.csv`, `train_log.csv`, the cost files (LoRA: 10.1M trainable
parameters, 83 minutes, 10.5 GB peak memory, 1.05 s per user to rerank; the hybrid fits in 5 s) and
`run_info.json`. Reproduce with `python -m coldrec.phase2 --seed 0` and `python -m coldrec.phase2
--seed 0 --objective implicit --base-from results/phase2/Qwen3-0.6B/seed0`; rerunning a finished
folder recomputes the metrics from its cached scores. The model must already be in the local Hugging
Face cache. The two analysis commands above then run from the saved scores (blending needs the
trained adapter in the run folder to score the validation lists, about 7 minutes; later runs reuse
the cached scores).

Limitations so far: one seed, one model size, one epoch on about 28.5k examples (validation loss was
still falling); the base model has seen famous film titles in pretraining, so MovieLens may flatter
it; held-out ratings are a random sample, not the user's latest ratings, so the history shown to the
LLM can include movies rated after the one being predicted.

## License

MIT, see [`LICENSE`](LICENSE).

## Prior work

Mapping item attributes to the latent factors of a factorization model is not new: Gantner et al.,
*Learning Attribute-to-Feature Mappings for Cold-Start Recommendations* (ICDM 2010). Content-based
cold-item recommendation remains active, e.g. Meehan and Pauwels (arXiv:2604.12990, 2026). This
project's contribution is pairing that mapping with RLS and measuring the quality-against-cost
trade-off, then comparing it with a LoRA-tuned LLM reranker.
