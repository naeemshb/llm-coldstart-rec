# Efficient cold-start recommendation with randomized matrix recovery and language-model adaptation

**Question.** How much recommendation quality can language models add while keeping the computational
efficiency of randomized matrix recovery?

- **Phase 1:** for *cold* items (no ratings at all), can text features map an item to the
  latent factors of RLS or ALS, and does a pretrained text encoder beat simple genre and TF-IDF features?
- **Phase 2:** does LoRA fine-tuning a small LLM improve a reranker over the same candidate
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

### Phase 2: LLM reranker (Qwen3-0.6B, 3 seeds, 1,000 evaluation users each)

Every order below reranks the same lists: 50 candidates per user from the centered ALS + MiniLM +
text-popularity hybrid, 40 warm and 10 cold. Ranked jointly, almost no cold item reaches a user's top
50 (ridge shrinkage), so 10 slots are reserved for the best cold items (`--cold-slots`). Each seed is
a new cold-item split, new candidate lists, new evaluation users and a separately trained LoRA
adapter. Full tables: [`results/phase2/Qwen3-0.6B/aggregate.md`](results/phase2/Qwen3-0.6B/aggregate.md)
(`python -m coldrec.aggregate --runs results/phase2/Qwen3-0.6B/seed*-implicit`).

| Order | NDCG@10, mean ± std over seeds | Seed 0 / 1 / 2 | Cold items in the top 10 | NDCG@5 among the 10 cold candidates |
|---|---|---|---|---|
| random (exact expectation) | 0.135 ± 0.002 | 0.134 / 0.132 / 0.137 | 2.00 | 0.345 |
| untuned Qwen3-0.6B | 0.179 ± 0.010 | 0.167 / 0.181 / 0.190 | 1.40 | 0.397 |
| hybrid (the generator's order) | 0.219 ± 0.011 | 0.226 / 0.229 / 0.203 | 0.01 | 0.481 |
| popularity | 0.226 ± 0.018 | 0.205 / 0.225 / 0.249 | 0.69 | 0.414 |
| LoRA | 0.236 ± 0.014 | 0.216 / 0.245 / 0.246 | 0.64 | 0.579 |
| blend, w chosen on validation | 0.241 ± 0.004 | 0.242 / 0.245 / 0.236 | 0.32 | 0.594 |
| blend, equal mix (w = 0.5) | 0.245 ± 0.009 | 0.243 / 0.257 / 0.236 | 0.04 | 0.585 |

LoRA is trained on the objective the test rewards: liked vs disliked or never rated, with 10% of warm
titles held out as unseen-title validation (`--objective implicit`). The blend is
`(1 - w) * z(hybrid) + w * z(LoRA)` with scores standardised inside each user's list
(`python -m coldrec.blend`); it needs no further training.

What the three seeds support (paired tests over the same users inside each seed, `python -m
coldrec.significance`; "p" is a sign-flip permutation test):

1. **The equal-mix blend beats the hybrid in every seed**: +0.017 (p = 0.002), +0.028 (p < 0.001),
   +0.034 (p < 0.001), on average +0.026 NDCG@10, about 12% relative. On seed 0 the equal mix was
   first tried after a result had been seen; for seeds 1 and 2 it was fixed before the runs. The
   validation-chosen weight also beats the hybrid in every seed (+0.016, +0.016, +0.034), but the
   weight itself is unstable (0.6, 1.0, 0.5) because only about 200 validation users are available.
2. **The blend does not reliably beat plain popularity.** Equal mix against popularity: +0.038
   (p < 0.001), +0.032 (p < 0.001), -0.013 (p = 0.12). On seed 2 popularity alone (0.249) is the best
   single order and beats the hybrid by 0.046. Popularity is a strong baseline on MovieLens and any
   claim has to be stated against it.
3. **LoRA alone is not reliably better than the hybrid**: -0.010 (p = 0.21), +0.016 (p = 0.10), +0.043
   (p < 0.001). It is behind the hybrid on warm items in every seed (-0.026, -0.036, -0.024) and never
   significantly ahead of popularity.
4. **Tuning is what makes the LLM useful.** LoRA beats the untuned model in every seed (+0.049,
   +0.064, +0.056, all p < 0.001), and blending the hybrid with the untuned model gains almost nothing
   (+0.003 on average).
5. **Cold items, two separate questions.** *Ranking quality:* among each user's 10 cold candidates
   ranked on their own (NDCG@5), LoRA is ahead of the hybrid in every seed (+0.023, p = 0.18; +0.188
   and +0.084, both p < 0.001) and far ahead of the untuned model (+0.18 on average). *Exposure:* the
   hybrid shows essentially no cold item in the top 10, LoRA shows 0.34 to 0.84 per list, and the
   equal-mix blend puts cold items back at the bottom (0.04), because the hybrid's score for a cold
   item is far below its score for any warm item. NDCG@10 on cold items inside the mixed list mostly
   counts exposure (a random order scores well on it), so it is kept in each `summary.md` but not
   used as a measure of ranking.
6. **Cost.** LoRA: 10.1M trainable parameters (1.7% of the model), about 81 minutes of training per
   seed on an M3 Pro laptop, 10.5 to 13.7 GB peak memory, 1.05 s per user to rerank 50 candidates.
   The hybrid fits in about 5 s and ranks instantly. The gain is +0.026 NDCG@10 for roughly a
   thousand times the compute.

An earlier run trained LoRA on rated movies only (liked vs disliked,
[`seed0/summary.md`](results/phase2/Qwen3-0.6B/seed0/summary.md)) and was a **negative result**:
NDCG@10 0.150 against 0.167 for the untuned model. Validation AUC rose, but the model learned "liked
vs disliked given that the user rated it" and scored unrated movies above liked ones.

A plain-language walk-through of every table is in [`docs/walkthrough.md`](docs/walkthrough.md) and
a short report in [`docs/report.md`](docs/report.md).

**Ties.** Seed 0's saved LLM scores are bfloat16 logit differences and take only about 17 (untuned)
or 30 (LoRA) distinct values in a 50-item list, so almost every list has ties near the top. The first
version of the metric broke ties by candidate position, which is the hybrid's order, and so lent the
LLM part of the hybrid's ranking. The metric now gives tied items the average of the rank positions
they share (`coldrec/metrics.py`), and seed 0 was recomputed from its saved scores. Seeds 1 and 2
compute the Yes-minus-No score in float32, which removes the ties at the source.

Each run folder holds `summary.md`, `rerank_metrics.csv`, `significance.md`, `blend.md`,
`train_log.csv`, the cost files and `run_info.json`. Reproduce one seed with

```bash
.venv/bin/python -m coldrec.phase2 --seed 1 --objective implicit      # about 2 hours on an M3 Pro
.venv/bin/python -m coldrec.blend --run results/phase2/Qwen3-0.6B/seed1-implicit
.venv/bin/python -m coldrec.significance --run results/phase2/Qwen3-0.6B/seed1-implicit
```

Rerunning a finished folder recomputes the metrics from its cached scores. The model must already be
in the local Hugging Face cache; the code never downloads it.

Limitations: three seeds, one dataset, one model size, one epoch on about 28.5k examples (validation loss was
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
