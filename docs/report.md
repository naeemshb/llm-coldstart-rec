# Cold-start recommendation with randomized matrix recovery and a LoRA-tuned LLM reranker

Short technical report. Every number comes from a file under `results/`; the commands that produce
them are in the README. A plain-language explanation of each table is in `walkthrough.md`.

## Question

Randomized least squares (RLS, arXiv:2611.40333) recovers a rating matrix in one pass, about ten
times faster than alternating least squares (ALS). Neither can score an item with no ratings. This
project asks: (1) can item text give such *cold* items usable latent factors, and (2) how much does
a small LoRA-tuned language model add as a reranker, and at what cost?

## Setup

- **Data.** MovieLens-1M: 6,040 users, 3,706 movies, 1.0M ratings. Item text is one line:
  `Title (Year). Genres: A, B`.
- **Split.** 20% of movies are cold (all their ratings removed from training). 10% of the remaining
  ratings are held out as a warm check. Leakage is asserted in code.
- **Phase 1.** Fit RLS or ALS (rank 25) on warm movies; fit a ridge map from text features (genre
  multi-hot, TF-IDF, or MiniLM sentence embeddings) to the learned item factors; apply it to cold
  movies. All regularisation is tuned on *pseudo-cold* warm movies, never on test items. 20 split
  seeds, per-seed paired differences.
- **Phase 2.** A hybrid (centered ALS + MiniLM map + text-predicted popularity) proposes 50 candidates
  per user, 40 warm and 10 cold. Qwen3-0.6B reranks them: it reads up to 10 movies the user liked and
  one candidate, and the score is its Yes-minus-No logit. LoRA (rank 16, 10.1M parameters, 1.7% of
  the model) is trained for one epoch on about 28,500 examples built from training ratings only:
  liked movies as positives; disliked and never-rated movies as negatives. 3 seeds, 1,000 evaluation
  users each, paired tests over users.
- **Metrics.** MSE for rating error. NDCG@10 and Recall@10 for ranking, with rating ≥ 4 as relevant
  and an unrated movie counted as not relevant. Tied scores share their rank positions.

## Results

### Phase 1 (20 seeds)

| Finding | Evidence |
|---|---|
| Ranking cold items is mostly popularity prediction | Text-predicted popularity, identical for all users: NDCG@10 0.119. Best personalised method (ALS + MiniLM map + text popularity): 0.134. Random: 0.027. |
| Personalisation adds a small gain with ALS, none with RLS | ALS: +0.015 over text popularity (p = 0.004, 13 of 20 seeds). RLS: +0.007 (p = 0.23). |
| The text map lowers cold rating error only when ratings are centered | Centered ALS + MiniLM: MSE 1.017 against 1.079 for the user mean, in 20 of 20 seeds. Centered RLS: 1.074. Uncentered: 2.03 (ALS) and 1.39 (RLS), far worse than the user mean. |
| RLS is ten times faster and less accurate on warm items | 0.30 s against 3.3 s; MSE 0.998 against 0.805; NDCG@10 0.036 against 0.129 (popularity: 0.123). |
| A pretrained text encoder is not a uniform win | MiniLM beats genre features for popularity prediction (+0.019, p = 0.013) and for the uncentered ALS map (+0.029), but not for the centered maps. |

### Phase 2 (3 seeds)

| Order | NDCG@10 (mean ± std) | NDCG@5 among cold candidates |
|---|---|---|
| Random | 0.135 ± 0.002 | 0.345 |
| Untuned Qwen3-0.6B | 0.179 ± 0.010 | 0.397 |
| Hybrid | 0.219 ± 0.011 | 0.481 |
| Popularity | 0.226 ± 0.018 | 0.414 |
| LoRA | 0.236 ± 0.014 | 0.579 |
| Equal-mix blend of hybrid and LoRA | 0.245 ± 0.009 | 0.585 |

- **Blend against hybrid:** +0.017, +0.028, +0.034 NDCG@10 (p ≤ 0.002 in each seed), on average
  +0.026, about 12% relative. No additional training.
- **Blend against popularity:** +0.038, +0.032, −0.013 (the last not significant). Popularity is the
  best single order on one of the three splits.
- **LoRA against the untuned model:** +0.049, +0.064, +0.056 (p < 0.001 in each seed).
- **LoRA against the hybrid:** −0.010, +0.016, +0.043. Not consistent.
- **Cold items ranked among themselves:** LoRA is ahead of the hybrid in all three seeds (+0.023,
  +0.188, +0.084; significant in two).
- **Cost:** about 81 minutes of training per seed on an M3 Pro laptop, 10.5 to 13.7 GB peak memory,
  1.05 s per user to rerank 50 candidates. The hybrid fits in about 5 s.

## What went wrong along the way, and what it taught

1. **Uncentered factors gave cold ratings far worse than the user mean.** Without bias terms, ridge
   shrinks rarely rated movies toward a rating of 0. Centering on user means fixed the rating error
   and exposed that the good uncentered *ranking* had been popularity in disguise.
2. **The first LoRA run was worse than the untuned model** (0.150 against 0.167). It was trained on
   rated movies only, so it learned "liked versus disliked, given rated", while the test asks which
   of many mostly unrated candidates the user rated highly. Validation AUC rose throughout because
   validation asked the same wrong question.
3. **Ties inflated one result and hid another.** The first LLM scores were stored in 16-bit floats
   and tied in 99% of lists; the metric broke ties in the hybrid's order. An external review caught
   it. The metric now handles ties exactly, and the scores are computed in float32.
4. **A cold-item metric measured exposure, not ranking.** A random order scored best on it. It was
   replaced by two separate measures.
5. **Five seeds were not enough for phase 1.** With 5 seeds the personalisation gain looked like
   noise; with 20 and paired differences it is small but real for ALS.

## Limitations

- One dataset, on which popularity explains most of the ranking result and whose film titles the
  language model has seen in pretraining.
- Three seeds for phase 2; the blend's direction is consistent against the hybrid, its size is not
  pinned down, and it lost to popularity on one split.
- Held-out ratings are a random sample, not each user's latest, so a history can contain movies
  rated after the one being predicted.
- One model size and one epoch; validation loss was still falling.
- The blend ranks cold items well among themselves but returns them to the bottom of the mixed list.
- Relevance is judged inside the 50-candidate list, which contains about 12% of a user's relevant
  held-out movies.

## Conclusion

Text can give cold items factors that lower rating error with ALS, but not usefully with RLS, whose
factors carry too little signal for a map to copy. For ranking, popularity predicted from text does
most of the work. A LoRA-tuned 0.6B-parameter LLM is not better than a 5-second hybrid on its own,
but the two make different mistakes: an untuned equal mix of their scores beat the hybrid in every
seed, at roughly a thousand times the compute. Whether that trade is worth it depends on the
application; on this dataset plain popularity remains a baseline that the blend does not reliably
beat.
