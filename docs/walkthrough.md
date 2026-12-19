# Walk-through of every table

Each section says what the table shows, the two or three results that matter, and why they happen.
All numbers come from the files named in each section. Phase 1 is MovieLens-1M over 20 split seeds;
phase 2 is 3 seeds with 1,000 evaluation users each.

Words used throughout:

- **Cold item**: a movie with no ratings at all in training (20% of movies, chosen at random).
- **Warm item**: a movie the model has seen ratings for.
- **NDCG@10**: looks at a user's top 10. A movie the user rated 4 or 5 counts as a hit, and a hit near
  the top counts more. A movie the user never rated counts as a miss. 1.0 is a perfect list.
- **Paired difference**: two methods are scored on the same split (or the same users), and we look at
  the difference per split (or per user). What makes one split or user hard affects both methods and
  cancels out.

## Table 1. Phase 1, ranking cold items

File: `results/movielens-1m/summary.md`, cold section, NDCG@10 column. Differences:
`results/movielens-1m/paired.md`.

| Method | Genre | TF-IDF | MiniLM |
|---|---|---|---|
| Random | 0.027 | | |
| Content kNN | 0.028 | 0.024 | 0.025 |
| Text popularity (one list for everyone) | 0.101 | 0.087 | 0.119 |
| RLS + text map | 0.073 | 0.064 | 0.056 |
| ALS + text map | 0.104 | 0.105 | 0.133 |
| ALS + text map + text popularity | 0.102 | 0.100 | 0.134 |
| Oracle popularity (uses the true test counts) | 0.343 | | |

What it shows: for each user we rank all cold movies (about 740) and check the top 10.

1. **Most of the achievable score is popularity.** Predicting from a title and genres how many
   ratings a movie will get, and showing everyone the same list, scores 0.119. The best personalised
   method scores 0.134. So about nine tenths of the best result needs no personalisation. Why: a
   movie nobody rated counts as a miss, so hits sit in the movies many people rated.
2. **Text popularity is still far from the oracle.** It covers about 29% of the gap between random
   (0.027) and true popularity (0.343). A title and genre list hint at popularity (big genres,
   sequels, known names) but most of what makes a film popular is not in one line of text. The oracle
   is a ceiling for popularity only, not for the task.
3. **Personal taste adds a small real gain with ALS and none with RLS.** ALS + map + text popularity
   beats text popularity by +0.015 with MiniLM (p = 0.004, ahead in 13 of 20 seeds). With RLS the
   gain is within noise (p = 0.23). The spread between splits (about 0.04) is larger than this gain,
   which is why it only shows up in paired differences.
4. **Content kNN equals random.** It ranks by similarity to what the user liked and ignores
   popularity, and the metric rewards popularity.

A trap in this table: uncentered "ALS + text map" alone already scores 0.133. That is not taste. It
is popularity arriving another way, explained under table 2.

## Table 2. Phase 1, rating error on cold items

Files: cold section, MSE column of `results/movielens-1m/summary.md` (uncentered) and
`results/movielens-1m-centered/summary.md` (centered). The user mean scores 1.079.

| Method | Uncentered | Centered |
|---|---|---|
| RLS, no content | 1.529 | 1.079 |
| RLS + MiniLM map | 1.389 | 1.074 |
| ALS, no content | 2.575 | 1.087 |
| ALS + MiniLM map | 2.028 | 1.017 |

What it shows: how far the predicted rating of a cold movie is from the real one (lower is better).
"No content" gives every cold movie the average movie's factors. "Centered" subtracts each user's
own mean rating before fitting and adds it back afterwards.

1. **Uncentered, both models are far worse than just predicting the user's mean.** The models have
   no bias terms, so ridge regularisation pulls a rarely rated movie's factors toward a predicted
   rating of 0, not toward a normal rating near 3.6. The text map learns from those shrunk factors
   and predicts ratings that are much too low. (Why ALS is hit harder than RLS has not been
   investigated.)
2. **Centered, ALS + MiniLM beats the user mean in all 20 seeds: 1.017 against 1.079, about 6%.**
   Centered RLS gains 0.005, which has no practical value. The map can only pass on what the factor
   model learned. On warm items centered ALS reaches MSE 0.775, centered RLS only 1.059, barely
   better than the user mean (1.073), so there is little for the map to copy. The likely reason is
   that RLS's user factors are one random projection of a matrix that is 95% filled-in values, and
   it needs a very large lambda (100,000); the factor sizes themselves were not measured.
3. **Centering fixes the ratings and breaks the ranking.** Uncentered, a popular movie is shrunk
   less, so the size of its factors carries popularity, and the map learns that from text (its
   scores correlate +0.37 with true popularity). That is why the uncentered map ranks well (0.133)
   with wrong rating values. Centering makes the score mean "how far above this user's average",
   which removes the popularity signal (correlation -0.11) and drops the ranking to 0.042. Adding
   text popularity back restores it to 0.134. Rating error and top-10 ranking measure different
   things.

## Table 3. Phase 1, warm items, and the link to the RLS paper

Files: warm section of `results/movielens-1m/summary.md`;
`results/movielens-1m-diagnostics/top10.md`.

| Method | MSE | Error rate (paper) | NDCG@10 | Fit time |
|---|---|---|---|---|
| User mean | 1.073 | 0.810 | | |
| Popularity | | | 0.123 | |
| RLS, k = 25 | 0.998 | 0.805 | 0.036 | 0.30 s |
| RLS, k = 17 | 1.032 | 0.809 | 0.035 | 0.29 s |
| ALS, k = 25 | 0.805 | 0.771 | 0.129 | 3.3 s |
| ALS, k = 17 | 0.807 | 0.772 | 0.128 | 3.1 s |

What it shows: held-out ratings of movies the model has seen, as a check that the factor models work.

1. **ALS is more accurate, RLS is about ten times faster.** RLS builds the user factors in one
   random projection and solves each item once. ALS refits both sides many times using only the
   observed ratings. RLS has about 24% more squared error.
2. **On ranking, RLS is far below plain popularity (0.036 against 0.123).** Measured in the
   diagnostic file: an item's RLS score follows its average rating (rank correlation 0.90) more than
   its number of ratings (0.58); for ALS it is the reverse (0.66 and 0.89). RLS fills the top 10 with
   well-rated movies of middling popularity (about 630 ratings each, against 1,590 for ALS and 2,380
   for the ten most rated). The metric counts an unrated movie as a miss, so it rewards popularity.
3. **The paper's error rate compresses differences.** It counts a prediction as right only if,
   rounded to the nearest half star, it equals the true rating. Ratings are whole stars, so the
   prediction must land within 0.25 of the truth, and about 80% of predictions miss for every
   method. That is why the paper shows RLS about 3% behind ALS (0.7967 against 0.7705 at k = 17)
   while MSE shows 24%. This repository gets 0.809 and 0.772 at k = 17: ALS agrees to 0.002, RLS is
   0.012 higher, on a different split (warm items only, MSE at k = 25 as the main setting). On error
   rate RLS is only just better than the user mean (0.805 against 0.810).

## Table 4. Phase 2, the main reranking table

File: `results/phase2/Qwen3-0.6B/aggregate.md`. NDCG@10 inside the 50-candidate list.

| Order | Mean ± std | Seed 0 / 1 / 2 |
|---|---|---|
| Random | 0.135 ± 0.002 | 0.134 / 0.132 / 0.137 |
| Untuned Qwen3-0.6B | 0.179 ± 0.010 | 0.167 / 0.181 / 0.190 |
| Hybrid | 0.219 ± 0.011 | 0.226 / 0.229 / 0.203 |
| Popularity | 0.226 ± 0.018 | 0.205 / 0.225 / 0.249 |
| LoRA | 0.236 ± 0.014 | 0.216 / 0.245 / 0.246 |
| Equal-mix blend of hybrid and LoRA | 0.245 ± 0.009 | 0.243 / 0.257 / 0.236 |

What it shows: every method reorders the same 50 candidates per user (40 warm, 10 cold) proposed by
the hybrid (centered ALS + MiniLM map + text popularity). The LLM sees up to 10 movies the user liked
and one candidate, and answers Yes or No; the score is how much more it favours Yes.

1. **The untuned LLM beats random but loses to popularity.** It knows the films, but it does not know
   how this dataset works: which movies people tend to rate at all. It scores "would this person
   enjoy it", while the test rewards "did this person rate it 4 or 5", and unrated counts as a miss.
2. **LoRA tuning fixes most of that**: +0.057 over the untuned model on average, significant in every
   seed. It ends up level with popularity and with the hybrid, not clearly ahead of either.
3. **The hybrid and the LLM make different mistakes, so mixing them helps.** The equal mix is the
   best order on average and beats the hybrid in every seed.
4. **Cost.** LoRA trains for about 81 minutes per seed with 10.5 to 13.7 GB of memory and needs
   1.05 s per user to rerank. The hybrid fits in about 5 s.

## Table 5. Phase 2, paired tests

Files: `significance.md` in each seed folder; summary in `aggregate.md`. Differences in NDCG@10,
with the permutation p-value inside each seed.

| Comparison | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| LoRA − hybrid | −0.010 (0.21) | +0.016 (0.10) | +0.043 (< 0.001) |
| LoRA − popularity | +0.011 (0.20) | +0.020 (0.06) | −0.003 (0.77) |
| LoRA − untuned | +0.049 (< 0.001) | +0.064 (< 0.001) | +0.056 (< 0.001) |
| Equal mix − hybrid | +0.017 (0.002) | +0.028 (< 0.001) | +0.034 (< 0.001) |
| Equal mix − popularity | +0.038 (< 0.001) | +0.032 (< 0.001) | −0.013 (0.12) |
| Popularity − hybrid | −0.021 (< 0.001) | −0.003 (0.64) | +0.046 (< 0.001) |

What it shows: both methods are scored on the same 1,000 users, so each user gives one difference.

1. **Why paired.** Users differ a lot (some have many relevant movies in their list, some one). That
   spread makes each method's own confidence interval wide, and two wide intervals overlap even when
   one method is better for most users. The per-user difference removes the user's own difficulty.
   Example: on seed 0 the blend and the hybrid have overlapping intervals ([0.226, 0.260] and
   [0.211, 0.242]), yet the paired difference is +0.017 with p = 0.002.
2. **What holds in all three seeds:** LoRA beats the untuned model, and the equal mix beats the
   hybrid.
3. **What does not hold:** LoRA alone against the hybrid changes sign across seeds, and nothing beats
   popularity on seed 2. On that split popularity alone is the best single order.
4. **Limits.** A p-value inside one seed covers the choice of users only. Whether a result survives a
   new split and a new training run is what the three seeds are for, and three is a small number.

## Table 6. Phase 2, cold items: exposure against ranking quality

File: `aggregate.md`.

| Order | Cold items in the top 10 (of 10 slots) | NDCG@5 among the 10 cold candidates |
|---|---|---|
| Random | 2.00 | 0.345 |
| Untuned Qwen3-0.6B | 1.40 | 0.397 |
| Hybrid | 0.01 | 0.481 |
| Popularity | 0.69 | 0.414 |
| LoRA | 0.64 | 0.579 |
| Equal-mix blend | 0.04 | 0.585 |

What it shows: two different questions that the first version of the project mixed up.

1. **Exposure: does a cold movie reach the top 10 at all?** The hybrid essentially never shows one.
   Its predicted factors for a cold movie come from a ridge map, which shrinks them toward the
   average, and its predicted popularity is shrunk too, so every cold movie scores below every warm
   candidate. That is why the hybrid's NDCG on cold items in the mixed list is exactly 0 on seed 0: no
   cold item is ever in its top 10, so there is nothing to score. LoRA shows 0.3 to 0.8 per list.
2. **Ranking quality: among the cold candidates only, are the right ones on top?** Here every method
   sees the same 10 cold movies, so exposure cannot help. LoRA is ahead of the hybrid in every seed
   (+0.023 not significant, then +0.188 and +0.084, both p < 0.001), and LoRA tuning lifts the LLM
   from 0.397 to 0.579.
3. **Why the old cold metric was misleading.** NDCG@10 on cold items inside the mixed list mostly
   counts how many cold items an order lets into the top 10. A random order scored highest on it
   simply because it shows two cold items per list.
4. **The blend undoes the exposure.** It orders cold movies well among themselves (0.585) but puts
   them back at the bottom of the mixed list (0.04 in the top 10), because half its score is the
   hybrid's, and the hybrid's gap between warm and cold is huge. A product that wants cold items
   shown would need reserved slots or a different way of mixing.

## Table 7. Phase 2, blending

Files: `blend.md` and `blend_validation.csv` in each seed folder; last table of `aggregate.md`.

| Seed | Weight chosen on validation | Range when validation users are resampled | Blend at that weight − hybrid | Equal mix − hybrid |
|---|---|---|---|---|
| 0 | 0.60 | 0.40 to 1.00 | +0.016 | +0.017 |
| 1 | 1.00 (LoRA alone) | 1.00 to 1.00 | +0.016 | +0.028 |
| 2 | 0.50 | 0.20 to 1.00 | +0.034 | +0.034 |

What it shows: `blend = (1 − w) × hybrid + w × LoRA`, after putting both scores on the same scale
inside each user's list. No extra training.

1. **How the weight is chosen without touching test data.** A copy of the test task is built from
   training ratings only: the 5% of users held out of LoRA training, the 10% of warm titles LoRA never
   saw (playing the role of cold items), and 10% of those users' ratings as the held-out answers.
2. **The chosen weight is unstable (0.6, 1.0, 0.5).** Only about 200 validation users are usable, and
   on them a wide range of weights is within noise. The validation hybrid is also fit on less data,
   so it is weaker than the test-time hybrid, which tilts the choice toward the LLM.
3. **The plain 50/50 mix does as well or better and needs no tuning**, so it is the rule to report.
   On seed 0 it was tried after seeing results; on seeds 1 and 2 it was fixed in advance, and it won
   on both.
4. **Honest history.** Before the metric handled ties, seed 0's validation picked w = 1.0 and the blend
   looked useless. Seed 0's LLM scores were stored in a 16-bit format and tied constantly; the old
   metric broke ties in the hybrid's order, which flattered w = 1. The tie-aware metric changed the
   choice to 0.6.

## The five questions, with model answers

**Why does text-predicted popularity score as well as the personalised map on cold items?**
Because the test counts a movie the user never rated as a miss, hits are concentrated in movies that
many people rated. Guessing which cold movies will be widely rated, from the title and genres,
captures most of what can be captured (0.119 of the best method's 0.134). One line of text is not
enough to learn who in particular will like a new film, so personalisation adds only +0.015, and
only with ALS. And the uncentered map's own good ranking is mostly popularity too: its scores
correlate +0.37 with true popularity, and the ranking collapses to 0.042 when centering removes that.

**Why did the first LoRA run do worse than the untuned model?**
It was trained only on movies the user had rated: label 1 for ratings of 4 or 5, label 0 for lower.
So it learned "given that this user rated the movie, did they like it?". The test asks a different
question: out of 50 candidates, most of which the user never rated, which did they rate highly? The
model had never seen an unrated movie as a negative, so it scored unrated movies above liked ones
(NDCG@10 0.150 against 0.167 untuned). Its validation AUC went up the whole time, because validation
used the same wrong question. The fix was to add never-rated movies as negatives and to hold out
whole titles for validation.

**Why is the hybrid's cold score exactly zero?**
Because no cold movie ever reaches its top 10, so there is nothing to score. A cold movie's factors
come from a ridge map from text, which shrinks them toward the average movie, and its popularity is
also predicted from text and shrunk. A warm movie's popularity is known exactly. So every cold movie's
score sits below every warm candidate's. Ranked jointly, no cold movie even enters the top 50, which
is why 10 slots are reserved for them. The zero is about exposure, not about ordering cold movies
badly: ranked among themselves, the hybrid orders them better than random on average (0.481 against
0.345), though that varies a lot by split (0.458, 0.362 and 0.622).

**What does the paired test show that two separate confidence intervals do not?**
Each method's own interval includes how much users differ from one another, which is large and has
nothing to do with which method is better. Two such intervals can overlap heavily even when one
method wins for most users. The paired test uses each user's difference, in which the user's own
difficulty cancels, so it can detect a small consistent gain. On seed 0, blend and hybrid intervals
overlap, yet the paired difference is +0.017 with p = 0.002. It also shows the opposite case: LoRA
against the hybrid on seed 0 has p = 0.21 on the mean while the hybrid wins for more users, so "about
equal" is the honest reading.

**What should we run next, and why?**
1. A dataset where popularity is weaker and item text is richer (for example Amazon Reviews with
   product descriptions), because on MovieLens popularity explains most of the result and the LLM has
   seen the film titles in pretraining.
2. A time-based split, because held-out ratings here are random, so a user's history can contain
   movies rated after the one being predicted.
3. More seeds (five or more) before quoting the blend's gain as a number, because three seeds show the
   direction but not the size, and popularity won on one of them.
4. A blend that keeps cold items visible (reserved slots, or mixing ranks instead of scores), because
   the current blend ranks cold movies well but buries them.
5. A larger model or a second epoch only after those, because validation loss was still falling but
   the bigger questions are about the evaluation, not the model.
