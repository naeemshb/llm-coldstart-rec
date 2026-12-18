# Efficient cold-start recommendation with randomized matrix recovery and language-model adaptation

**Question.** How much recommendation quality can language models add while keeping the computational
efficiency of randomized matrix recovery?

- **Phase 1 (this code):** for *cold* items (no ratings at all), can text features map an item to the
  latent factors of RLS or ALS, and does a pretrained text encoder beat simple genre and TF-IDF features?
- **Phase 2 (planned):** does LoRA fine-tuning a small LLM improve a reranker over the same candidate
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
.venv/bin/python -m pytest                                   # split, metrics, RLS, end-to-end tests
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

## Prior work

Mapping item attributes to the latent factors of a factorization model is not new: Gantner et al.,
*Learning Attribute-to-Feature Mappings for Cold-Start Recommendations* (ICDM 2010). Content-based
cold-item recommendation remains active, e.g. Meehan and Pauwels (arXiv:2604.12990, 2026). This
project's contribution is pairing that mapping with RLS and measuring the quality-against-cost
trade-off, then comparing it with a LoRA-tuned LLM reranker.
