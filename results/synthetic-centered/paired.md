## Paired per-seed differences: synthetic (centered: user means subtracted before RLS/ALS, so this RLS differs from the paper's)

Each row compares A with B on the same split seeds. `A - B` is the mean per-seed difference with a 95% paired-bootstrap interval over seeds; p is a two-sided sign-flip permutation test. For MSE and error rate (er) a negative difference means A is better; `A wins` counts the seeds where A is the better one.


**Does the personalised score add to text popularity?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map + text pop / genre | text popularity / genre | cold ndcg10 | 0.0949 | 0.1026 | -0.0077 [-0.0293, +0.0149] | 0.625 | 1 of 5 |
| RLS + map + text pop / tfidf | text popularity / tfidf | cold ndcg10 | 0.0853 | 0.0728 | +0.0125 [-0.0033, +0.0304] | 0.251 | 3 of 5 |
| ALS + map + text pop / genre | text popularity / genre | cold ndcg10 | 0.1302 | 0.1026 | +0.0277 [+0.0078, +0.0491] | 0.124 | 4 of 5 |
| ALS + map + text pop / tfidf | text popularity / tfidf | cold ndcg10 | 0.1291 | 0.0728 | +0.0563 [+0.0324, +0.0762] | 0.061 | 5 of 5 |

**Personalised score alone vs text popularity**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | text popularity / genre | cold ndcg10 | 0.0981 | 0.1026 | -0.0044 [-0.0266, +0.0176] | 0.753 | 3 of 5 |
| RLS + map / tfidf | text popularity / tfidf | cold ndcg10 | 0.0902 | 0.0728 | +0.0173 [-0.0027, +0.0356] | 0.188 | 4 of 5 |
| ALS + map / genre | text popularity / genre | cold ndcg10 | 0.1314 | 0.1026 | +0.0288 [+0.0091, +0.0490] | 0.124 | 4 of 5 |
| ALS + map / tfidf | text popularity / tfidf | cold ndcg10 | 0.1328 | 0.0728 | +0.0600 [+0.0331, +0.0775] | 0.061 | 5 of 5 |

**Text popularity vs random**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| text popularity / genre | random | cold ndcg10 | 0.1026 | 0.0837 | +0.0189 [-0.0007, +0.0414] | 0.189 | 4 of 5 |
| text popularity / tfidf | random | cold ndcg10 | 0.0728 | 0.0837 | -0.0108 [-0.0241, +0.0068] | 0.310 | 1 of 5 |

**Does the map lower cold rating error below the user mean?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | user mean | cold mse | 1.2481 | 1.2687 | -0.0207 [-0.0273, -0.0148] | 0.061 | 5 of 5 |
| RLS + map / tfidf | user mean | cold mse | 1.2433 | 1.2687 | -0.0255 [-0.0368, -0.0150] | 0.061 | 5 of 5 |
| ALS + map / genre | user mean | cold mse | 1.0950 | 1.2687 | -0.1738 [-0.1797, -0.1650] | 0.061 | 5 of 5 |
| ALS + map / tfidf | user mean | cold mse | 1.0012 | 1.2687 | -0.2675 [-0.2853, -0.2540] | 0.061 | 5 of 5 |

**Does the map lower cold rating error below the no-content fallback?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | RLS / none (mean item) | cold mse | 1.2481 | 1.2688 | -0.0207 [-0.0279, -0.0146] | 0.061 | 5 of 5 |
| RLS + map / tfidf | RLS / none (mean item) | cold mse | 1.2433 | 1.2688 | -0.0255 [-0.0373, -0.0148] | 0.061 | 5 of 5 |
| ALS + map / genre | ALS / none (mean item) | cold mse | 1.0950 | 1.2678 | -0.1729 [-0.1784, -0.1644] | 0.061 | 5 of 5 |
| ALS + map / tfidf | ALS / none (mean item) | cold mse | 1.0012 | 1.2678 | -0.2666 [-0.2852, -0.2529] | 0.061 | 5 of 5 |

**RLS vs ALS on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | ALS | warm mse | 1.4768 | 0.8283 | +0.6484 [+0.6195, +0.6782] | 0.061 | 0 of 5 |
| RLS | ALS | warm ndcg10 | 0.0247 | 0.0747 | -0.0500 [-0.0578, -0.0439] | 0.061 | 0 of 5 |
| RLS | ALS | warm er | 0.8471 | 0.7840 | +0.0631 [+0.0559, +0.0693] | 0.061 | 0 of 5 |

**Factor model vs user mean on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | user mean | warm mse | 1.4768 | 1.2650 | +0.2118 [+0.1813, +0.2558] | 0.061 | 0 of 5 |
| ALS | user mean | warm mse | 0.8283 | 1.2650 | -0.4367 [-0.4584, -0.4164] | 0.061 | 5 of 5 |

**Factor model vs popularity on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | popularity | warm ndcg10 | 0.0247 | 0.1020 | -0.0773 [-0.0862, -0.0694] | 0.061 | 0 of 5 |
| ALS | popularity | warm ndcg10 | 0.0747 | 0.1020 | -0.0273 [-0.0380, -0.0198] | 0.061 | 0 of 5 |
