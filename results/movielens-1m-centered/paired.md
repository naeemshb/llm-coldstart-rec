## Paired per-seed differences: movielens-1m (centered: user means subtracted before RLS/ALS, so this RLS differs from the paper's)

Each row compares A with B on the same split seeds. `A - B` is the mean per-seed difference with a 95% paired-bootstrap interval over seeds; p is a two-sided sign-flip permutation test. For MSE and error rate (er) a negative difference means A is better; `A wins` counts the seeds where A is the better one.


**Does the personalised score add to text popularity?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map + text pop / genre | text popularity / genre | cold ndcg10 | 0.0977 | 0.1006 | -0.0030 [-0.0062, -0.0003] | 0.091 | 8 of 20 |
| RLS + map + text pop / tfidf | text popularity / tfidf | cold ndcg10 | 0.0886 | 0.0871 | +0.0014 [-0.0017, +0.0048] | 0.420 | 11 of 20 |
| RLS + map + text pop / minilm | text popularity / minilm | cold ndcg10 | 0.1211 | 0.1193 | +0.0018 [-0.0018, +0.0056] | 0.357 | 8 of 20 |
| ALS + map + text pop / genre | text popularity / genre | cold ndcg10 | 0.0973 | 0.1006 | -0.0033 [-0.0098, +0.0024] | 0.339 | 8 of 20 |
| ALS + map + text pop / tfidf | text popularity / tfidf | cold ndcg10 | 0.1016 | 0.0871 | +0.0145 [+0.0063, +0.0224] | 0.004 | 16 of 20 |
| ALS + map + text pop / minilm | text popularity / minilm | cold ndcg10 | 0.1341 | 0.1193 | +0.0148 [+0.0051, +0.0255] | 0.009 | 16 of 20 |

**Personalised score alone vs text popularity**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | text popularity / genre | cold ndcg10 | 0.0395 | 0.1006 | -0.0611 [-0.0741, -0.0482] | < 0.001 | 0 of 20 |
| RLS + map / tfidf | text popularity / tfidf | cold ndcg10 | 0.0386 | 0.0871 | -0.0486 [-0.0601, -0.0375] | < 0.001 | 0 of 20 |
| RLS + map / minilm | text popularity / minilm | cold ndcg10 | 0.0312 | 0.1193 | -0.0882 [-0.1041, -0.0720] | < 0.001 | 0 of 20 |
| ALS + map / genre | text popularity / genre | cold ndcg10 | 0.0517 | 0.1006 | -0.0489 [-0.0608, -0.0377] | < 0.001 | 1 of 20 |
| ALS + map / tfidf | text popularity / tfidf | cold ndcg10 | 0.0635 | 0.0871 | -0.0236 [-0.0323, -0.0149] | < 0.001 | 2 of 20 |
| ALS + map / minilm | text popularity / minilm | cold ndcg10 | 0.0424 | 0.1193 | -0.0769 [-0.0928, -0.0609] | < 0.001 | 0 of 20 |

**Text popularity vs random**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| text popularity / genre | random | cold ndcg10 | 0.1006 | 0.0274 | +0.0732 [+0.0595, +0.0869] | < 0.001 | 20 of 20 |
| text popularity / tfidf | random | cold ndcg10 | 0.0871 | 0.0274 | +0.0597 [+0.0476, +0.0725] | < 0.001 | 20 of 20 |
| text popularity / minilm | random | cold ndcg10 | 0.1193 | 0.0274 | +0.0919 [+0.0748, +0.1088] | < 0.001 | 20 of 20 |

**MiniLM vs genre features**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / minilm | RLS + map / genre | cold ndcg10 | 0.0312 | 0.0395 | -0.0084 [-0.0121, -0.0041] | 0.001 | 2 of 20 |
| ALS + map / minilm | ALS + map / genre | cold ndcg10 | 0.0424 | 0.0517 | -0.0093 [-0.0162, -0.0015] | 0.026 | 4 of 20 |
| text popularity / minilm | text popularity / genre | cold ndcg10 | 0.1193 | 0.1006 | +0.0187 [+0.0056, +0.0316] | 0.013 | 12 of 20 |

**MiniLM vs TF-IDF features**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / minilm | RLS + map / tfidf | cold ndcg10 | 0.0312 | 0.0386 | -0.0074 [-0.0096, -0.0051] | < 0.001 | 1 of 20 |
| ALS + map / minilm | ALS + map / tfidf | cold ndcg10 | 0.0424 | 0.0635 | -0.0211 [-0.0279, -0.0142] | < 0.001 | 2 of 20 |

**Does the map lower cold rating error below the user mean?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | user mean | cold mse | 1.0759 | 1.0785 | -0.0026 [-0.0030, -0.0022] | < 0.001 | 20 of 20 |
| RLS + map / tfidf | user mean | cold mse | 1.0739 | 1.0785 | -0.0047 [-0.0052, -0.0041] | < 0.001 | 20 of 20 |
| RLS + map / minilm | user mean | cold mse | 1.0737 | 1.0785 | -0.0049 [-0.0053, -0.0044] | < 0.001 | 20 of 20 |
| ALS + map / genre | user mean | cold mse | 1.0493 | 1.0785 | -0.0292 [-0.0338, -0.0245] | < 0.001 | 19 of 20 |
| ALS + map / tfidf | user mean | cold mse | 1.0190 | 1.0785 | -0.0595 [-0.0650, -0.0538] | < 0.001 | 20 of 20 |
| ALS + map / minilm | user mean | cold mse | 1.0170 | 1.0785 | -0.0615 [-0.0660, -0.0566] | < 0.001 | 20 of 20 |

**Does the map lower cold rating error below the no-content fallback?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | RLS / none (mean item) | cold mse | 1.0759 | 1.0786 | -0.0027 [-0.0030, -0.0023] | < 0.001 | 20 of 20 |
| RLS + map / tfidf | RLS / none (mean item) | cold mse | 1.0739 | 1.0786 | -0.0047 [-0.0053, -0.0042] | < 0.001 | 20 of 20 |
| RLS + map / minilm | RLS / none (mean item) | cold mse | 1.0737 | 1.0786 | -0.0049 [-0.0054, -0.0045] | < 0.001 | 20 of 20 |
| ALS + map / genre | ALS / none (mean item) | cold mse | 1.0493 | 1.0874 | -0.0381 [-0.0412, -0.0348] | < 0.001 | 20 of 20 |
| ALS + map / tfidf | ALS / none (mean item) | cold mse | 1.0190 | 1.0874 | -0.0684 [-0.0728, -0.0639] | < 0.001 | 20 of 20 |
| ALS + map / minilm | ALS / none (mean item) | cold mse | 1.0170 | 1.0874 | -0.0704 [-0.0736, -0.0671] | < 0.001 | 20 of 20 |

**RLS vs ALS on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | ALS | warm mse | 1.0593 | 0.7753 | +0.2840 [+0.2815, +0.2865] | < 0.001 | 0 of 20 |
| RLS | ALS | warm ndcg10 | 0.0257 | 0.1143 | -0.0886 [-0.0899, -0.0874] | < 0.001 | 0 of 20 |
| RLS | ALS | warm er | 0.8081 | 0.7629 | +0.0451 [+0.0443, +0.0460] | < 0.001 | 0 of 20 |
| RLS (k=17) | ALS (k=17) | warm er | 0.8085 | 0.7636 | +0.0449 [+0.0441, +0.0458] | < 0.001 | 0 of 20 |
| RLS (k=17) | ALS (k=17) | warm mse | 1.0641 | 0.7770 | +0.2872 [+0.2834, +0.2909] | < 0.001 | 0 of 20 |

**Rank 17 (the paper's) vs rank 25 on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS (k=17) | RLS | warm er | 0.8085 | 0.8081 | +0.0004 [-0.0001, +0.0010] | 0.152 | 6 of 20 |
| ALS (k=17) | ALS | warm er | 0.7636 | 0.7629 | +0.0006 [+0.0003, +0.0010] | 0.005 | 4 of 20 |

**Factor model vs user mean on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | user mean | warm mse | 1.0593 | 1.0730 | -0.0136 [-0.0157, -0.0115] | < 0.001 | 20 of 20 |
| ALS | user mean | warm mse | 0.7753 | 1.0730 | -0.2977 [-0.3000, -0.2955] | < 0.001 | 20 of 20 |

**Factor model vs popularity on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | popularity | warm ndcg10 | 0.0257 | 0.1226 | -0.0969 [-0.0987, -0.0950] | < 0.001 | 0 of 20 |
| ALS | popularity | warm ndcg10 | 0.1143 | 0.1226 | -0.0083 [-0.0095, -0.0070] | < 0.001 | 0 of 20 |
