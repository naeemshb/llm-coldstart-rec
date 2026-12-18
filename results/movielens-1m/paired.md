## Paired per-seed differences: movielens-1m

Each row compares A with B on the same split seeds. `A - B` is the mean per-seed difference with a 95% paired-bootstrap interval over seeds; p is a two-sided sign-flip permutation test. For MSE a negative difference means A is better; `A wins` counts the seeds where A is the better one.


**Does the personalised score add to text popularity?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map + text pop / genre | text popularity / genre | cold ndcg10 | 0.0954 | 0.0885 | +0.0070 [-0.0112, +0.0238] | 0.632 | 3 of 5 |
| RLS + map + text pop / tfidf | text popularity / tfidf | cold ndcg10 | 0.0540 | 0.0675 | -0.0135 [-0.0371, +0.0025] | 0.506 | 1 of 5 |
| RLS + map + text pop / minilm | text popularity / minilm | cold ndcg10 | 0.1128 | 0.1133 | -0.0006 [-0.0256, +0.0257] | 1.000 | 2 of 5 |
| ALS + map + text pop / genre | text popularity / genre | cold ndcg10 | 0.1059 | 0.0885 | +0.0174 [+0.0036, +0.0313] | 0.127 | 4 of 5 |
| ALS + map + text pop / tfidf | text popularity / tfidf | cold ndcg10 | 0.0694 | 0.0675 | +0.0019 [-0.0131, +0.0197] | 0.936 | 2 of 5 |
| ALS + map + text pop / minilm | text popularity / minilm | cold ndcg10 | 0.1147 | 0.1133 | +0.0014 [-0.0027, +0.0063] | 0.813 | 3 of 5 |

**Personalised score alone vs text popularity**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | text popularity / genre | cold ndcg10 | 0.0777 | 0.0885 | -0.0108 [-0.0219, +0.0003] | 0.246 | 1 of 5 |
| RLS + map / tfidf | text popularity / tfidf | cold ndcg10 | 0.0471 | 0.0675 | -0.0204 [-0.0424, -0.0019] | 0.124 | 1 of 5 |
| RLS + map / minilm | text popularity / minilm | cold ndcg10 | 0.0480 | 0.1133 | -0.0653 [-0.0975, -0.0303] | 0.061 | 0 of 5 |
| ALS + map / genre | text popularity / genre | cold ndcg10 | 0.1092 | 0.0885 | +0.0208 [+0.0099, +0.0334] | 0.061 | 5 of 5 |
| ALS + map / tfidf | text popularity / tfidf | cold ndcg10 | 0.0811 | 0.0675 | +0.0137 [-0.0060, +0.0332] | 0.372 | 3 of 5 |
| ALS + map / minilm | text popularity / minilm | cold ndcg10 | 0.1187 | 0.1133 | +0.0053 [-0.0176, +0.0330] | 0.813 | 3 of 5 |

**Text popularity vs random**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| text popularity / genre | random | cold ndcg10 | 0.0885 | 0.0270 | +0.0614 [+0.0336, +0.0942] | 0.061 | 5 of 5 |
| text popularity / tfidf | random | cold ndcg10 | 0.0675 | 0.0270 | +0.0404 [+0.0215, +0.0594] | 0.061 | 5 of 5 |
| text popularity / minilm | random | cold ndcg10 | 0.1133 | 0.0270 | +0.0863 [+0.0658, +0.1074] | 0.061 | 5 of 5 |

**MiniLM vs genre features**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / minilm | RLS + map / genre | cold ndcg10 | 0.0480 | 0.0777 | -0.0296 [-0.0397, -0.0187] | 0.061 | 0 of 5 |
| ALS + map / minilm | ALS + map / genre | cold ndcg10 | 0.1187 | 0.1092 | +0.0094 [-0.0040, +0.0229] | 0.313 | 3 of 5 |
| text popularity / minilm | text popularity / genre | cold ndcg10 | 0.1133 | 0.0885 | +0.0249 [-0.0067, +0.0548] | 0.253 | 3 of 5 |

**MiniLM vs TF-IDF features**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / minilm | RLS + map / tfidf | cold ndcg10 | 0.0480 | 0.0471 | +0.0009 [-0.0262, +0.0355] | 1.000 | 2 of 5 |
| ALS + map / minilm | ALS + map / tfidf | cold ndcg10 | 0.1187 | 0.0811 | +0.0375 [+0.0096, +0.0632] | 0.126 | 4 of 5 |

**Does the map lower cold rating error below the user mean?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | user mean | cold mse | 1.4389 | 1.0743 | +0.3646 [+0.3379, +0.3991] | 0.061 | 0 of 5 |
| RLS + map / tfidf | user mean | cold mse | 1.4125 | 1.0743 | +0.3382 [+0.3122, +0.3684] | 0.061 | 0 of 5 |
| RLS + map / minilm | user mean | cold mse | 1.3840 | 1.0743 | +0.3097 [+0.2839, +0.3355] | 0.061 | 0 of 5 |
| ALS + map / genre | user mean | cold mse | 2.1891 | 1.0743 | +1.1148 [+1.0560, +1.1728] | 0.061 | 0 of 5 |
| ALS + map / tfidf | user mean | cold mse | 2.1344 | 1.0743 | +1.0601 [+1.0058, +1.0992] | 0.061 | 0 of 5 |
| ALS + map / minilm | user mean | cold mse | 2.0507 | 1.0743 | +0.9764 [+0.9204, +1.0283] | 0.061 | 0 of 5 |

**Does the map lower cold rating error below the no-content fallback?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | RLS / none (mean item) | cold mse | 1.4389 | 1.5081 | -0.0692 [-0.0846, -0.0576] | 0.061 | 5 of 5 |
| RLS + map / tfidf | RLS / none (mean item) | cold mse | 1.4125 | 1.5081 | -0.0956 [-0.1095, -0.0820] | 0.061 | 5 of 5 |
| RLS + map / minilm | RLS / none (mean item) | cold mse | 1.3840 | 1.5081 | -0.1241 [-0.1446, -0.1036] | 0.061 | 5 of 5 |
| ALS + map / genre | ALS / none (mean item) | cold mse | 2.1891 | 2.5314 | -0.3423 [-0.3945, -0.2954] | 0.061 | 5 of 5 |
| ALS + map / tfidf | ALS / none (mean item) | cold mse | 2.1344 | 2.5314 | -0.3970 [-0.4479, -0.3384] | 0.061 | 5 of 5 |
| ALS + map / minilm | ALS / none (mean item) | cold mse | 2.0507 | 2.5314 | -0.4807 [-0.5344, -0.4246] | 0.061 | 5 of 5 |

**RLS vs ALS on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | ALS | warm mse | 0.9982 | 0.8046 | +0.1936 [+0.1811, +0.2042] | 0.061 | 0 of 5 |
| RLS | ALS | warm ndcg10 | 0.0367 | 0.1314 | -0.0948 [-0.1013, -0.0881] | 0.061 | 0 of 5 |

**Factor model vs user mean on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | user mean | warm mse | 0.9982 | 1.0728 | -0.0746 [-0.0916, -0.0611] | 0.061 | 5 of 5 |
| ALS | user mean | warm mse | 0.8046 | 1.0728 | -0.2683 [-0.2755, -0.2611] | 0.061 | 5 of 5 |

**Factor model vs popularity on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | popularity | warm ndcg10 | 0.0367 | 0.1238 | -0.0871 [-0.0921, -0.0794] | 0.061 | 0 of 5 |
| ALS | popularity | warm ndcg10 | 0.1314 | 0.1238 | +0.0077 [+0.0043, +0.0105] | 0.061 | 5 of 5 |
