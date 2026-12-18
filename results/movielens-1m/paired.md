## Paired per-seed differences: movielens-1m (uncentered: RLS and ALS as in the paper)

Each row compares A with B on the same split seeds. `A - B` is the mean per-seed difference with a 95% paired-bootstrap interval over seeds; p is a two-sided sign-flip permutation test. For MSE and error rate (er) a negative difference means A is better; `A wins` counts the seeds where A is the better one.


**Does the personalised score add to text popularity?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map + text pop / genre | text popularity / genre | cold ndcg10 | 0.0964 | 0.1006 | -0.0043 [-0.0124, +0.0038] | 0.342 | 6 of 20 |
| RLS + map + text pop / tfidf | text popularity / tfidf | cold ndcg10 | 0.0801 | 0.0871 | -0.0070 [-0.0182, +0.0024] | 0.244 | 7 of 20 |
| RLS + map + text pop / minilm | text popularity / minilm | cold ndcg10 | 0.1259 | 0.1193 | +0.0066 [-0.0026, +0.0171] | 0.229 | 10 of 20 |
| ALS + map + text pop / genre | text popularity / genre | cold ndcg10 | 0.1020 | 0.1006 | +0.0013 [-0.0074, +0.0097] | 0.778 | 13 of 20 |
| ALS + map + text pop / tfidf | text popularity / tfidf | cold ndcg10 | 0.0995 | 0.0871 | +0.0123 [+0.0050, +0.0201] | 0.004 | 15 of 20 |
| ALS + map + text pop / minilm | text popularity / minilm | cold ndcg10 | 0.1339 | 0.1193 | +0.0146 [+0.0058, +0.0245] | 0.004 | 13 of 20 |

**Personalised score alone vs text popularity**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | text popularity / genre | cold ndcg10 | 0.0733 | 0.1006 | -0.0273 [-0.0420, -0.0136] | < 0.001 | 3 of 20 |
| RLS + map / tfidf | text popularity / tfidf | cold ndcg10 | 0.0644 | 0.0871 | -0.0228 [-0.0348, -0.0113] | 0.001 | 2 of 20 |
| RLS + map / minilm | text popularity / minilm | cold ndcg10 | 0.0558 | 0.1193 | -0.0635 [-0.0814, -0.0454] | < 0.001 | 0 of 20 |
| ALS + map / genre | text popularity / genre | cold ndcg10 | 0.1036 | 0.1006 | +0.0030 [-0.0083, +0.0139] | 0.611 | 12 of 20 |
| ALS + map / tfidf | text popularity / tfidf | cold ndcg10 | 0.1053 | 0.0871 | +0.0182 [+0.0101, +0.0261] | < 0.001 | 17 of 20 |
| ALS + map / minilm | text popularity / minilm | cold ndcg10 | 0.1327 | 0.1193 | +0.0134 [+0.0011, +0.0264] | 0.059 | 12 of 20 |

**Text popularity vs random**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| text popularity / genre | random | cold ndcg10 | 0.1006 | 0.0274 | +0.0732 [+0.0595, +0.0869] | < 0.001 | 20 of 20 |
| text popularity / tfidf | random | cold ndcg10 | 0.0871 | 0.0274 | +0.0597 [+0.0476, +0.0725] | < 0.001 | 20 of 20 |
| text popularity / minilm | random | cold ndcg10 | 0.1193 | 0.0274 | +0.0919 [+0.0748, +0.1088] | < 0.001 | 20 of 20 |

**MiniLM vs genre features**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / minilm | RLS + map / genre | cold ndcg10 | 0.0558 | 0.0733 | -0.0175 [-0.0278, -0.0070] | 0.006 | 5 of 20 |
| ALS + map / minilm | ALS + map / genre | cold ndcg10 | 0.1327 | 0.1036 | +0.0291 [+0.0156, +0.0452] | < 0.001 | 17 of 20 |
| text popularity / minilm | text popularity / genre | cold ndcg10 | 0.1193 | 0.1006 | +0.0187 [+0.0056, +0.0316] | 0.013 | 12 of 20 |

**MiniLM vs TF-IDF features**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / minilm | RLS + map / tfidf | cold ndcg10 | 0.0558 | 0.0644 | -0.0086 [-0.0192, +0.0032] | 0.156 | 6 of 20 |
| ALS + map / minilm | ALS + map / tfidf | cold ndcg10 | 0.1327 | 0.1053 | +0.0274 [+0.0121, +0.0413] | 0.003 | 17 of 20 |

**Does the map lower cold rating error below the user mean?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | user mean | cold mse | 1.4522 | 1.0785 | +0.3737 [+0.3513, +0.3957] | < 0.001 | 0 of 20 |
| RLS + map / tfidf | user mean | cold mse | 1.4236 | 1.0785 | +0.3451 [+0.3216, +0.3671] | < 0.001 | 0 of 20 |
| RLS + map / minilm | user mean | cold mse | 1.3891 | 1.0785 | +0.3106 [+0.2889, +0.3319] | < 0.001 | 0 of 20 |
| ALS + map / genre | user mean | cold mse | 2.2071 | 1.0785 | +1.1286 [+1.0937, +1.1662] | < 0.001 | 0 of 20 |
| ALS + map / tfidf | user mean | cold mse | 2.1321 | 1.0785 | +1.0535 [+1.0187, +1.0906] | < 0.001 | 0 of 20 |
| ALS + map / minilm | user mean | cold mse | 2.0279 | 1.0785 | +0.9494 [+0.9162, +0.9872] | < 0.001 | 0 of 20 |

**Does the map lower cold rating error below the no-content fallback?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | RLS / none (mean item) | cold mse | 1.4522 | 1.5292 | -0.0769 [-0.0864, -0.0680] | < 0.001 | 20 of 20 |
| RLS + map / tfidf | RLS / none (mean item) | cold mse | 1.4236 | 1.5292 | -0.1056 [-0.1175, -0.0933] | < 0.001 | 20 of 20 |
| RLS + map / minilm | RLS / none (mean item) | cold mse | 1.3891 | 1.5292 | -0.1401 [-0.1511, -0.1284] | < 0.001 | 20 of 20 |
| ALS + map / genre | ALS / none (mean item) | cold mse | 2.2071 | 2.5753 | -0.3682 [-0.3907, -0.3461] | < 0.001 | 20 of 20 |
| ALS + map / tfidf | ALS / none (mean item) | cold mse | 2.1321 | 2.5753 | -0.4433 [-0.4693, -0.4152] | < 0.001 | 20 of 20 |
| ALS + map / minilm | ALS / none (mean item) | cold mse | 2.0279 | 2.5753 | -0.5474 [-0.5803, -0.5138] | < 0.001 | 20 of 20 |

**RLS vs ALS on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | ALS | warm mse | 0.9977 | 0.8048 | +0.1929 [+0.1869, +0.1992] | < 0.001 | 0 of 20 |
| RLS | ALS | warm ndcg10 | 0.0358 | 0.1291 | -0.0933 [-0.0958, -0.0907] | < 0.001 | 0 of 20 |
| RLS | ALS | warm er | 0.8050 | 0.7711 | +0.0339 [+0.0325, +0.0353] | < 0.001 | 0 of 20 |
| RLS (k=17) | ALS (k=17) | warm er | 0.8088 | 0.7720 | +0.0368 [+0.0356, +0.0380] | < 0.001 | 0 of 20 |
| RLS (k=17) | ALS (k=17) | warm mse | 1.0319 | 0.8068 | +0.2251 [+0.2128, +0.2387] | < 0.001 | 0 of 20 |

**Rank 17 (the paper's) vs rank 25 on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS (k=17) | RLS | warm er | 0.8088 | 0.8050 | +0.0038 [+0.0023, +0.0051] | < 0.001 | 3 of 20 |
| ALS (k=17) | ALS | warm er | 0.7720 | 0.7711 | +0.0009 [+0.0004, +0.0014] | 0.003 | 5 of 20 |

**Factor model vs user mean on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | user mean | warm mse | 0.9977 | 1.0730 | -0.0752 [-0.0814, -0.0694] | < 0.001 | 20 of 20 |
| ALS | user mean | warm mse | 0.8048 | 1.0730 | -0.2682 [-0.2716, -0.2649] | < 0.001 | 20 of 20 |

**Factor model vs popularity on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | popularity | warm ndcg10 | 0.0358 | 0.1226 | -0.0868 [-0.0894, -0.0837] | < 0.001 | 0 of 20 |
| ALS | popularity | warm ndcg10 | 0.1291 | 0.1226 | +0.0065 [+0.0052, +0.0079] | < 0.001 | 20 of 20 |
