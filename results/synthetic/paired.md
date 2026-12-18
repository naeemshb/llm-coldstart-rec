## Paired per-seed differences: synthetic (uncentered: RLS and ALS as in the paper)

Each row compares A with B on the same split seeds. `A - B` is the mean per-seed difference with a 95% paired-bootstrap interval over seeds; p is a two-sided sign-flip permutation test. For MSE and error rate (er) a negative difference means A is better; `A wins` counts the seeds where A is the better one.


**Does the personalised score add to text popularity?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map + text pop / genre | text popularity / genre | cold ndcg10 | 0.1022 | 0.1026 | -0.0003 [-0.0259, +0.0299] | 1.000 | 2 of 5 |
| RLS + map + text pop / tfidf | text popularity / tfidf | cold ndcg10 | 0.1056 | 0.0728 | +0.0328 [-0.0051, +0.0706] | 0.310 | 4 of 5 |
| ALS + map + text pop / genre | text popularity / genre | cold ndcg10 | 0.1362 | 0.1026 | +0.0336 [+0.0115, +0.0618] | 0.061 | 5 of 5 |
| ALS + map + text pop / tfidf | text popularity / tfidf | cold ndcg10 | 0.1267 | 0.0728 | +0.0538 [+0.0254, +0.0824] | 0.061 | 5 of 5 |

**Personalised score alone vs text popularity**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | text popularity / genre | cold ndcg10 | 0.1016 | 0.1026 | -0.0009 [-0.0257, +0.0291] | 0.938 | 2 of 5 |
| RLS + map / tfidf | text popularity / tfidf | cold ndcg10 | 0.1059 | 0.0728 | +0.0331 [-0.0074, +0.0731] | 0.248 | 4 of 5 |
| ALS + map / genre | text popularity / genre | cold ndcg10 | 0.1374 | 0.1026 | +0.0348 [+0.0117, +0.0626] | 0.061 | 5 of 5 |
| ALS + map / tfidf | text popularity / tfidf | cold ndcg10 | 0.1297 | 0.0728 | +0.0569 [+0.0307, +0.0841] | 0.061 | 5 of 5 |

**Text popularity vs random**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| text popularity / genre | random | cold ndcg10 | 0.1026 | 0.0837 | +0.0189 [-0.0007, +0.0414] | 0.189 | 4 of 5 |
| text popularity / tfidf | random | cold ndcg10 | 0.0728 | 0.0837 | -0.0108 [-0.0241, +0.0068] | 0.310 | 1 of 5 |

**Does the map lower cold rating error below the user mean?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | user mean | cold mse | 1.3857 | 1.2687 | +0.1169 [+0.0962, +0.1378] | 0.061 | 0 of 5 |
| RLS + map / tfidf | user mean | cold mse | 1.3407 | 1.2687 | +0.0720 [+0.0537, +0.0902] | 0.061 | 0 of 5 |
| ALS + map / genre | user mean | cold mse | 1.2545 | 1.2687 | -0.0142 [-0.0429, +0.0144] | 0.375 | 3 of 5 |
| ALS + map / tfidf | user mean | cold mse | 1.1913 | 1.2687 | -0.0774 [-0.1215, -0.0334] | 0.127 | 4 of 5 |

**Does the map lower cold rating error below the no-content fallback?**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS + map / genre | RLS / none (mean item) | cold mse | 1.3857 | 1.4373 | -0.0516 [-0.0670, -0.0347] | 0.061 | 5 of 5 |
| RLS + map / tfidf | RLS / none (mean item) | cold mse | 1.3407 | 1.4373 | -0.0966 [-0.1158, -0.0789] | 0.061 | 5 of 5 |
| ALS + map / genre | ALS / none (mean item) | cold mse | 1.2545 | 1.4282 | -0.1736 [-0.1988, -0.1485] | 0.061 | 5 of 5 |
| ALS + map / tfidf | ALS / none (mean item) | cold mse | 1.1913 | 1.4282 | -0.2368 [-0.2584, -0.2089] | 0.061 | 5 of 5 |

**RLS vs ALS on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | ALS | warm mse | 1.3127 | 0.9505 | +0.3622 [+0.3408, +0.3861] | 0.061 | 0 of 5 |
| RLS | ALS | warm ndcg10 | 0.0393 | 0.0768 | -0.0375 [-0.0393, -0.0341] | 0.061 | 0 of 5 |
| RLS | ALS | warm er | 0.8433 | 0.7892 | +0.0541 [+0.0459, +0.0628] | 0.061 | 0 of 5 |

**Factor model vs user mean on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | user mean | warm mse | 1.3127 | 1.2650 | +0.0476 [+0.0305, +0.0671] | 0.061 | 0 of 5 |
| ALS | user mean | warm mse | 0.9505 | 1.2650 | -0.3145 [-0.3326, -0.2960] | 0.061 | 5 of 5 |

**Factor model vs popularity on warm items**

| A | B | Metric | A | B | A - B [95% CI] | p | A wins |
|---|---|---|---|---|---|---|---|
| RLS | popularity | warm ndcg10 | 0.0393 | 0.1020 | -0.0627 [-0.0718, -0.0557] | 0.061 | 0 of 5 |
| ALS | popularity | warm ndcg10 | 0.0768 | 0.1020 | -0.0253 [-0.0377, -0.0167] | 0.061 | 0 of 5 |
