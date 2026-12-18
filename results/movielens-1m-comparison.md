## Uncentered vs centered factor models: movielens-1m

Centered = user means subtracted before fitting and added back at prediction. Centered RLS therefore sketches the centered matrix and is NOT the RLS of the paper. Mean ± std over split seeds. Baselines (user mean, random, popularity, content kNN) are identical in both runs; see each run's summary.md.


### Cold items

| Method | Feature | Variant | MSE | NDCG@10 | Recall@10 | Fit time (s) | Popularity corr. |
|---|---|---|---|---|---|---|---|
| RLS + map | genre | uncentered (paper) | 1.4389 ± 0.0417 | 0.0777 ± 0.0276 | 0.0372 ± 0.0118 | 0.3141 ± 0.0040 | 0.0706 ± 0.0298 |
| RLS + map | genre | centered | 1.0717 ± 0.0162 | 0.0386 ± 0.0085 | 0.0201 ± 0.0043 | 0.3676 ± 0.0232 | -0.1656 ± 0.0344 |
| RLS + map | minilm | uncentered (paper) | 1.3840 ± 0.0382 | 0.0480 ± 0.0336 | 0.0257 ± 0.0186 | 0.3190 ± 0.0039 | 0.1256 ± 0.0124 |
| RLS + map | minilm | centered | 1.0697 ± 0.0163 | 0.0287 ± 0.0043 | 0.0143 ± 0.0018 | 0.3724 ± 0.0233 | -0.0419 ± 0.0100 |
| RLS + map | tfidf | uncentered (paper) | 1.4125 ± 0.0390 | 0.0471 ± 0.0129 | 0.0241 ± 0.0084 | 0.4444 ± 0.0040 | 0.1237 ± 0.0114 |
| RLS + map | tfidf | centered | 1.0700 ± 0.0161 | 0.0350 ± 0.0044 | 0.0172 ± 0.0023 | 0.4973 ± 0.0236 | -0.0601 ± 0.0241 |
| RLS | none (mean item) | uncentered (paper) | 1.5081 ± 0.0452 |  |  | 0.3138 ± 0.0040 |  |
| RLS | none (mean item) | centered | 1.0744 ± 0.0163 |  |  | 0.3672 ± 0.0233 |  |
| ALS + map | genre | uncentered (paper) | 2.1891 ± 0.0625 | 0.1092 ± 0.0349 | 0.0541 ± 0.0187 | 3.3107 ± 0.0444 | 0.3709 ± 0.0290 |
| ALS + map | genre | centered | 1.0446 ± 0.0106 | 0.0519 ± 0.0223 | 0.0278 ± 0.0097 | 2.1548 ± 0.0505 | -0.2003 ± 0.0244 |
| ALS + map | minilm | uncentered (paper) | 2.0507 ± 0.0535 | 0.1187 ± 0.0430 | 0.0639 ± 0.0215 | 3.3156 ± 0.0445 | 0.3404 ± 0.0164 |
| ALS + map | minilm | centered | 1.0127 ± 0.0107 | 0.0349 ± 0.0160 | 0.0179 ± 0.0071 | 2.1598 ± 0.0504 | -0.1140 ± 0.0122 |
| ALS + map | tfidf | uncentered (paper) | 2.1344 ± 0.0534 | 0.0811 ± 0.0152 | 0.0462 ± 0.0108 | 3.4411 ± 0.0439 | 0.3314 ± 0.0281 |
| ALS + map | tfidf | centered | 1.0166 ± 0.0095 | 0.0498 ± 0.0124 | 0.0261 ± 0.0058 | 2.2865 ± 0.0501 | -0.1251 ± 0.0170 |
| ALS | none (mean item) | uncentered (paper) | 2.5314 ± 0.0384 |  |  | 3.3103 ± 0.0444 |  |
| ALS | none (mean item) | centered | 1.0824 ± 0.0136 |  |  | 2.1545 ± 0.0505 |  |

### Warm items

| Method | Feature | Variant | MSE | NDCG@10 | Recall@10 | Fit time (s) | Popularity corr. |
|---|---|---|---|---|---|---|---|
| RLS | - | uncentered (paper) | 0.9982 ± 0.0119 | 0.0367 ± 0.0057 | 0.0364 ± 0.0039 | 0.3138 ± 0.0040 |  |
| RLS | - | centered | 1.0597 ± 0.0061 | 0.0255 ± 0.0034 | 0.0207 ± 0.0029 | 0.3672 ± 0.0233 |  |
| ALS | - | uncentered (paper) | 0.8046 ± 0.0048 | 0.1314 ± 0.0036 | 0.1229 ± 0.0039 | 3.3103 ± 0.0444 |  |
| ALS | - | centered | 0.7742 ± 0.0035 | 0.1161 ± 0.0020 | 0.1024 ± 0.0025 | 2.1545 ± 0.0505 |  |
