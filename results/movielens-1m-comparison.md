## Uncentered vs centered factor models: movielens-1m

Centered = user means subtracted before fitting and added back at prediction. Centered RLS therefore sketches the centered matrix and is NOT the RLS of the paper. Mean ± std over split seeds. Baselines (user mean, random, popularity, content kNN) are identical in both runs; see each run's summary.md.


### Cold items

| Method | Feature | Variant | MSE | NDCG@10 | Recall@10 | Fit time (s) | Popularity corr. |
|---|---|---|---|---|---|---|---|
| RLS + map + text pop | genre | uncentered (paper) |  | 0.0964 ± 0.0388 | 0.0510 ± 0.0200 |  |  |
| RLS + map + text pop | genre | centered |  | 0.0977 ± 0.0297 | 0.0542 ± 0.0180 |  |  |
| RLS + map + text pop | minilm | uncentered (paper) |  | 0.1259 ± 0.0420 | 0.0653 ± 0.0247 |  |  |
| RLS + map + text pop | minilm | centered |  | 0.1211 ± 0.0369 | 0.0664 ± 0.0210 |  |  |
| RLS + map + text pop | tfidf | uncentered (paper) |  | 0.0801 ± 0.0290 | 0.0404 ± 0.0166 |  |  |
| RLS + map + text pop | tfidf | centered |  | 0.0886 ± 0.0275 | 0.0424 ± 0.0131 |  |  |
| RLS + map | genre | uncentered (paper) | 1.4522 ± 0.0437 | 0.0733 ± 0.0275 | 0.0360 ± 0.0125 | 0.3080 ± 0.0158 | 0.0680 ± 0.0573 |
| RLS + map | genre | centered | 1.0759 ± 0.0212 | 0.0395 ± 0.0081 | 0.0200 ± 0.0045 | 0.3675 ± 0.0121 | -0.1600 ± 0.0376 |
| RLS + map | minilm | uncentered (paper) | 1.3891 ± 0.0435 | 0.0558 ± 0.0195 | 0.0290 ± 0.0113 | 0.3127 ± 0.0158 | 0.1515 ± 0.0335 |
| RLS + map | minilm | centered | 1.0737 ± 0.0211 | 0.0312 ± 0.0047 | 0.0151 ± 0.0019 | 0.3722 ± 0.0121 | -0.0501 ± 0.0291 |
| RLS + map | tfidf | uncentered (paper) | 1.4236 ± 0.0457 | 0.0644 ± 0.0194 | 0.0308 ± 0.0102 | 0.4383 ± 0.0161 | 0.1416 ± 0.0300 |
| RLS + map | tfidf | centered | 1.0739 ± 0.0210 | 0.0386 ± 0.0052 | 0.0183 ± 0.0027 | 0.4980 ± 0.0122 | -0.0719 ± 0.0434 |
| RLS | none (mean item) | uncentered (paper) | 1.5292 ± 0.0499 |  |  | 0.3077 ± 0.0158 |  |
| RLS | none (mean item) | centered | 1.0786 ± 0.0214 |  |  | 0.3672 ± 0.0121 |  |
| ALS + map + text pop | genre | uncentered (paper) |  | 0.1020 ± 0.0335 | 0.0542 ± 0.0174 |  |  |
| ALS + map + text pop | genre | centered |  | 0.0973 ± 0.0329 | 0.0526 ± 0.0177 |  |  |
| ALS + map + text pop | minilm | uncentered (paper) |  | 0.1339 ± 0.0364 | 0.0702 ± 0.0205 |  |  |
| ALS + map + text pop | minilm | centered |  | 0.1341 ± 0.0445 | 0.0673 ± 0.0228 |  |  |
| ALS + map + text pop | tfidf | uncentered (paper) |  | 0.0995 ± 0.0324 | 0.0507 ± 0.0171 |  |  |
| ALS + map + text pop | tfidf | centered |  | 0.1016 ± 0.0352 | 0.0499 ± 0.0180 |  |  |
| ALS + map | genre | uncentered (paper) | 2.2071 ± 0.0778 | 0.1036 ± 0.0326 | 0.0529 ± 0.0160 | 3.3304 ± 0.0547 | 0.3753 ± 0.0270 |
| ALS + map | genre | centered | 1.0493 ± 0.0183 | 0.0517 ± 0.0158 | 0.0282 ± 0.0083 | 2.1387 ± 0.0301 | -0.1927 ± 0.0275 |
| ALS + map | minilm | uncentered (paper) | 2.0279 ± 0.0754 | 0.1327 ± 0.0382 | 0.0699 ± 0.0190 | 3.3352 ± 0.0547 | 0.3720 ± 0.0345 |
| ALS + map | minilm | centered | 1.0170 ± 0.0175 | 0.0424 ± 0.0139 | 0.0214 ± 0.0070 | 2.1434 ± 0.0302 | -0.1132 ± 0.0290 |
| ALS + map | tfidf | uncentered (paper) | 2.1321 ± 0.0803 | 0.1053 ± 0.0280 | 0.0576 ± 0.0156 | 3.4608 ± 0.0550 | 0.3561 ± 0.0413 |
| ALS + map | tfidf | centered | 1.0190 ± 0.0168 | 0.0635 ± 0.0202 | 0.0317 ± 0.0093 | 2.2694 ± 0.0304 | -0.1232 ± 0.0347 |
| ALS | none (mean item) | uncentered (paper) | 2.5753 ± 0.0771 |  |  | 3.3301 ± 0.0547 |  |
| ALS | none (mean item) | centered | 1.0874 ± 0.0197 |  |  | 2.1384 ± 0.0301 |  |

### Warm items

| Method | Feature | Variant | MSE | NDCG@10 | Recall@10 | Fit time (s) | Popularity corr. |
|---|---|---|---|---|---|---|---|
| RLS | - | uncentered (paper) | 0.9977 ± 0.0136 | 0.0358 ± 0.0047 | 0.0356 ± 0.0038 | 0.3077 ± 0.0158 |  |
| RLS | - | centered | 1.0593 ± 0.0098 | 0.0257 ± 0.0026 | 0.0213 ± 0.0022 | 0.3672 ± 0.0121 |  |
| ALS | - | uncentered (paper) | 0.8048 ± 0.0064 | 0.1291 ± 0.0036 | 0.1217 ± 0.0037 | 3.3301 ± 0.0547 |  |
| ALS | - | centered | 0.7753 ± 0.0055 | 0.1143 ± 0.0031 | 0.1015 ± 0.0031 | 2.1384 ± 0.0301 |  |
