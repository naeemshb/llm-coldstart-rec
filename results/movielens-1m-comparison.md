## Uncentered vs centered factor models: movielens-1m

Centered = user means subtracted before fitting and added back at prediction. Centered RLS therefore sketches the centered matrix and is NOT the RLS of the paper. Mean ± std over split seeds. Baselines (user mean, random, popularity, content kNN) are identical in both runs; see each run's summary.md.


### Cold items

| Method | Feature | Variant | MSE | Error rate (paper) | NDCG@10 | Recall@10 | Fit time (s) | Popularity corr. |
|---|---|---|---|---|---|---|---|---|
| RLS + map + text pop | genre | uncentered (paper) |  |  | 0.0964 ± 0.0388 | 0.0510 ± 0.0200 |  |  |
| RLS + map + text pop | genre | centered |  |  | 0.0977 ± 0.0297 | 0.0542 ± 0.0180 |  |  |
| RLS + map + text pop | minilm | uncentered (paper) |  |  | 0.1259 ± 0.0420 | 0.0653 ± 0.0247 |  |  |
| RLS + map + text pop | minilm | centered |  |  | 0.1211 ± 0.0369 | 0.0664 ± 0.0210 |  |  |
| RLS + map + text pop | tfidf | uncentered (paper) |  |  | 0.0801 ± 0.0290 | 0.0404 ± 0.0166 |  |  |
| RLS + map + text pop | tfidf | centered |  |  | 0.0886 ± 0.0275 | 0.0424 ± 0.0131 |  |  |
| RLS + map | genre | uncentered (paper) | 1.4522 ± 0.0437 | 0.8357 ± 0.0078 | 0.0733 ± 0.0275 | 0.0360 ± 0.0125 | 0.3040 ± 0.0126 | 0.0680 ± 0.0573 |
| RLS + map | genre | centered | 1.0759 ± 0.0212 | 0.8112 ± 0.0030 | 0.0395 ± 0.0081 | 0.0200 ± 0.0045 | 0.3683 ± 0.0148 | -0.1600 ± 0.0376 |
| RLS + map | minilm | uncentered (paper) | 1.3891 ± 0.0435 | 0.8457 ± 0.0073 | 0.0558 ± 0.0195 | 0.0290 ± 0.0113 | 0.3088 ± 0.0127 | 0.1515 ± 0.0335 |
| RLS + map | minilm | centered | 1.0737 ± 0.0211 | 0.8109 ± 0.0028 | 0.0312 ± 0.0047 | 0.0151 ± 0.0019 | 0.3731 ± 0.0148 | -0.0501 ± 0.0291 |
| RLS + map | tfidf | uncentered (paper) | 1.4236 ± 0.0457 | 0.8438 ± 0.0080 | 0.0644 ± 0.0194 | 0.0308 ± 0.0102 | 0.4360 ± 0.0125 | 0.1416 ± 0.0300 |
| RLS + map | tfidf | centered | 1.0739 ± 0.0210 | 0.8110 ± 0.0028 | 0.0386 ± 0.0052 | 0.0183 ± 0.0027 | 0.4995 ± 0.0143 | -0.0719 ± 0.0434 |
| RLS | none (mean item) | uncentered (paper) | 1.5292 ± 0.0499 | 0.8014 ± 0.0083 |  |  | 0.3037 ± 0.0126 |  |
| RLS | none (mean item) | centered | 1.0786 ± 0.0214 | 0.8115 ± 0.0033 |  |  | 0.3680 ± 0.0148 |  |
| ALS + map + text pop | genre | uncentered (paper) |  |  | 0.1020 ± 0.0335 | 0.0542 ± 0.0174 |  |  |
| ALS + map + text pop | genre | centered |  |  | 0.0973 ± 0.0329 | 0.0526 ± 0.0177 |  |  |
| ALS + map + text pop | minilm | uncentered (paper) |  |  | 0.1339 ± 0.0364 | 0.0702 ± 0.0205 |  |  |
| ALS + map + text pop | minilm | centered |  |  | 0.1341 ± 0.0445 | 0.0673 ± 0.0228 |  |  |
| ALS + map + text pop | tfidf | uncentered (paper) |  |  | 0.0995 ± 0.0324 | 0.0507 ± 0.0171 |  |  |
| ALS + map + text pop | tfidf | centered |  |  | 0.1016 ± 0.0352 | 0.0499 ± 0.0180 |  |  |
| ALS + map | genre | uncentered (paper) | 2.2071 ± 0.0778 | 0.8997 ± 0.0042 | 0.1036 ± 0.0326 | 0.0529 ± 0.0160 | 3.3199 ± 0.0385 | 0.3753 ± 0.0270 |
| ALS + map | genre | centered | 1.0493 ± 0.0183 | 0.8156 ± 0.0025 | 0.0517 ± 0.0158 | 0.0282 ± 0.0083 | 2.1492 ± 0.0375 | -0.1927 ± 0.0275 |
| ALS + map | minilm | uncentered (paper) | 2.0279 ± 0.0754 | 0.8871 ± 0.0045 | 0.1327 ± 0.0382 | 0.0699 ± 0.0190 | 3.3248 ± 0.0384 | 0.3720 ± 0.0345 |
| ALS + map | minilm | centered | 1.0170 ± 0.0175 | 0.8105 ± 0.0026 | 0.0424 ± 0.0139 | 0.0214 ± 0.0070 | 2.1540 ± 0.0375 | -0.1132 ± 0.0290 |
| ALS + map | tfidf | uncentered (paper) | 2.1321 ± 0.0803 | 0.8917 ± 0.0043 | 0.1053 ± 0.0280 | 0.0576 ± 0.0156 | 3.4513 ± 0.0383 | 0.3561 ± 0.0413 |
| ALS + map | tfidf | centered | 1.0190 ± 0.0168 | 0.8102 ± 0.0026 | 0.0635 ± 0.0202 | 0.0317 ± 0.0093 | 2.2803 ± 0.0379 | -0.1232 ± 0.0347 |
| ALS | none (mean item) | uncentered (paper) | 2.5753 ± 0.0771 | 0.9314 ± 0.0023 |  |  | 3.3195 ± 0.0385 |  |
| ALS | none (mean item) | centered | 1.0874 ± 0.0197 | 0.8213 ± 0.0026 |  |  | 2.1488 ± 0.0375 |  |

### Warm items

| Method | Feature | Variant | MSE | Error rate (paper) | NDCG@10 | Recall@10 | Fit time (s) | Popularity corr. |
|---|---|---|---|---|---|---|---|---|
| RLS (k=17) | - | uncentered (paper) | 1.0319 ± 0.0313 | 0.8088 ± 0.0029 | 0.0347 ± 0.0040 | 0.0354 ± 0.0038 | 0.2887 ± 0.0180 |  |
| RLS (k=17) | - | centered | 1.0641 ± 0.0113 | 0.8085 ± 0.0016 | 0.0174 ± 0.0024 | 0.0147 ± 0.0018 | 0.3516 ± 0.0155 |  |
| RLS | - | uncentered (paper) | 0.9977 ± 0.0136 | 0.8050 ± 0.0025 | 0.0358 ± 0.0047 | 0.0356 ± 0.0038 | 0.3037 ± 0.0126 |  |
| RLS | - | centered | 1.0593 ± 0.0098 | 0.8081 ± 0.0018 | 0.0257 ± 0.0026 | 0.0213 ± 0.0022 | 0.3680 ± 0.0148 |  |
| ALS (k=17) | - | uncentered (paper) | 0.8068 ± 0.0064 | 0.7720 ± 0.0013 | 0.1279 ± 0.0040 | 0.1208 ± 0.0038 | 3.0494 ± 0.0319 |  |
| ALS (k=17) | - | centered | 0.7770 ± 0.0052 | 0.7636 ± 0.0015 | 0.1132 ± 0.0029 | 0.0997 ± 0.0026 | 1.9813 ± 0.0267 |  |
| ALS | - | uncentered (paper) | 0.8048 ± 0.0064 | 0.7711 ± 0.0015 | 0.1291 ± 0.0036 | 0.1217 ± 0.0037 | 3.3195 ± 0.0385 |  |
| ALS | - | centered | 0.7753 ± 0.0055 | 0.7629 ± 0.0016 | 0.1143 ± 0.0031 | 0.1015 ± 0.0031 | 2.1488 ± 0.0375 |  |
