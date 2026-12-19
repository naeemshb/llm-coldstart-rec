## Phase 2 over 3 seeds: Qwen3-0.6B

Each seed has its own cold-item split, candidate lists, 1,000 evaluation users and LoRA adapter. Mean ± std over seeds, then each seed's value. Tied scores share rank positions. Seed 0's LLM scores were saved in bfloat16 (many ties), later seeds in float32.


**NDCG@10**

| Order | Mean ± std | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| hybrid | 0.219 ± 0.011 | 0.226 | 0.229 | 0.203 |
| popularity | 0.226 ± 0.018 | 0.205 | 0.225 | 0.249 |
| random | 0.135 ± 0.002 | 0.134 | 0.132 | 0.137 |
| llm-base | 0.179 ± 0.010 | 0.167 | 0.181 | 0.190 |
| llm-lora | 0.236 ± 0.014 | 0.216 | 0.245 | 0.246 |
| blend-llm-lora | 0.241 ± 0.004 | 0.242 | 0.245 | 0.236 |
| equal-llm-lora | 0.245 ± 0.009 | 0.243 | 0.257 | 0.236 |
| blend-llm-base | 0.222 ± 0.009 | 0.228 | 0.229 | 0.209 |

**Recall@10**

| Order | Mean ± std | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| hybrid | 0.287 ± 0.025 | 0.289 | 0.316 | 0.256 |
| popularity | 0.311 ± 0.043 | 0.260 | 0.309 | 0.364 |
| random | 0.200 ± 0.000 | 0.200 | 0.200 | 0.200 |
| llm-base | 0.259 ± 0.012 | 0.244 | 0.273 | 0.259 |
| llm-lora | 0.343 ± 0.028 | 0.303 | 0.361 | 0.366 |
| blend-llm-lora | 0.328 ± 0.023 | 0.316 | 0.361 | 0.308 |
| equal-llm-lora | 0.326 ± 0.020 | 0.315 | 0.354 | 0.308 |
| blend-llm-base | 0.292 ± 0.023 | 0.297 | 0.316 | 0.261 |

**NDCG@10 warm**

| Order | Mean ± std | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| hybrid | 0.292 ± 0.000 | 0.292 | 0.291 | 0.292 |
| popularity | 0.267 ± 0.011 | 0.268 | 0.281 | 0.253 |
| random | 0.123 ± 0.001 | 0.124 | 0.121 | 0.123 |
| llm-base | 0.184 ± 0.010 | 0.182 | 0.197 | 0.173 |
| llm-lora | 0.263 ± 0.006 | 0.266 | 0.255 | 0.268 |
| blend-llm-lora | 0.297 ± 0.031 | 0.312 | 0.255 | 0.325 |
| equal-llm-lora | 0.322 ± 0.006 | 0.313 | 0.327 | 0.325 |
| blend-llm-base | 0.295 ± 0.004 | 0.295 | 0.291 | 0.301 |

**Cold items in top 10**

| Order | Mean ± std | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| hybrid | 0.01 ± 0.01 | 0.00 | 0.00 | 0.02 |
| popularity | 0.69 ± 0.71 | 0.00 | 0.40 | 1.67 |
| random | 2.00 ± 0.00 | 2.00 | 2.00 | 2.00 |
| llm-base | 1.40 ± 0.45 | 1.14 | 1.03 | 2.03 |
| llm-lora | 0.64 ± 0.22 | 0.34 | 0.84 | 0.72 |
| blend-llm-lora | 0.32 ± 0.37 | 0.00 | 0.84 | 0.11 |
| equal-llm-lora | 0.04 ± 0.05 | 0.00 | 0.00 | 0.11 |
| blend-llm-base | 0.01 ± 0.01 | 0.00 | 0.00 | 0.02 |

**NDCG@5 among cold candidates**

| Order | Mean ± std | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| hybrid | 0.481 ± 0.107 | 0.458 | 0.362 | 0.622 |
| popularity | 0.414 ± 0.043 | 0.463 | 0.358 | 0.420 |
| random | 0.345 ± 0.004 | 0.340 | 0.344 | 0.351 |
| llm-base | 0.397 ± 0.007 | 0.397 | 0.389 | 0.406 |
| llm-lora | 0.579 ± 0.094 | 0.481 | 0.550 | 0.706 |
| blend-llm-lora | 0.594 ± 0.105 | 0.493 | 0.550 | 0.739 |
| equal-llm-lora | 0.585 ± 0.109 | 0.500 | 0.515 | 0.739 |
| blend-llm-base | 0.494 ± 0.124 | 0.461 | 0.362 | 0.660 |

**Paired differences inside each seed** (A - B over the same users; permutation p in brackets)

| A | B | Metric | Mean difference | Seed 0 | Seed 1 | Seed 2 | Seeds with A ahead |
|---|---|---|---|---|---|---|---|
| llm-lora | hybrid | NDCG@10 | +0.0166 | -0.0098 (0.214) | +0.0164 (0.098) | +0.0434 (< 0.001) | 2 of 3 |
| llm-lora | hybrid | NDCG@5 among cold candidates | +0.0984 | +0.0228 (0.182) | +0.1882 (< 0.001) | +0.0841 (< 0.001) | 3 of 3 |
| llm-lora | popularity | NDCG@10 | +0.0093 | +0.0111 (0.195) | +0.0197 (0.062) | -0.0028 (0.766) | 2 of 3 |
| llm-lora | popularity | NDCG@5 among cold candidates | +0.1655 | +0.0178 (0.314) | +0.1923 (< 0.001) | +0.2863 (< 0.001) | 3 of 3 |
| llm-lora | llm-base | NDCG@10 | +0.0565 | +0.0491 (< 0.001) | +0.0644 (< 0.001) | +0.0561 (< 0.001) | 3 of 3 |
| llm-lora | llm-base | NDCG@5 among cold candidates | +0.1816 | +0.0832 (< 0.001) | +0.1615 (< 0.001) | +0.3001 (< 0.001) | 3 of 3 |
| blend-llm-lora | hybrid | NDCG@10 | +0.0219 | +0.0158 (0.007) | +0.0164 (0.098) | +0.0335 (< 0.001) | 3 of 3 |
| blend-llm-lora | hybrid | NDCG@5 among cold candidates | +0.1135 | +0.0356 (0.031) | +0.1882 (< 0.001) | +0.1166 (< 0.001) | 3 of 3 |
| equal-llm-lora | hybrid | NDCG@10 | +0.0262 | +0.0168 (0.002) | +0.0283 (< 0.001) | +0.0335 (< 0.001) | 3 of 3 |
| equal-llm-lora | hybrid | NDCG@5 among cold candidates | +0.1039 | +0.0422 (0.008) | +0.1531 (< 0.001) | +0.1166 (< 0.001) | 3 of 3 |
| equal-llm-lora | popularity | NDCG@10 | +0.0189 | +0.0377 (< 0.001) | +0.0316 (< 0.001) | -0.0126 (0.122) | 2 of 3 |
| equal-llm-lora | popularity | NDCG@5 among cold candidates | +0.1711 | +0.0371 (0.026) | +0.1572 (< 0.001) | +0.3188 (< 0.001) | 3 of 3 |
| blend-llm-lora | popularity | NDCG@10 | +0.0146 | +0.0367 (< 0.001) | +0.0197 (0.062) | -0.0126 (0.122) | 2 of 3 |
| blend-llm-lora | popularity | NDCG@5 among cold candidates | +0.1806 | +0.0306 (0.077) | +0.1923 (< 0.001) | +0.3188 (< 0.001) | 3 of 3 |
| popularity | hybrid | NDCG@10 | +0.0073 | -0.0209 (< 0.001) | -0.0033 (0.635) | +0.0461 (< 0.001) | 1 of 3 |
| popularity | hybrid | NDCG@5 among cold candidates | -0.0671 | +0.0050 (0.503) | -0.0041 (0.643) | -0.2023 (< 0.001) | 1 of 3 |
| equal-llm-lora | llm-lora | NDCG@10 | +0.0096 | +0.0266 (< 0.001) | +0.0119 (0.091) | -0.0098 (0.145) | 2 of 3 |
| equal-llm-lora | llm-lora | NDCG@5 among cold candidates | +0.0056 | +0.0193 (< 0.001) | -0.0351 (< 0.001) | +0.0325 (< 0.001) | 2 of 3 |
| blend-llm-base | hybrid | NDCG@10 | +0.0029 | +0.0026 (0.458) | +0.0000 (1.000) | +0.0062 (0.020) | 2 of 3 |
| blend-llm-base | hybrid | NDCG@5 among cold candidates | +0.0136 | +0.0033 (0.694) | +0.0000 (1.000) | +0.0377 (< 0.001) | 2 of 3 |

**Blend weight and LoRA cost per seed**

| Seed | Validation-chosen w | 95% range of w when validation users are resampled | Validation users | Training minutes | Peak memory (GB) | Seconds per user | AUC on unseen titles |
|---|---|---|---|---|---|---|---|
| 0 | 0.60 | 0.40 to 1.00 | 216 | 83 | 10.5 | 1.05 | 0.703 |
| 1 | 1.00 | 1.00 to 1.00 | 201 | 81 | 13.7 | 1.02 | 0.670 |
| 2 | 0.50 | 0.20 to 1.00 | 222 | 80 | 10.9 | 1.05 | 0.693 |
