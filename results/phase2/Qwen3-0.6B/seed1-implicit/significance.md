## Paired significance tests: Qwen/Qwen3-0.6B, seed 1, 1000 users, 10000 resamples

Each row compares order A with order B on the same users and lists. `A - B` is the mean per-user difference with a 95% paired-bootstrap interval; p-values are two-sided. Variation across data splits and training seeds is not included (one seed).

| A | B | Metric | Users | A | B | A - B [95% CI] | p (permutation) | p (Wilcoxon) | A better / B better / tie |
|---|---|---|---|---|---|---|---|---|---|
| llm-lora | hybrid | ndcg10_all | 1000 | 0.2450 | 0.2286 | +0.0164 [-0.0029, +0.0361] | 0.098 | 0.340 | 400 / 388 / 212 |
| llm-lora | hybrid | recall10_all | 1000 | 0.3606 | 0.3160 | +0.0446 [+0.0168, +0.0724] | 0.002 | 0.025 | 312 / 280 / 408 |
| llm-lora | hybrid | ndcg10_warm | 920 | 0.2549 | 0.2911 | -0.0362 [-0.0584, -0.0132] | 0.002 | < 0.001 | 318 / 430 / 172 |
| llm-lora | hybrid | ndcg5_coldonly | 578 | 0.5503 | 0.3621 | +0.1882 [+0.1539, +0.2235] | < 0.001 | < 0.001 | 341 / 165 / 72 |
| llm-lora | hybrid | ncold10_list | 1000 | 0.8450 | 0.0010 | +0.8440 [+0.7800, +0.9080] | < 0.001 | < 0.001 | 521 / 0 / 479 |
| llm-lora | popularity | ndcg10_all | 1000 | 0.2450 | 0.2253 | +0.0197 [-0.0010, +0.0402] | 0.062 | 0.075 | 418 / 378 / 204 |
| llm-lora | popularity | recall10_all | 1000 | 0.3606 | 0.3091 | +0.0515 [+0.0228, +0.0799] | < 0.001 | 0.011 | 320 / 285 / 395 |
| llm-lora | popularity | ndcg10_warm | 920 | 0.2549 | 0.2807 | -0.0259 [-0.0494, -0.0020] | 0.030 | 0.015 | 345 / 410 / 165 |
| llm-lora | popularity | ndcg5_coldonly | 578 | 0.5503 | 0.3580 | +0.1923 [+0.1565, +0.2284] | < 0.001 | < 0.001 | 338 / 173 / 67 |
| llm-lora | popularity | ncold10_list | 1000 | 0.8450 | 0.3960 | +0.4490 [+0.3750, +0.5220] | < 0.001 | < 0.001 | 398 / 150 / 452 |
| llm-lora | llm-base | ndcg10_all | 1000 | 0.2450 | 0.1806 | +0.0644 [+0.0465, +0.0821] | < 0.001 | < 0.001 | 470 / 286 / 244 |
| llm-lora | llm-base | recall10_all | 1000 | 0.3606 | 0.2726 | +0.0880 [+0.0617, +0.1147] | < 0.001 | < 0.001 | 361 / 196 / 443 |
| llm-lora | llm-base | ndcg10_warm | 920 | 0.2549 | 0.1972 | +0.0576 [+0.0383, +0.0776] | < 0.001 | < 0.001 | 417 / 268 / 235 |
| llm-lora | llm-base | ndcg5_coldonly | 578 | 0.5503 | 0.3888 | +0.1615 [+0.1294, +0.1933] | < 0.001 | < 0.001 | 316 / 143 / 119 |
| llm-lora | llm-base | ncold10_list | 1000 | 0.8450 | 1.0340 | -0.1890 [-0.2630, -0.1140] | < 0.001 | < 0.001 | 239 / 377 / 384 |
| hybrid | popularity | ndcg10_all | 1000 | 0.2286 | 0.2253 | +0.0033 [-0.0110, +0.0170] | 0.635 | 0.300 | 367 / 330 / 303 |
| hybrid | popularity | recall10_all | 1000 | 0.3160 | 0.3091 | +0.0069 [-0.0146, +0.0284] | 0.525 | 0.321 | 230 / 207 / 563 |
| hybrid | popularity | ndcg10_warm | 920 | 0.2911 | 0.2807 | +0.0103 [-0.0072, +0.0277] | 0.245 | 0.051 | 378 / 315 / 227 |
| hybrid | popularity | ndcg5_coldonly | 578 | 0.3621 | 0.3580 | +0.0041 [-0.0135, +0.0222] | 0.643 | 0.721 | 152 / 147 / 279 |
| hybrid | popularity | ncold10_list | 1000 | 0.0010 | 0.3960 | -0.3950 [-0.4370, -0.3540] | < 0.001 | < 0.001 | 0 / 306 / 694 |
| blend-llm-lora | hybrid | ndcg10_all | 1000 | 0.2450 | 0.2286 | +0.0164 [-0.0029, +0.0361] | 0.098 | 0.340 | 400 / 388 / 212 |
| blend-llm-lora | hybrid | recall10_all | 1000 | 0.3606 | 0.3160 | +0.0446 [+0.0168, +0.0724] | 0.002 | 0.025 | 312 / 280 / 408 |
| blend-llm-lora | hybrid | ndcg10_warm | 920 | 0.2549 | 0.2911 | -0.0362 [-0.0584, -0.0132] | 0.002 | < 0.001 | 318 / 430 / 172 |
| blend-llm-lora | hybrid | ndcg5_coldonly | 578 | 0.5503 | 0.3621 | +0.1882 [+0.1539, +0.2235] | < 0.001 | < 0.001 | 341 / 165 / 72 |
| blend-llm-lora | hybrid | ncold10_list | 1000 | 0.8450 | 0.0010 | +0.8440 [+0.7800, +0.9080] | < 0.001 | < 0.001 | 521 / 0 / 479 |
| blend-llm-lora | llm-lora | ndcg10_all | 1000 | 0.2450 | 0.2450 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
| blend-llm-lora | llm-lora | recall10_all | 1000 | 0.3606 | 0.3606 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
| blend-llm-lora | llm-lora | ndcg10_warm | 920 | 0.2549 | 0.2549 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 920 |
| blend-llm-lora | llm-lora | ndcg5_coldonly | 578 | 0.5503 | 0.5503 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 578 |
| blend-llm-lora | llm-lora | ncold10_list | 1000 | 0.8450 | 0.8450 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
| blend-llm-base | hybrid | ndcg10_all | 1000 | 0.2286 | 0.2286 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
| blend-llm-base | hybrid | recall10_all | 1000 | 0.3160 | 0.3160 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
| blend-llm-base | hybrid | ndcg10_warm | 920 | 0.2911 | 0.2911 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 920 |
| blend-llm-base | hybrid | ndcg5_coldonly | 578 | 0.3621 | 0.3621 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 578 |
| blend-llm-base | hybrid | ncold10_list | 1000 | 0.0010 | 0.0010 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
| blend-llm-lora | blend-llm-base | ndcg10_all | 1000 | 0.2450 | 0.2286 | +0.0164 [-0.0029, +0.0361] | 0.098 | 0.340 | 400 / 388 / 212 |
| blend-llm-lora | blend-llm-base | recall10_all | 1000 | 0.3606 | 0.3160 | +0.0446 [+0.0168, +0.0724] | 0.002 | 0.025 | 312 / 280 / 408 |
| blend-llm-lora | blend-llm-base | ndcg10_warm | 920 | 0.2549 | 0.2911 | -0.0362 [-0.0584, -0.0132] | 0.002 | < 0.001 | 318 / 430 / 172 |
| blend-llm-lora | blend-llm-base | ndcg5_coldonly | 578 | 0.5503 | 0.3621 | +0.1882 [+0.1539, +0.2235] | < 0.001 | < 0.001 | 341 / 165 / 72 |
| blend-llm-lora | blend-llm-base | ncold10_list | 1000 | 0.8450 | 0.0010 | +0.8440 [+0.7800, +0.9080] | < 0.001 | < 0.001 | 521 / 0 / 479 |
