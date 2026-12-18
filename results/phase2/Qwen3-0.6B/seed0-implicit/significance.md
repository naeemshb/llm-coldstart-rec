## Paired significance tests: Qwen/Qwen3-0.6B, seed 0, 1000 users, 10000 resamples

Each row compares order A with order B on the same users and lists. `A - B` is the mean per-user difference with a 95% paired-bootstrap interval; p-values are two-sided. Variation across data splits and training seeds is not included (one seed).

| A | B | Metric | Users | A | B | A - B [95% CI] | p (permutation) | p (Wilcoxon) | A better / B better / tie |
|---|---|---|---|---|---|---|---|---|---|
| llm-lora | hybrid | ndcg10_all | 1000 | 0.2144 | 0.2258 | -0.0114 [-0.0272, +0.0045] | 0.159 | 0.014 | 310 / 384 / 306 |
| llm-lora | hybrid | recall10_all | 1000 | 0.2986 | 0.2895 | +0.0091 [-0.0136, +0.0321] | 0.434 | 0.235 | 231 / 272 / 497 |
| llm-lora | hybrid | ndcg10_warm | 882 | 0.2638 | 0.2922 | -0.0284 [-0.0485, -0.0087] | 0.005 | < 0.001 | 282 / 393 / 207 |
| llm-lora | hybrid | ndcg10_cold | 603 | 0.0251 | 0.0000 | +0.0251 [+0.0189, +0.0315] | < 0.001 | < 0.001 | 65 / 0 / 538 |
| llm-lora | popularity | ndcg10_all | 1000 | 0.2144 | 0.2048 | +0.0096 [-0.0073, +0.0266] | 0.266 | 0.921 | 347 / 355 / 298 |
| llm-lora | popularity | recall10_all | 1000 | 0.2986 | 0.2597 | +0.0389 [+0.0148, +0.0632] | 0.002 | 0.334 | 262 / 266 / 472 |
| llm-lora | popularity | ndcg10_warm | 882 | 0.2638 | 0.2676 | -0.0038 [-0.0248, +0.0169] | 0.723 | 0.151 | 315 / 364 / 203 |
| llm-lora | popularity | ndcg10_cold | 603 | 0.0251 | 0.0000 | +0.0251 [+0.0189, +0.0315] | < 0.001 | < 0.001 | 65 / 0 / 538 |
| llm-lora | llm-base | ndcg10_all | 1000 | 0.2144 | 0.1655 | +0.0488 [+0.0308, +0.0673] | < 0.001 | < 0.001 | 423 / 312 / 265 |
| llm-lora | llm-base | recall10_all | 1000 | 0.2986 | 0.2427 | +0.0559 [+0.0307, +0.0816] | < 0.001 | < 0.001 | 340 / 231 / 429 |
| llm-lora | llm-base | ndcg10_warm | 882 | 0.2638 | 0.1804 | +0.0834 [+0.0610, +0.1062] | < 0.001 | < 0.001 | 430 / 254 / 198 |
| llm-lora | llm-base | ndcg10_cold | 603 | 0.0251 | 0.0656 | -0.0405 [-0.0528, -0.0287] | < 0.001 | < 0.001 | 41 / 115 / 447 |
| hybrid | popularity | ndcg10_all | 1000 | 0.2258 | 0.2048 | +0.0210 [+0.0091, +0.0332] | < 0.001 | 0.002 | 344 / 277 / 379 |
| hybrid | popularity | recall10_all | 1000 | 0.2895 | 0.2597 | +0.0298 [+0.0130, +0.0471] | < 0.001 | 0.005 | 208 / 158 / 634 |
| hybrid | popularity | ndcg10_warm | 882 | 0.2922 | 0.2676 | +0.0246 [+0.0087, +0.0400] | 0.003 | 0.003 | 344 / 277 / 261 |
| hybrid | popularity | ndcg10_cold | 603 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 603 |
| blend-llm-lora | hybrid | ndcg10_all | 1000 | 0.2144 | 0.2258 | -0.0114 [-0.0272, +0.0045] | 0.159 | 0.014 | 310 / 384 / 306 |
| blend-llm-lora | hybrid | recall10_all | 1000 | 0.2986 | 0.2895 | +0.0091 [-0.0136, +0.0321] | 0.434 | 0.235 | 231 / 272 / 497 |
| blend-llm-lora | hybrid | ndcg10_warm | 882 | 0.2638 | 0.2922 | -0.0284 [-0.0485, -0.0087] | 0.005 | < 0.001 | 282 / 393 / 207 |
| blend-llm-lora | hybrid | ndcg10_cold | 603 | 0.0251 | 0.0000 | +0.0251 [+0.0189, +0.0315] | < 0.001 | < 0.001 | 65 / 0 / 538 |
| blend-llm-lora | llm-lora | ndcg10_all | 1000 | 0.2144 | 0.2144 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
| blend-llm-lora | llm-lora | recall10_all | 1000 | 0.2986 | 0.2986 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
| blend-llm-lora | llm-lora | ndcg10_warm | 882 | 0.2638 | 0.2638 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 882 |
| blend-llm-lora | llm-lora | ndcg10_cold | 603 | 0.0251 | 0.0251 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 603 |
| blend-llm-base | hybrid | ndcg10_all | 1000 | 0.2284 | 0.2258 | +0.0026 [-0.0039, +0.0091] | 0.458 | 0.330 | 265 / 240 / 495 |
| blend-llm-base | hybrid | recall10_all | 1000 | 0.2973 | 0.2895 | +0.0078 [-0.0035, +0.0190] | 0.184 | 0.434 | 83 / 74 / 843 |
| blend-llm-base | hybrid | ndcg10_warm | 882 | 0.2946 | 0.2922 | +0.0025 [-0.0060, +0.0109] | 0.559 | 0.372 | 265 / 240 / 377 |
| blend-llm-base | hybrid | ndcg10_cold | 603 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 603 |
| blend-llm-lora | blend-llm-base | ndcg10_all | 1000 | 0.2144 | 0.2284 | -0.0140 [-0.0307, +0.0026] | 0.095 | 0.007 | 312 / 389 / 299 |
| blend-llm-lora | blend-llm-base | recall10_all | 1000 | 0.2986 | 0.2973 | +0.0013 [-0.0226, +0.0248] | 0.911 | 0.157 | 239 / 281 / 480 |
| blend-llm-lora | blend-llm-base | ndcg10_warm | 882 | 0.2638 | 0.2946 | -0.0309 [-0.0510, -0.0106] | 0.004 | < 0.001 | 282 / 400 / 200 |
| blend-llm-lora | blend-llm-base | ndcg10_cold | 603 | 0.0251 | 0.0000 | +0.0251 [+0.0189, +0.0315] | < 0.001 | < 0.001 | 65 / 0 / 538 |
