## Paired significance tests: Qwen/Qwen3-0.6B, seed 0, 1000 users, 10000 resamples

Each row compares order A with order B on the same users and lists. `A - B` is the mean per-user difference with a 95% paired-bootstrap interval; p-values are two-sided. Variation across data splits and training seeds is not included (one seed).

| A | B | Metric | Users | A | B | A - B [95% CI] | p (permutation) | p (Wilcoxon) | A better / B better / tie |
|---|---|---|---|---|---|---|---|---|---|
| llm-lora | hybrid | ndcg10_all | 1000 | 0.1500 | 0.2258 | -0.0758 [-0.0901, -0.0618] | < 0.001 | < 0.001 | 197 / 467 / 336 |
| llm-lora | hybrid | recall10_all | 1000 | 0.2144 | 0.2895 | -0.0750 [-0.0957, -0.0549] | < 0.001 | < 0.001 | 137 / 356 / 507 |
| llm-lora | hybrid | ndcg10_warm | 882 | 0.1925 | 0.2922 | -0.0996 [-0.1177, -0.0814] | < 0.001 | < 0.001 | 194 / 468 / 220 |
| llm-lora | hybrid | ndcg5_coldonly | 603 | 0.3661 | 0.4577 | -0.0916 [-0.1255, -0.0583] | < 0.001 | < 0.001 | 242 / 291 / 70 |
| llm-lora | hybrid | ncold10_list | 1000 | 0.3479 | 0.0000 | +0.3479 [+0.3212, +0.3759] | < 0.001 | < 0.001 | 443 / 0 / 557 |
| llm-lora | popularity | ndcg10_all | 1000 | 0.1500 | 0.2049 | -0.0549 [-0.0695, -0.0403] | < 0.001 | < 0.001 | 222 / 442 / 336 |
| llm-lora | popularity | recall10_all | 1000 | 0.2144 | 0.2598 | -0.0453 [-0.0668, -0.0243] | < 0.001 | < 0.001 | 172 / 328 / 500 |
| llm-lora | popularity | ndcg10_warm | 882 | 0.1925 | 0.2676 | -0.0751 [-0.0937, -0.0563] | < 0.001 | < 0.001 | 219 / 443 / 220 |
| llm-lora | popularity | ndcg5_coldonly | 603 | 0.3661 | 0.4627 | -0.0966 [-0.1310, -0.0628] | < 0.001 | < 0.001 | 272 / 266 / 65 |
| llm-lora | popularity | ncold10_list | 1000 | 0.3479 | 0.0000 | +0.3479 [+0.3212, +0.3759] | < 0.001 | < 0.001 | 443 / 0 / 557 |
| llm-lora | llm-base | ndcg10_all | 1000 | 0.1500 | 0.1668 | -0.0169 [-0.0346, +0.0005] | 0.068 | 0.059 | 347 / 409 / 244 |
| llm-lora | llm-base | recall10_all | 1000 | 0.2144 | 0.2442 | -0.0297 [-0.0555, -0.0045] | 0.026 | 0.009 | 286 / 362 / 352 |
| llm-lora | llm-base | ndcg10_warm | 882 | 0.1925 | 0.1819 | +0.0106 [-0.0118, +0.0324] | 0.340 | 0.110 | 368 / 330 / 184 |
| llm-lora | llm-base | ndcg5_coldonly | 603 | 0.3661 | 0.3973 | -0.0313 [-0.0672, +0.0043] | 0.085 | 0.013 | 231 / 310 / 62 |
| llm-lora | llm-base | ncold10_list | 1000 | 0.3479 | 1.1399 | -0.7920 [-0.8524, -0.7324] | < 0.001 | < 0.001 | 134 / 690 / 176 |
| hybrid | popularity | ndcg10_all | 1000 | 0.2258 | 0.2049 | +0.0209 [+0.0090, +0.0332] | < 0.001 | 0.002 | 344 / 277 / 379 |
| hybrid | popularity | recall10_all | 1000 | 0.2895 | 0.2598 | +0.0297 [+0.0130, +0.0471] | < 0.001 | 0.005 | 208 / 159 / 633 |
| hybrid | popularity | ndcg10_warm | 882 | 0.2922 | 0.2676 | +0.0246 [+0.0087, +0.0399] | 0.003 | 0.003 | 344 / 277 / 261 |
| hybrid | popularity | ndcg5_coldonly | 603 | 0.4577 | 0.4627 | -0.0050 [-0.0195, +0.0095] | 0.503 | < 0.001 | 228 / 132 / 243 |
| hybrid | popularity | ncold10_list | 1000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
