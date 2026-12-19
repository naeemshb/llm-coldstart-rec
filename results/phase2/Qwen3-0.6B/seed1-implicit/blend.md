## Score blending: Qwen/Qwen3-0.6B, seed 1

`blend = (1 - w) * z(hybrid) + w * z(LLM)`, scores standardised inside each user's list. w chosen by NDCG@10 on 201 validation users (held out of LoRA training; truth from training ratings only, 296 pseudo-cold titles the LoRA never saw), then applied once to the 1000 test users.

| LLM in the blend | chosen w | validation NDCG@10 at w | at w=0 (hybrid) | at w=1 (LLM) | 95% range of the chosen w when validation users are resampled |
|---|---|---|---|---|---|
| llm-lora | 1.00 | 0.2449 | 0.1770 | 0.2449 | 1.00 to 1.00 |
| llm-base | 0.00 | 0.1770 | 0.1770 | 0.1680 | 0.00 to 1.00 |

### Test users

| Order | NDCG@10 all | NDCG@10 warm | Recall@10 all | Cold items in the top 10 | NDCG@5 among cold candidates |
|---|---|---|---|---|---|
| hybrid | 0.2286 [0.2145, 0.2424] | 0.2911 [0.2741, 0.3075] | 0.3160 [0.2957, 0.3367] | 0.00 | 0.3621 [0.3407, 0.3857] |
| llm-lora | 0.2450 [0.2294, 0.2602] | 0.2549 [0.2381, 0.2712] | 0.3606 [0.3381, 0.3829] | 0.84 | 0.5503 [0.5206, 0.5794] |
| llm-base | 0.1806 [0.1671, 0.1937] | 0.1972 [0.1825, 0.2123] | 0.2726 [0.2524, 0.2924] | 1.03 | 0.3888 [0.3648, 0.4139] |
| blend-llm-lora | 0.2450 [0.2294, 0.2602] | 0.2549 [0.2381, 0.2712] | 0.3606 [0.3381, 0.3829] | 0.84 | 0.5503 [0.5206, 0.5794] |
| blend-llm-base | 0.2286 [0.2145, 0.2424] | 0.2911 [0.2741, 0.3075] | 0.3160 [0.2957, 0.3367] | 0.00 | 0.3621 [0.3407, 0.3857] |
| equal-llm-lora | 0.2569 [0.2412, 0.2718] | 0.3272 [0.3093, 0.3447] | 0.3543 [0.3322, 0.3736] | 0.00 | 0.5152 [0.4878, 0.5425] |

`blend-*` rows use the validation-chosen w. `equal-llm-lora` is the untuned equal mix (w = 0.5). On seed 0 it was first tried after a blend result had been seen (post hoc); for every later seed both rules were fixed in advance. The test NDCG at every w is in `blend_validation.csv` for reference only and is never used to choose w.

### Paired tests on the test users

Each row compares order A with order B on the same users and lists. `A - B` is the mean per-user difference with a 95% paired-bootstrap interval; p-values are two-sided. Variation across data splits and training seeds is not included (one seed).

| A | B | Metric | Users | A | B | A - B [95% CI] | p (permutation) | p (Wilcoxon) | A better / B better / tie |
|---|---|---|---|---|---|---|---|---|---|
| llm-lora | hybrid | ndcg10_all | 1000 | 0.2450 | 0.2286 | +0.0164 [-0.0029, +0.0361] | 0.098 | 0.340 | 400 / 388 / 212 |
| llm-lora | hybrid | recall10_all | 1000 | 0.3606 | 0.3160 | +0.0446 [+0.0168, +0.0724] | 0.002 | 0.025 | 312 / 280 / 408 |
| llm-lora | hybrid | ndcg10_warm | 920 | 0.2549 | 0.2911 | -0.0362 [-0.0584, -0.0132] | 0.002 | < 0.001 | 318 / 430 / 172 |
| llm-lora | hybrid | ndcg5_coldonly | 578 | 0.5503 | 0.3621 | +0.1882 [+0.1539, +0.2235] | < 0.001 | < 0.001 | 341 / 165 / 72 |
| llm-lora | hybrid | ncold10_list | 1000 | 0.8450 | 0.0010 | +0.8440 [+0.7800, +0.9080] | < 0.001 | < 0.001 | 521 / 0 / 479 |
| llm-lora | llm-base | ndcg10_all | 1000 | 0.2450 | 0.1806 | +0.0644 [+0.0465, +0.0821] | < 0.001 | < 0.001 | 470 / 286 / 244 |
| llm-lora | llm-base | recall10_all | 1000 | 0.3606 | 0.2726 | +0.0880 [+0.0617, +0.1147] | < 0.001 | < 0.001 | 361 / 196 / 443 |
| llm-lora | llm-base | ndcg10_warm | 920 | 0.2549 | 0.1972 | +0.0576 [+0.0383, +0.0776] | < 0.001 | < 0.001 | 417 / 268 / 235 |
| llm-lora | llm-base | ndcg5_coldonly | 578 | 0.5503 | 0.3888 | +0.1615 [+0.1294, +0.1933] | < 0.001 | < 0.001 | 316 / 143 / 119 |
| llm-lora | llm-base | ncold10_list | 1000 | 0.8450 | 1.0340 | -0.1890 [-0.2630, -0.1140] | < 0.001 | < 0.001 | 239 / 377 / 384 |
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
| equal-llm-lora | hybrid | ndcg10_all | 1000 | 0.2569 | 0.2286 | +0.0283 [+0.0171, +0.0395] | < 0.001 | < 0.001 | 392 / 284 / 324 |
| equal-llm-lora | hybrid | recall10_all | 1000 | 0.3543 | 0.3160 | +0.0383 [+0.0194, +0.0575] | < 0.001 | 0.009 | 212 / 170 / 618 |
| equal-llm-lora | hybrid | ndcg10_warm | 920 | 0.3272 | 0.2911 | +0.0361 [+0.0222, +0.0504] | < 0.001 | < 0.001 | 392 / 284 / 244 |
| equal-llm-lora | hybrid | ndcg5_coldonly | 578 | 0.5152 | 0.3621 | +0.1531 [+0.1242, +0.1821] | < 0.001 | < 0.001 | 331 / 138 / 109 |
| equal-llm-lora | hybrid | ncold10_list | 1000 | 0.0030 | 0.0010 | +0.0020 [-0.0020, +0.0060] | 0.628 | 0.317 | 3 / 1 / 996 |
| equal-llm-lora | llm-lora | ndcg10_all | 1000 | 0.2569 | 0.2450 | +0.0119 [-0.0026, +0.0258] | 0.091 | 0.030 | 384 / 330 / 286 |
| equal-llm-lora | llm-lora | recall10_all | 1000 | 0.3543 | 0.3606 | -0.0063 [-0.0275, +0.0141] | 0.550 | 0.973 | 216 / 208 / 576 |
| equal-llm-lora | llm-lora | ndcg10_warm | 920 | 0.3272 | 0.2549 | +0.0724 [+0.0570, +0.0876] | < 0.001 | < 0.001 | 432 / 234 / 254 |
| equal-llm-lora | llm-lora | ndcg5_coldonly | 578 | 0.5152 | 0.5503 | -0.0351 [-0.0495, -0.0209] | < 0.001 | < 0.001 | 114 / 180 / 284 |
| equal-llm-lora | llm-lora | ncold10_list | 1000 | 0.0030 | 0.8450 | -0.8420 [-0.9060, -0.7780] | < 0.001 | < 0.001 | 0 / 522 / 478 |
