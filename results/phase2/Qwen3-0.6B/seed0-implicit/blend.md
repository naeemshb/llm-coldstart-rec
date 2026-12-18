## Score blending: Qwen/Qwen3-0.6B, seed 0

`blend = (1 - w) * z(hybrid) + w * z(LLM)`, scores standardised inside each user's list. w chosen by NDCG@10 on 216 validation users (held out of LoRA training; truth from training ratings only, 296 pseudo-cold titles the LoRA never saw), then applied once to the 1000 test users.

| LLM in the blend | chosen w | validation NDCG@10 at w | at w=0 (hybrid) | at w=1 (LLM) | 95% range of the chosen w when validation users are resampled |
|---|---|---|---|---|---|
| llm-lora | 1.00 | 0.2304 | 0.1998 | 0.2304 | 0.40 to 1.00 |
| llm-base | 0.15 | 0.2090 | 0.1998 | 0.1644 | 0.05 to 0.30 |

### Test users

| Order | NDCG@10 all | NDCG@10 warm | NDCG@10 cold | Recall@10 all |
|---|---|---|---|---|
| hybrid | 0.2258 [0.2107, 0.2417] | 0.2922 [0.2739, 0.3105] | 0.0000 [0.0000, 0.0000] | 0.2895 [0.2697, 0.3105] |
| llm-lora | 0.2144 [0.1990, 0.2298] | 0.2638 [0.2469, 0.2819] | 0.0251 [0.0189, 0.0321] | 0.2986 [0.2765, 0.3195] |
| llm-base | 0.1655 [0.1521, 0.1791] | 0.1804 [0.1654, 0.1966] | 0.0656 [0.0541, 0.0775] | 0.2427 [0.2240, 0.2622] |
| blend-llm-lora | 0.2144 [0.1990, 0.2298] | 0.2638 [0.2469, 0.2819] | 0.0251 [0.0189, 0.0321] | 0.2986 [0.2765, 0.3195] |
| blend-llm-base | 0.2284 [0.2135, 0.2443] | 0.2946 [0.2765, 0.3120] | 0.0000 [0.0000, 0.0000] | 0.2973 [0.2770, 0.3184] |
| equal-llm-lora | 0.2426 [0.2261, 0.2600] | 0.3132 [0.2946, 0.3324] | 0.0000 [0.0000, 0.0000] | 0.3152 [0.2954, 0.3365] |

`blend-*` rows use the validation-chosen w. `equal-llm-lora` is the untuned equal mix (w = 0.5); it was added after the first blend result had been seen, so read it as a post hoc reference. The test NDCG at every w is in `blend_validation.csv` for reference only and was never used to choose w.

### Paired tests on the test users

Each row compares order A with order B on the same users and lists. `A - B` is the mean per-user difference with a 95% paired-bootstrap interval; p-values are two-sided. Variation across data splits and training seeds is not included (one seed).

| A | B | Metric | Users | A | B | A - B [95% CI] | p (permutation) | p (Wilcoxon) | A better / B better / tie |
|---|---|---|---|---|---|---|---|---|---|
| llm-lora | hybrid | ndcg10_all | 1000 | 0.2144 | 0.2258 | -0.0114 [-0.0272, +0.0045] | 0.159 | 0.014 | 310 / 384 / 306 |
| llm-lora | hybrid | recall10_all | 1000 | 0.2986 | 0.2895 | +0.0091 [-0.0136, +0.0321] | 0.434 | 0.235 | 231 / 272 / 497 |
| llm-lora | hybrid | ndcg10_warm | 882 | 0.2638 | 0.2922 | -0.0284 [-0.0485, -0.0087] | 0.005 | < 0.001 | 282 / 393 / 207 |
| llm-lora | hybrid | ndcg10_cold | 603 | 0.0251 | 0.0000 | +0.0251 [+0.0189, +0.0315] | < 0.001 | < 0.001 | 65 / 0 / 538 |
| llm-lora | llm-base | ndcg10_all | 1000 | 0.2144 | 0.1655 | +0.0488 [+0.0308, +0.0673] | < 0.001 | < 0.001 | 423 / 312 / 265 |
| llm-lora | llm-base | recall10_all | 1000 | 0.2986 | 0.2427 | +0.0559 [+0.0307, +0.0816] | < 0.001 | < 0.001 | 340 / 231 / 429 |
| llm-lora | llm-base | ndcg10_warm | 882 | 0.2638 | 0.1804 | +0.0834 [+0.0610, +0.1062] | < 0.001 | < 0.001 | 430 / 254 / 198 |
| llm-lora | llm-base | ndcg10_cold | 603 | 0.0251 | 0.0656 | -0.0405 [-0.0528, -0.0287] | < 0.001 | < 0.001 | 41 / 115 / 447 |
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
| equal-llm-lora | hybrid | ndcg10_all | 1000 | 0.2426 | 0.2258 | +0.0168 [+0.0064, +0.0274] | 0.002 | 0.043 | 334 / 292 / 374 |
| equal-llm-lora | hybrid | recall10_all | 1000 | 0.3152 | 0.2895 | +0.0257 [+0.0100, +0.0420] | 0.001 | 0.205 | 175 / 160 / 665 |
| equal-llm-lora | hybrid | ndcg10_warm | 882 | 0.3132 | 0.2922 | +0.0211 [+0.0076, +0.0345] | 0.002 | 0.032 | 334 / 292 / 256 |
| equal-llm-lora | hybrid | ndcg10_cold | 603 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 603 |
| equal-llm-lora | llm-lora | ndcg10_all | 1000 | 0.2426 | 0.2144 | +0.0282 [+0.0178, +0.0388] | < 0.001 | < 0.001 | 378 / 240 / 382 |
| equal-llm-lora | llm-lora | recall10_all | 1000 | 0.3152 | 0.2986 | +0.0166 [-0.0002, +0.0337] | 0.058 | < 0.001 | 220 / 129 / 651 |
| equal-llm-lora | llm-lora | ndcg10_warm | 882 | 0.3132 | 0.2638 | +0.0495 [+0.0367, +0.0621] | < 0.001 | < 0.001 | 388 / 207 / 287 |
| equal-llm-lora | llm-lora | ndcg10_cold | 603 | 0.0000 | 0.0251 | -0.0251 [-0.0315, -0.0189] | < 0.001 | < 0.001 | 0 / 65 / 538 |
