## Score blending: Qwen/Qwen3-0.6B, seed 2

`blend = (1 - w) * z(hybrid) + w * z(LLM)`, scores standardised inside each user's list. w chosen by NDCG@10 on 222 validation users (held out of LoRA training; truth from training ratings only, 296 pseudo-cold titles the LoRA never saw), then applied once to the 1000 test users.

| LLM in the blend | chosen w | validation NDCG@10 at w | at w=0 (hybrid) | at w=1 (LLM) | 95% range of the chosen w when validation users are resampled |
|---|---|---|---|---|---|
| llm-lora | 0.50 | 0.2240 | 0.1965 | 0.2143 | 0.20 to 1.00 |
| llm-base | 0.15 | 0.2012 | 0.1965 | 0.1668 | 0.00 to 0.35 |

### Test users

| Order | NDCG@10 all | NDCG@10 warm | Recall@10 all | Cold items in the top 10 | NDCG@5 among cold candidates |
|---|---|---|---|---|---|
| hybrid | 0.2030 [0.1876, 0.2171] | 0.2920 [0.2724, 0.3110] | 0.2555 [0.2366, 0.2747] | 0.02 | 0.6222 [0.5975, 0.6462] |
| llm-lora | 0.2463 [0.2322, 0.2614] | 0.2682 [0.2505, 0.2856] | 0.3658 [0.3446, 0.3867] | 0.72 | 0.7063 [0.6858, 0.7284] |
| llm-base | 0.1903 [0.1772, 0.2042] | 0.1733 [0.1586, 0.1888] | 0.2595 [0.2429, 0.2786] | 2.03 | 0.4062 [0.3840, 0.4270] |
| blend-llm-lora | 0.2365 [0.2215, 0.2512] | 0.3254 [0.3066, 0.3440] | 0.3085 [0.2895, 0.3288] | 0.11 | 0.7387 [0.7198, 0.7579] |
| blend-llm-base | 0.2091 [0.1936, 0.2234] | 0.3007 [0.2823, 0.3195] | 0.2614 [0.2426, 0.2790] | 0.02 | 0.6598 [0.6351, 0.6839] |
| equal-llm-lora | 0.2365 [0.2215, 0.2512] | 0.3254 [0.3066, 0.3440] | 0.3085 [0.2895, 0.3288] | 0.11 | 0.7387 [0.7198, 0.7579] |

`blend-*` rows use the validation-chosen w. `equal-llm-lora` is the untuned equal mix (w = 0.5). On seed 0 it was first tried after a blend result had been seen (post hoc); for every later seed both rules were fixed in advance. The test NDCG at every w is in `blend_validation.csv` for reference only and is never used to choose w.

### Paired tests on the test users

Each row compares order A with order B on the same users and lists. `A - B` is the mean per-user difference with a 95% paired-bootstrap interval; p-values are two-sided. Variation across data splits and training seeds is not included (one seed).

| A | B | Metric | Users | A | B | A - B [95% CI] | p (permutation) | p (Wilcoxon) | A better / B better / tie |
|---|---|---|---|---|---|---|---|---|---|
| llm-lora | hybrid | ndcg10_all | 1000 | 0.2463 | 0.2030 | +0.0434 [+0.0254, +0.0613] | < 0.001 | < 0.001 | 432 / 325 / 243 |
| llm-lora | hybrid | recall10_all | 1000 | 0.3658 | 0.2555 | +0.1103 [+0.0837, +0.1372] | < 0.001 | < 0.001 | 364 / 231 / 405 |
| llm-lora | hybrid | ndcg10_warm | 848 | 0.2682 | 0.2920 | -0.0238 [-0.0474, -0.0009] | 0.045 | 0.008 | 297 / 372 / 179 |
| llm-lora | hybrid | ndcg5_coldonly | 761 | 0.7063 | 0.6222 | +0.0841 [+0.0572, +0.1107] | < 0.001 | < 0.001 | 367 / 210 / 184 |
| llm-lora | hybrid | ncold10_list | 1000 | 0.7250 | 0.0190 | +0.7060 [+0.6490, +0.7640] | < 0.001 | < 0.001 | 473 / 6 / 521 |
| llm-lora | llm-base | ndcg10_all | 1000 | 0.2463 | 0.1903 | +0.0561 [+0.0379, +0.0746] | < 0.001 | < 0.001 | 461 / 322 / 217 |
| llm-lora | llm-base | recall10_all | 1000 | 0.3658 | 0.2595 | +0.1063 [+0.0796, +0.1341] | < 0.001 | < 0.001 | 390 / 237 / 373 |
| llm-lora | llm-base | ndcg10_warm | 848 | 0.2682 | 0.1733 | +0.0949 [+0.0745, +0.1157] | < 0.001 | < 0.001 | 417 / 220 / 211 |
| llm-lora | llm-base | ndcg5_coldonly | 761 | 0.7063 | 0.4062 | +0.3001 [+0.2713, +0.3288] | < 0.001 | < 0.001 | 544 / 144 / 73 |
| llm-lora | llm-base | ncold10_list | 1000 | 0.7250 | 2.0330 | -1.3080 [-1.3890, -1.2260] | < 0.001 | < 0.001 | 81 / 742 / 177 |
| blend-llm-lora | hybrid | ndcg10_all | 1000 | 0.2365 | 0.2030 | +0.0335 [+0.0237, +0.0434] | < 0.001 | < 0.001 | 380 / 238 / 382 |
| blend-llm-lora | hybrid | recall10_all | 1000 | 0.3085 | 0.2555 | +0.0530 [+0.0359, +0.0705] | < 0.001 | < 0.001 | 225 / 143 / 632 |
| blend-llm-lora | hybrid | ndcg10_warm | 848 | 0.3254 | 0.2920 | +0.0333 [+0.0199, +0.0467] | < 0.001 | < 0.001 | 338 / 252 / 258 |
| blend-llm-lora | hybrid | ndcg5_coldonly | 761 | 0.7387 | 0.6222 | +0.1166 [+0.1003, +0.1327] | < 0.001 | < 0.001 | 368 / 96 / 297 |
| blend-llm-lora | hybrid | ncold10_list | 1000 | 0.1120 | 0.0190 | +0.0930 [+0.0730, +0.1140] | < 0.001 | < 0.001 | 101 / 8 / 891 |
| blend-llm-lora | llm-lora | ndcg10_all | 1000 | 0.2365 | 0.2463 | -0.0098 [-0.0232, +0.0037] | 0.145 | 0.070 | 341 / 385 / 274 |
| blend-llm-lora | llm-lora | recall10_all | 1000 | 0.3085 | 0.3658 | -0.0573 [-0.0774, -0.0372] | < 0.001 | < 0.001 | 183 / 256 / 561 |
| blend-llm-lora | llm-lora | ndcg10_warm | 848 | 0.3254 | 0.2682 | +0.0572 [+0.0402, +0.0741] | < 0.001 | < 0.001 | 397 / 218 / 233 |
| blend-llm-lora | llm-lora | ndcg5_coldonly | 761 | 0.7387 | 0.7063 | +0.0325 [+0.0169, +0.0485] | < 0.001 | 0.034 | 230 / 210 / 321 |
| blend-llm-lora | llm-lora | ncold10_list | 1000 | 0.1120 | 0.7250 | -0.6130 [-0.6650, -0.5620] | < 0.001 | < 0.001 | 2 / 436 / 562 |
| blend-llm-base | hybrid | ndcg10_all | 1000 | 0.2091 | 0.2030 | +0.0062 [+0.0010, +0.0115] | 0.020 | 0.460 | 238 / 232 / 530 |
| blend-llm-base | hybrid | recall10_all | 1000 | 0.2614 | 0.2555 | +0.0059 [-0.0041, +0.0167] | 0.256 | 0.433 | 77 / 68 / 855 |
| blend-llm-base | hybrid | ndcg10_warm | 848 | 0.3007 | 0.2920 | +0.0087 [+0.0014, +0.0163] | 0.021 | 0.304 | 239 / 228 / 381 |
| blend-llm-base | hybrid | ndcg5_coldonly | 761 | 0.6598 | 0.6222 | +0.0377 [+0.0278, +0.0474] | < 0.001 | < 0.001 | 220 / 71 / 470 |
| blend-llm-base | hybrid | ncold10_list | 1000 | 0.0180 | 0.0190 | -0.0010 [-0.0080, +0.0050] | 1.000 | 0.763 | 5 / 6 / 989 |
| blend-llm-lora | blend-llm-base | ndcg10_all | 1000 | 0.2365 | 0.2091 | +0.0274 [+0.0176, +0.0370] | < 0.001 | < 0.001 | 377 / 246 / 377 |
| blend-llm-lora | blend-llm-base | recall10_all | 1000 | 0.3085 | 0.2614 | +0.0471 [+0.0304, +0.0638] | < 0.001 | < 0.001 | 217 / 144 / 639 |
| blend-llm-lora | blend-llm-base | ndcg10_warm | 848 | 0.3254 | 0.3007 | +0.0246 [+0.0112, +0.0379] | < 0.001 | < 0.001 | 334 / 260 / 254 |
| blend-llm-lora | blend-llm-base | ndcg5_coldonly | 761 | 0.7387 | 0.6598 | +0.0789 [+0.0638, +0.0943] | < 0.001 | < 0.001 | 335 / 127 / 299 |
| blend-llm-lora | blend-llm-base | ncold10_list | 1000 | 0.1120 | 0.0180 | +0.0940 [+0.0750, +0.1150] | < 0.001 | < 0.001 | 102 / 9 / 889 |
| equal-llm-lora | hybrid | ndcg10_all | 1000 | 0.2365 | 0.2030 | +0.0335 [+0.0237, +0.0434] | < 0.001 | < 0.001 | 380 / 238 / 382 |
| equal-llm-lora | hybrid | recall10_all | 1000 | 0.3085 | 0.2555 | +0.0530 [+0.0359, +0.0705] | < 0.001 | < 0.001 | 225 / 143 / 632 |
| equal-llm-lora | hybrid | ndcg10_warm | 848 | 0.3254 | 0.2920 | +0.0333 [+0.0199, +0.0467] | < 0.001 | < 0.001 | 338 / 252 / 258 |
| equal-llm-lora | hybrid | ndcg5_coldonly | 761 | 0.7387 | 0.6222 | +0.1166 [+0.1003, +0.1327] | < 0.001 | < 0.001 | 368 / 96 / 297 |
| equal-llm-lora | hybrid | ncold10_list | 1000 | 0.1120 | 0.0190 | +0.0930 [+0.0730, +0.1140] | < 0.001 | < 0.001 | 101 / 8 / 891 |
| equal-llm-lora | llm-lora | ndcg10_all | 1000 | 0.2365 | 0.2463 | -0.0098 [-0.0232, +0.0037] | 0.145 | 0.070 | 341 / 385 / 274 |
| equal-llm-lora | llm-lora | recall10_all | 1000 | 0.3085 | 0.3658 | -0.0573 [-0.0774, -0.0372] | < 0.001 | < 0.001 | 183 / 256 / 561 |
| equal-llm-lora | llm-lora | ndcg10_warm | 848 | 0.3254 | 0.2682 | +0.0572 [+0.0402, +0.0741] | < 0.001 | < 0.001 | 397 / 218 / 233 |
| equal-llm-lora | llm-lora | ndcg5_coldonly | 761 | 0.7387 | 0.7063 | +0.0325 [+0.0169, +0.0485] | < 0.001 | 0.034 | 230 / 210 / 321 |
| equal-llm-lora | llm-lora | ncold10_list | 1000 | 0.1120 | 0.7250 | -0.6130 [-0.6650, -0.5620] | < 0.001 | < 0.001 | 2 / 436 / 562 |
