## Score blending: Qwen/Qwen3-0.6B, seed 0

`blend = (1 - w) * z(hybrid) + w * z(LLM)`, scores standardised inside each user's list. w chosen by NDCG@10 on 216 validation users (held out of LoRA training; truth from training ratings only, 296 pseudo-cold titles the LoRA never saw), then applied once to the 1000 test users.

| LLM in the blend | chosen w | validation NDCG@10 at w | at w=0 (hybrid) | at w=1 (LLM) | 95% range of the chosen w when validation users are resampled |
|---|---|---|---|---|---|
| llm-lora | 0.60 | 0.2274 | 0.1998 | 0.2264 | 0.40 to 1.00 |
| llm-base | 0.15 | 0.2090 | 0.1998 | 0.1672 | 0.05 to 0.30 |

### Test users

| Order | NDCG@10 all | NDCG@10 warm | Recall@10 all | Cold items in the top 10 | NDCG@5 among cold candidates |
|---|---|---|---|---|---|
| hybrid | 0.2258 [0.2107, 0.2417] | 0.2922 [0.2739, 0.3105] | 0.2895 [0.2697, 0.3105] | 0.00 | 0.4577 [0.4370, 0.4791] |
| llm-lora | 0.2160 [0.2009, 0.2307] | 0.2658 [0.2489, 0.2834] | 0.3032 [0.2816, 0.3243] | 0.34 | 0.4805 [0.4547, 0.5088] |
| llm-base | 0.1668 [0.1537, 0.1798] | 0.1819 [0.1669, 0.1983] | 0.2442 [0.2259, 0.2630] | 1.14 | 0.3973 [0.3733, 0.4225] |
| blend-llm-lora | 0.2416 [0.2260, 0.2591] | 0.3115 [0.2925, 0.3311] | 0.3163 [0.2968, 0.3378] | 0.00 | 0.4933 [0.4677, 0.5211] |
| blend-llm-base | 0.2284 [0.2135, 0.2443] | 0.2946 [0.2765, 0.3120] | 0.2973 [0.2770, 0.3184] | 0.00 | 0.4610 [0.4388, 0.4834] |
| equal-llm-lora | 0.2426 [0.2261, 0.2600] | 0.3132 [0.2946, 0.3324] | 0.3152 [0.2954, 0.3365] | 0.00 | 0.4998 [0.4732, 0.5274] |

`blend-*` rows use the validation-chosen w. `equal-llm-lora` is the untuned equal mix (w = 0.5). On seed 0 it was first tried after a blend result had been seen (post hoc); for every later seed both rules were fixed in advance. The test NDCG at every w is in `blend_validation.csv` for reference only and is never used to choose w.

### Paired tests on the test users

Each row compares order A with order B on the same users and lists. `A - B` is the mean per-user difference with a 95% paired-bootstrap interval; p-values are two-sided. Variation across data splits and training seeds is not included (one seed).

| A | B | Metric | Users | A | B | A - B [95% CI] | p (permutation) | p (Wilcoxon) | A better / B better / tie |
|---|---|---|---|---|---|---|---|---|---|
| llm-lora | hybrid | ndcg10_all | 1000 | 0.2160 | 0.2258 | -0.0098 [-0.0255, +0.0058] | 0.214 | 0.026 | 326 / 391 / 283 |
| llm-lora | hybrid | recall10_all | 1000 | 0.3032 | 0.2895 | +0.0137 [-0.0082, +0.0363] | 0.229 | 0.576 | 255 / 278 / 467 |
| llm-lora | hybrid | ndcg10_warm | 882 | 0.2658 | 0.2922 | -0.0264 [-0.0461, -0.0068] | 0.008 | < 0.001 | 293 / 400 / 189 |
| llm-lora | hybrid | ndcg5_coldonly | 603 | 0.4805 | 0.4577 | +0.0228 [-0.0109, +0.0566] | 0.182 | 0.121 | 285 / 260 / 58 |
| llm-lora | hybrid | ncold10_list | 1000 | 0.3385 | 0.0000 | +0.3385 [+0.3018, +0.3763] | < 0.001 | < 0.001 | 315 / 0 / 685 |
| llm-lora | llm-base | ndcg10_all | 1000 | 0.2160 | 0.1668 | +0.0491 [+0.0311, +0.0673] | < 0.001 | < 0.001 | 440 / 327 / 233 |
| llm-lora | llm-base | recall10_all | 1000 | 0.3032 | 0.2442 | +0.0590 [+0.0344, +0.0838] | < 0.001 | < 0.001 | 380 / 270 / 350 |
| llm-lora | llm-base | ndcg10_warm | 882 | 0.2658 | 0.1819 | +0.0839 [+0.0621, +0.1063] | < 0.001 | < 0.001 | 444 / 265 / 173 |
| llm-lora | llm-base | ndcg5_coldonly | 603 | 0.4805 | 0.3973 | +0.0832 [+0.0523, +0.1140] | < 0.001 | < 0.001 | 303 / 210 / 90 |
| llm-lora | llm-base | ncold10_list | 1000 | 0.3385 | 1.1399 | -0.8014 [-0.8625, -0.7403] | < 0.001 | < 0.001 | 109 / 683 / 208 |
| blend-llm-lora | hybrid | ndcg10_all | 1000 | 0.2416 | 0.2258 | +0.0158 [+0.0040, +0.0277] | 0.007 | 0.235 | 330 / 315 / 355 |
| blend-llm-lora | hybrid | recall10_all | 1000 | 0.3163 | 0.2895 | +0.0269 [+0.0095, +0.0450] | 0.002 | 0.334 | 193 / 185 / 622 |
| blend-llm-lora | hybrid | ndcg10_warm | 882 | 0.3115 | 0.2922 | +0.0194 [+0.0043, +0.0345] | 0.012 | 0.174 | 330 / 315 / 237 |
| blend-llm-lora | hybrid | ndcg5_coldonly | 603 | 0.4933 | 0.4577 | +0.0356 [+0.0037, +0.0675] | 0.031 | 0.017 | 285 / 233 / 85 |
| blend-llm-lora | hybrid | ncold10_list | 1000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
| blend-llm-lora | llm-lora | ndcg10_all | 1000 | 0.2416 | 0.2160 | +0.0256 [+0.0171, +0.0341] | < 0.001 | < 0.001 | 374 / 253 / 373 |
| blend-llm-lora | llm-lora | recall10_all | 1000 | 0.3163 | 0.3032 | +0.0131 [-0.0010, +0.0270] | 0.065 | < 0.001 | 201 / 128 / 671 |
| blend-llm-lora | llm-lora | ndcg10_warm | 882 | 0.3115 | 0.2658 | +0.0457 [+0.0355, +0.0559] | < 0.001 | < 0.001 | 389 / 211 / 282 |
| blend-llm-lora | llm-lora | ndcg5_coldonly | 603 | 0.4933 | 0.4805 | +0.0128 [+0.0048, +0.0207] | 0.002 | < 0.001 | 152 / 82 / 369 |
| blend-llm-lora | llm-lora | ncold10_list | 1000 | 0.0000 | 0.3385 | -0.3385 [-0.3763, -0.3018] | < 0.001 | < 0.001 | 0 / 315 / 685 |
| blend-llm-base | hybrid | ndcg10_all | 1000 | 0.2284 | 0.2258 | +0.0026 [-0.0039, +0.0091] | 0.458 | 0.330 | 265 / 240 / 495 |
| blend-llm-base | hybrid | recall10_all | 1000 | 0.2973 | 0.2895 | +0.0078 [-0.0035, +0.0190] | 0.184 | 0.434 | 83 / 74 / 843 |
| blend-llm-base | hybrid | ndcg10_warm | 882 | 0.2946 | 0.2922 | +0.0025 [-0.0060, +0.0109] | 0.559 | 0.373 | 265 / 240 / 377 |
| blend-llm-base | hybrid | ndcg5_coldonly | 603 | 0.4610 | 0.4577 | +0.0033 [-0.0127, +0.0199] | 0.694 | 0.490 | 199 / 188 / 216 |
| blend-llm-base | hybrid | ncold10_list | 1000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
| blend-llm-lora | blend-llm-base | ndcg10_all | 1000 | 0.2416 | 0.2284 | +0.0132 [+0.0004, +0.0258] | 0.035 | 0.648 | 322 / 330 / 348 |
| blend-llm-lora | blend-llm-base | recall10_all | 1000 | 0.3163 | 0.2973 | +0.0191 [+0.0009, +0.0380] | 0.046 | 0.524 | 202 / 198 / 600 |
| blend-llm-lora | blend-llm-base | ndcg10_warm | 882 | 0.3115 | 0.2946 | +0.0169 [+0.0014, +0.0330] | 0.039 | 0.481 | 322 / 330 / 230 |
| blend-llm-lora | blend-llm-base | ndcg5_coldonly | 603 | 0.4933 | 0.4610 | +0.0324 [+0.0015, +0.0627] | 0.040 | 0.033 | 278 / 230 / 95 |
| blend-llm-lora | blend-llm-base | ncold10_list | 1000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
| equal-llm-lora | hybrid | ndcg10_all | 1000 | 0.2426 | 0.2258 | +0.0168 [+0.0064, +0.0274] | 0.002 | 0.043 | 334 / 292 / 374 |
| equal-llm-lora | hybrid | recall10_all | 1000 | 0.3152 | 0.2895 | +0.0257 [+0.0100, +0.0420] | 0.001 | 0.205 | 175 / 160 / 665 |
| equal-llm-lora | hybrid | ndcg10_warm | 882 | 0.3132 | 0.2922 | +0.0211 [+0.0076, +0.0345] | 0.002 | 0.032 | 334 / 292 / 256 |
| equal-llm-lora | hybrid | ndcg5_coldonly | 603 | 0.4998 | 0.4577 | +0.0422 [+0.0110, +0.0731] | 0.008 | 0.003 | 291 / 218 / 94 |
| equal-llm-lora | hybrid | ncold10_list | 1000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.000 | 1.000 | 0 / 0 / 1000 |
| equal-llm-lora | llm-lora | ndcg10_all | 1000 | 0.2426 | 0.2160 | +0.0266 [+0.0166, +0.0367] | < 0.001 | < 0.001 | 389 / 259 / 352 |
| equal-llm-lora | llm-lora | recall10_all | 1000 | 0.3152 | 0.3032 | +0.0120 [-0.0044, +0.0284] | 0.154 | < 0.001 | 231 / 149 / 620 |
| equal-llm-lora | llm-lora | ndcg10_warm | 882 | 0.3132 | 0.2658 | +0.0474 [+0.0349, +0.0596] | < 0.001 | < 0.001 | 400 / 221 / 261 |
| equal-llm-lora | llm-lora | ndcg5_coldonly | 603 | 0.4998 | 0.4805 | +0.0193 [+0.0097, +0.0289] | < 0.001 | < 0.001 | 183 / 95 / 325 |
| equal-llm-lora | llm-lora | ncold10_list | 1000 | 0.0000 | 0.3385 | -0.3385 [-0.3763, -0.3018] | < 0.001 | < 0.001 | 0 / 315 / 685 |
