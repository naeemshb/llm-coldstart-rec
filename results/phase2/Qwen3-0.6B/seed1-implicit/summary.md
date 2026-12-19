## Phase 2 reranking: Qwen/Qwen3-0.6B, seed 1

1000 evaluation users, 50 candidates each (10 cold). 95% bootstrap CI over users; relevance judged inside the list; tied scores share their rank positions (expected value over random tie-breaking). `random` is the exact expectation of a random order.

Mixed list of all candidates:

| Order | NDCG@10 all | NDCG@10 warm | Recall@10 all | Cold items in the top 10 |
|---|---|---|---|---|
| hybrid | 0.2286 [0.2145, 0.2424] | 0.2911 [0.2741, 0.3075] | 0.3160 [0.2957, 0.3367] | 0.00 |
| popularity | 0.2253 [0.2115, 0.2402] | 0.2807 [0.2656, 0.2976] | 0.3091 [0.2899, 0.3286] | 0.40 |
| random | 0.1324 [0.1294, 0.1355] | 0.1207 [0.1182, 0.1231] | 0.2000 [0.2000, 0.2000] | 2.00 |
| llm-base | 0.1806 [0.1671, 0.1937] | 0.1972 [0.1825, 0.2123] | 0.2726 [0.2524, 0.2924] | 1.03 |
| llm-lora | 0.2450 [0.2294, 0.2602] | 0.2549 [0.2381, 0.2712] | 0.3606 [0.3381, 0.3829] | 0.84 |

Cold items. `NDCG@5 among cold candidates` ranks each user's 10 cold candidates among themselves, so every order shows the same cold items and only their order counts (578 users with a relevant cold candidate). `NDCG@10 cold in the mixed list` also depends on how many cold items an order lets into the top 10, so it mostly measures exposure: a random order scores well on it.

| Order | NDCG@5 among cold candidates | NDCG@10 cold in the mixed list |
|---|---|---|
| hybrid | 0.3621 [0.3407, 0.3857] | 0.0000 [0.0000, 0.0000] |
| popularity | 0.3580 [0.3354, 0.3779] | 0.0175 [0.0125, 0.0237] |
| random | 0.3440 [0.3384, 0.3496] | 0.1054 [0.1039, 0.1069] |
| llm-base | 0.3888 [0.3648, 0.4139] | 0.0623 [0.0507, 0.0736] |
| llm-lora | 0.5503 [0.5206, 0.5794] | 0.1242 [0.1076, 0.1424] |

Candidate lists (all users): {"users": 6024.0, "cold_share": 0.2, "users_with_any_cold": 1.0, "list_recall": 0.1147, "hybrid_ndcg10_all": 0.2343, "hybrid_recall10_all": 0.3099, "hybrid_users_all": 4535.0, "hybrid_ndcg10_warm": 0.2964, "hybrid_recall10_warm": 0.4256, "hybrid_users_warm": 4155.0, "hybrid_ndcg10_cold": 0.0, "hybrid_recall10_cold": 0.0, "hybrid_users_cold": 2609.0}

Costs: {
 "hybrid": {
  "fit_seconds": 5.59460133399989
 },
 "llm-base": {
  "seconds_per_user": 0.8072963489169998
 },
 "llm-lora": {
  "lora_r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.05,
  "trainable_params": 10092544,
  "total_params": 606142464,
  "train_seconds": 4873.532904665997,
  "train_examples": 28480,
  "optimizer_steps": 1780,
  "examples_per_second": 5.843809933597206,
  "peak_memory_gb": 13.736034304,
  "lr": 0.0002,
  "batch_size": 16,
  "seconds_per_user": 1.018205176749998,
  "final_val": {
   "seen_val_loss": 0.5866972804069519,
   "seen_val_auc": 0.7392781156288217,
   "seen_val_acc": 0.69,
   "unseen_val_loss": 0.6236099004745483,
   "unseen_val_auc": 0.6696094336221605,
   "unseen_val_acc": 0.64
  },
  "objective": "implicit"
 }
}
