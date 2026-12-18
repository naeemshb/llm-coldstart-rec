## Phase 2 reranking: Qwen/Qwen3-0.6B, seed 0

1000 evaluation users, 50 candidates each (10 cold). 95% bootstrap CI over users; relevance judged inside the list; tied scores share their rank positions (expected value over random tie-breaking). `random` is the exact expectation of a random order.

Mixed list of all candidates:

| Order | NDCG@10 all | NDCG@10 warm | Recall@10 all | Cold items in the top 10 |
|---|---|---|---|---|
| hybrid | 0.2258 [0.2107, 0.2417] | 0.2922 [0.2739, 0.3105] | 0.2895 [0.2697, 0.3105] | 0.00 |
| popularity | 0.2049 [0.1901, 0.2201] | 0.2676 [0.2498, 0.2854] | 0.2598 [0.2405, 0.2799] | 0.00 |
| random | 0.1339 [0.1307, 0.1374] | 0.1242 [0.1214, 0.1269] | 0.2000 [0.2000, 0.2000] | 2.00 |
| llm-base | 0.1668 [0.1537, 0.1798] | 0.1819 [0.1669, 0.1983] | 0.2442 [0.2259, 0.2630] | 1.14 |
| llm-lora | 0.1500 [0.1378, 0.1628] | 0.1925 [0.1780, 0.2082] | 0.2144 [0.1973, 0.2325] | 0.35 |

Cold items. `NDCG@5 among cold candidates` ranks each user's 10 cold candidates among themselves, so every order shows the same cold items and only their order counts (603 users with a relevant cold candidate). `NDCG@10 cold in the mixed list` also depends on how many cold items an order lets into the top 10, so it mostly measures exposure: a random order scores well on it.

| Order | NDCG@5 among cold candidates | NDCG@10 cold in the mixed list |
|---|---|---|
| hybrid | 0.4577 [0.4370, 0.4791] | 0.0000 [0.0000, 0.0000] |
| popularity | 0.4627 [0.4424, 0.4827] | 0.0000 [0.0000, 0.0000] |
| random | 0.3398 [0.3346, 0.3448] | 0.1043 [0.1029, 0.1057] |
| llm-base | 0.3973 [0.3733, 0.4225] | 0.0659 [0.0547, 0.0776] |
| llm-lora | 0.3661 [0.3434, 0.3879] | 0.0041 [0.0023, 0.0061] |

Candidate lists (all users): {"users": 6018.0, "cold_share": 0.2, "users_with_any_cold": 1.0, "list_recall": 0.1172, "hybrid_ndcg10_all": 0.2327, "hybrid_recall10_all": 0.301, "hybrid_users_all": 4568.0, "hybrid_ndcg10_warm": 0.3037, "hybrid_recall10_warm": 0.429, "hybrid_users_warm": 4041.0, "hybrid_ndcg10_cold": 0.0, "hybrid_recall10_cold": 0.0, "hybrid_users_cold": 2776.0}

Costs: {
 "hybrid": {
  "fit_seconds": 5.4822811250001
 },
 "llm-base": {
  "seconds_per_user": 0.8374938092920001
 },
 "llm-lora": {
  "lora_r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.05,
  "trainable_params": 10092544,
  "total_params": 606142464,
  "train_seconds": 4986.610593624004,
  "train_examples": 28523,
  "optimizer_steps": 1783,
  "examples_per_second": 5.719917259324434,
  "peak_memory_gb": 10.472865792,
  "lr": 0.0002,
  "batch_size": 16,
  "seconds_per_user": 1.087450182708002,
  "final_val": {
   "val_loss": 0.6116236448287964,
   "val_auc": 0.6773247930575823,
   "val_acc": 0.666
  }
 }
}
