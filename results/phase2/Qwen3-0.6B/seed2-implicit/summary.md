## Phase 2 reranking: Qwen/Qwen3-0.6B, seed 2

1000 evaluation users, 50 candidates each (10 cold). 95% bootstrap CI over users; relevance judged inside the list; tied scores share their rank positions (expected value over random tie-breaking). `random` is the exact expectation of a random order.

Mixed list of all candidates:

| Order | NDCG@10 all | NDCG@10 warm | Recall@10 all | Cold items in the top 10 |
|---|---|---|---|---|
| hybrid | 0.2030 [0.1876, 0.2171] | 0.2920 [0.2724, 0.3110] | 0.2555 [0.2366, 0.2747] | 0.02 |
| popularity | 0.2491 [0.2347, 0.2638] | 0.2531 [0.2343, 0.2699] | 0.3639 [0.3433, 0.3830] | 1.67 |
| random | 0.1372 [0.1340, 0.1405] | 0.1228 [0.1203, 0.1255] | 0.2000 [0.2000, 0.2000] | 2.00 |
| llm-base | 0.1903 [0.1772, 0.2042] | 0.1733 [0.1586, 0.1888] | 0.2595 [0.2429, 0.2786] | 2.03 |
| llm-lora | 0.2463 [0.2322, 0.2614] | 0.2682 [0.2505, 0.2856] | 0.3658 [0.3446, 0.3867] | 0.72 |

Cold items. `NDCG@5 among cold candidates` ranks each user's 10 cold candidates among themselves, so every order shows the same cold items and only their order counts (761 users with a relevant cold candidate). `NDCG@10 cold in the mixed list` also depends on how many cold items an order lets into the top 10, so it mostly measures exposure: a random order scores well on it.

| Order | NDCG@5 among cold candidates | NDCG@10 cold in the mixed list |
|---|---|---|
| hybrid | 0.6222 [0.5975, 0.6462] | 0.0028 [0.0012, 0.0047] |
| popularity | 0.4199 [0.4012, 0.4393] | 0.1736 [0.1622, 0.1854] |
| random | 0.3507 [0.3457, 0.3559] | 0.1077 [0.1062, 0.1092] |
| llm-base | 0.4062 [0.3840, 0.4270] | 0.1369 [0.1215, 0.1536] |
| llm-lora | 0.7063 [0.6858, 0.7284] | 0.1257 [0.1133, 0.1380] |

Candidate lists (all users): {"users": 6016.0, "cold_share": 0.2, "users_with_any_cold": 1.0, "list_recall": 0.1383, "hybrid_ndcg10_all": 0.1995, "hybrid_recall10_all": 0.2565, "hybrid_users_all": 4761.0, "hybrid_ndcg10_warm": 0.2924, "hybrid_recall10_warm": 0.4285, "hybrid_users_warm": 4040.0, "hybrid_ndcg10_cold": 0.0034, "hybrid_recall10_cold": 0.0088, "hybrid_users_cold": 3586.0}

Costs: {
 "hybrid": {
  "fit_seconds": 5.660911041999498
 },
 "llm-base": {
  "seconds_per_user": 0.8446515929160013
 },
 "llm-lora": {
  "lora_r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.05,
  "trainable_params": 10092544,
  "total_params": 606142464,
  "train_seconds": 4829.266589498995,
  "train_examples": 28498,
  "optimizer_steps": 1782,
  "examples_per_second": 5.901103091299104,
  "peak_memory_gb": 10.892296192,
  "lr": 0.0002,
  "batch_size": 16,
  "seconds_per_user": 1.0547171626659984,
  "final_val": {
   "seen_val_loss": 0.5900022983551025,
   "seen_val_auc": 0.7244645659988861,
   "seen_val_acc": 0.684,
   "unseen_val_loss": 0.5988888144493103,
   "unseen_val_auc": 0.6928686114734128,
   "unseen_val_acc": 0.676
  },
  "objective": "implicit"
 }
}
