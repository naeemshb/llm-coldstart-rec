## Phase 2 reranking: Qwen/Qwen3-0.6B, seed 0

1000 evaluation users, 50 candidates each (10 cold). 95% bootstrap CI over users; relevance judged inside the list; tied scores share their rank positions (expected value over random tie-breaking). `random` is the exact expectation of a random order.

Mixed list of all candidates:

| Order | NDCG@10 all | NDCG@10 warm | Recall@10 all | Cold items in the top 10 |
|---|---|---|---|---|
| hybrid | 0.2258 [0.2107, 0.2417] | 0.2922 [0.2739, 0.3105] | 0.2895 [0.2697, 0.3105] | 0.00 |
| popularity | 0.2049 [0.1901, 0.2201] | 0.2676 [0.2498, 0.2854] | 0.2598 [0.2405, 0.2799] | 0.00 |
| random | 0.1339 [0.1307, 0.1374] | 0.1242 [0.1214, 0.1269] | 0.2000 [0.2000, 0.2000] | 2.00 |
| llm-base | 0.1668 [0.1537, 0.1798] | 0.1819 [0.1669, 0.1983] | 0.2442 [0.2259, 0.2630] | 1.14 |
| llm-lora | 0.2160 [0.2009, 0.2307] | 0.2658 [0.2489, 0.2834] | 0.3032 [0.2816, 0.3243] | 0.34 |

Cold items. `NDCG@5 among cold candidates` ranks each user's 10 cold candidates among themselves, so every order shows the same cold items and only their order counts (603 users with a relevant cold candidate). `NDCG@10 cold in the mixed list` also depends on how many cold items an order lets into the top 10, so it mostly measures exposure: a random order scores well on it.

| Order | NDCG@5 among cold candidates | NDCG@10 cold in the mixed list |
|---|---|---|
| hybrid | 0.4577 [0.4370, 0.4791] | 0.0000 [0.0000, 0.0000] |
| popularity | 0.4627 [0.4424, 0.4827] | 0.0000 [0.0000, 0.0000] |
| random | 0.3398 [0.3346, 0.3448] | 0.1043 [0.1029, 0.1057] |
| llm-base | 0.3973 [0.3733, 0.4225] | 0.0659 [0.0547, 0.0776] |
| llm-lora | 0.4805 [0.4547, 0.5088] | 0.0254 [0.0193, 0.0322] |

Candidate lists (all users): {"users": 6018.0, "cold_share": 0.2, "users_with_any_cold": 1.0, "list_recall": 0.1172, "hybrid_ndcg10_all": 0.2327, "hybrid_recall10_all": 0.301, "hybrid_users_all": 4568.0, "hybrid_ndcg10_warm": 0.3037, "hybrid_recall10_warm": 0.429, "hybrid_users_warm": 4041.0, "hybrid_ndcg10_cold": 0.0, "hybrid_recall10_cold": 0.0, "hybrid_users_cold": 2776.0}

Costs: {
 "hybrid": {
  "fit_seconds": 5.5415121249998265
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
  "train_seconds": 5004.455583374998,
  "train_examples": 28537,
  "optimizer_steps": 1784,
  "examples_per_second": 5.702318568837149,
  "peak_memory_gb": 10.489643008,
  "lr": 0.0002,
  "batch_size": 16,
  "seconds_per_user": 1.0520548204579974,
  "final_val": {
   "seen_val_loss": 0.5574421286582947,
   "seen_val_auc": 0.7703236654056326,
   "seen_val_acc": 0.706,
   "unseen_val_loss": 0.5971102714538574,
   "unseen_val_auc": 0.703020621550973,
   "unseen_val_acc": 0.67
  },
  "objective": "implicit"
 }
}
