## Phase 2 reranking: Qwen/Qwen3-0.6B, seed 0

1000 evaluation users, 50 candidates each (10 cold). NDCG@10 with 95% bootstrap CI over users; relevance judged inside the list.

| Order | NDCG@10 all | NDCG@10 warm | NDCG@10 cold | Recall@10 all |
|---|---|---|---|---|
| hybrid | 0.2258 [0.2107, 0.2417] | 0.2922 [0.2739, 0.3105] | 0.0000 [0.0000, 0.0000] | 0.2895 [0.2697, 0.3105] |
| popularity | 0.2048 [0.1901, 0.2201] | 0.2676 [0.2498, 0.2854] | 0.0000 [0.0000, 0.0000] | 0.2597 [0.2404, 0.2799] |
| random | 0.1269 [0.1160, 0.1376] | 0.1212 [0.1101, 0.1327] | 0.0898 [0.0757, 0.1039] | 0.1927 [0.1764, 0.2090] |
| llm-base | 0.1655 [0.1521, 0.1791] | 0.1804 [0.1654, 0.1966] | 0.0656 [0.0541, 0.0775] | 0.2427 [0.2240, 0.2622] |
| llm-lora | 0.2144 [0.1990, 0.2298] | 0.2638 [0.2469, 0.2819] | 0.0251 [0.0189, 0.0321] | 0.2986 [0.2765, 0.3195] |

Candidate lists (all users): {"users": 6018.0, "cold_share": 0.2, "users_with_any_cold": 1.0, "list_recall": 0.1172, "hybrid_ndcg10_all": 0.2327, "hybrid_recall10_all": 0.301, "hybrid_users_all": 4568.0, "hybrid_ndcg10_warm": 0.3037, "hybrid_recall10_warm": 0.429, "hybrid_users_warm": 4041.0, "hybrid_ndcg10_cold": 0.0, "hybrid_recall10_cold": 0.0, "hybrid_users_cold": 2776.0}

Costs: {
 "hybrid": {
  "fit_seconds": 5.084774582999671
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
