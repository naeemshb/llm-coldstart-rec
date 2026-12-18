## Phase 2 reranking: Qwen/Qwen3-0.6B, seed 0

1000 evaluation users, 50 candidates each (10 cold). NDCG@10 with 95% bootstrap CI over users; relevance judged inside the list.

| Order | NDCG@10 all | NDCG@10 warm | NDCG@10 cold | Recall@10 all |
|---|---|---|---|---|
| hybrid | 0.2258 [0.2107, 0.2417] | 0.2922 [0.2739, 0.3105] | 0.0000 [0.0000, 0.0000] | 0.2895 [0.2697, 0.3105] |
| popularity | 0.2048 [0.1901, 0.2201] | 0.2676 [0.2498, 0.2854] | 0.0000 [0.0000, 0.0000] | 0.2597 [0.2404, 0.2799] |
| random | 0.1269 [0.1160, 0.1376] | 0.1212 [0.1101, 0.1327] | 0.0898 [0.0757, 0.1039] | 0.1927 [0.1764, 0.2090] |
| llm-base | 0.1655 [0.1521, 0.1791] | 0.1804 [0.1654, 0.1966] | 0.0656 [0.0541, 0.0775] | 0.2427 [0.2240, 0.2622] |
| llm-lora | 0.1489 [0.1366, 0.1619] | 0.1909 [0.1761, 0.2066] | 0.0041 [0.0021, 0.0063] | 0.2124 [0.1949, 0.2310] |

Candidate lists (all users): {"users": 6018.0, "cold_share": 0.2, "users_with_any_cold": 1.0, "list_recall": 0.1172, "hybrid_ndcg10_all": 0.2327, "hybrid_recall10_all": 0.301, "hybrid_users_all": 4568.0, "hybrid_ndcg10_warm": 0.3037, "hybrid_recall10_warm": 0.429, "hybrid_users_warm": 4041.0, "hybrid_ndcg10_cold": 0.0, "hybrid_recall10_cold": 0.0, "hybrid_users_cold": 2776.0}

Costs: {
 "hybrid": {
  "fit_seconds": 4.989296624999042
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
