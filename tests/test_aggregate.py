import pandas as pd
import pytest

from coldrec.aggregate import summarise, to_markdown


def test_summarise_means_and_seed_counts():
    cols = dict(recall10_all=0.3, ndcg10_warm=0.3, ncold10_list=0.0, ndcg5_coldonly=0.4)
    metrics = pd.DataFrame([dict(seed=s, order=o, ndcg10_all=v, **cols)
                            for s, row in {0: (0.22, 0.24), 1: (0.20, 0.23)}.items()
                            for o, v in zip(["hybrid", "equal-llm-lora"], row)])
    pairs = pd.DataFrame([dict(seed=0, a="equal-llm-lora", b="hybrid", metric="ndcg10_all", diff=0.02, p_permutation=0.01),
                          dict(seed=1, a="equal-llm-lora", b="hybrid", metric="ndcg10_all", diff=0.03, p_permutation=0.2)])
    summ, prs = summarise(metrics, pairs)
    r = summ[(summ.order == "hybrid") & (summ.metric == "ndcg10_all")].iloc[0]
    assert r["mean"] == pytest.approx(0.21) and r["std"] == pytest.approx(0.01) and r.seed1 == 0.20
    p = prs.iloc[0]
    assert len(prs) == 1 and p.mean_diff == pytest.approx(0.025) and p.a_ahead == 2 and p.seeds == 2
    info = pd.DataFrame([dict(seed=s, chosen_w=0.5, w_lo=0.4, w_hi=1.0, validation_users=200, train_minutes=80.0,
                              peak_memory_gb=10.0, seconds_per_user=1.0, unseen_val_auc=0.7) for s in (0, 1)])
    assert "2 of 2" in to_markdown(summ, prs, info, "model")
