import numpy as np
import pandas as pd
import pytest

from coldrec.paired import paired_table, to_markdown


def test_paired_table_sees_a_consistent_gain_hidden_by_seed_spread():
    # Seeds differ by ~0.03 (as on MovieLens); A beats B by 0.005 in every seed. Mean ± std columns
    # overlap completely, the paired difference does not.
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(20):
        base = 0.11 + 0.03 * rng.standard_normal()
        rows += [dict(seed=seed, section="cold", method="text popularity", feature="minilm", ndcg10=base, mse=np.nan),
                 dict(seed=seed, section="cold", method="ALS + map + text pop", feature="minilm",
                      ndcg10=base + 0.005 + 0.001 * rng.standard_normal(), mse=np.nan),
                 dict(seed=seed, section="cold", method="user mean", feature="-", ndcg10=np.nan, mse=1.07),
                 dict(seed=seed, section="cold", method="ALS + map", feature="minilm", ndcg10=base - 0.01, mse=1.01)]
    t = paired_table(pd.DataFrame(rows), n_resamples=500)
    r = t[(t.a == "ALS + map + text pop / minilm") & (t.b == "text popularity / minilm")].iloc[0]
    assert r["diff"] == pytest.approx(0.005, abs=0.001) and r.diff_lo > 0 and r.a_wins == 20 and r.seeds == 20
    m = t[(t.metric == "mse") & (t.b == "user mean")].iloc[0]
    assert m["diff"] == pytest.approx(-0.06) and m.a_wins == 20        # lower MSE counts as a win for A
    assert not (t.a.str.contains("RLS")).any()                         # contrasts with missing rows are skipped
    assert "20 of 20" in to_markdown(t, "x")
