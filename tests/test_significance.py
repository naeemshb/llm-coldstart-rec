import numpy as np
import pytest

from coldrec.significance import compare_orders, paired_comparison


def test_identical_orders_are_not_different():
    a = np.random.default_rng(0).random(200)
    r = paired_comparison(a, a, n_boot=500, n_perm=500)
    assert r["diff"] == 0 and r["p_permutation"] == 1.0 and r["p_wilcoxon"] == 1.0 and r["ties"] == 200


def test_consistent_small_gain_is_detected_only_when_paired():
    # Users differ a lot from each other (sd 0.3) but A beats B by 0.02 for almost everyone. The
    # paired test sees it; the two separate confidence intervals overlap almost completely.
    rng = np.random.default_rng(1)
    b = rng.normal(0.5, 0.3, 400)
    a = b + 0.02 + rng.normal(0, 0.01, 400)
    r = paired_comparison(a, b, n_boot=2000, n_perm=2000)
    assert r["diff"] == pytest.approx(0.02, abs=0.005)
    assert r["diff_lo"] > 0 and r["p_permutation"] < 0.01 and r["p_wilcoxon"] < 0.01
    assert a.mean() - 1.96 * a.std() / 20 < b.mean() + 1.96 * b.std() / 20      # unpaired CIs overlap


def test_swapping_a_and_b_flips_the_sign_and_keeps_p():
    rng = np.random.default_rng(2)
    a, b = rng.random(150), rng.random(150)
    r1, r2 = paired_comparison(a, b, n_boot=500, n_perm=500), paired_comparison(b, a, n_boot=500, n_perm=500)
    assert r1["diff"] == pytest.approx(-r2["diff"])
    assert r1["p_wilcoxon"] == pytest.approx(r2["p_wilcoxon"])
    assert (r1["a_better"], r1["b_better"]) == (r2["b_better"], r2["a_better"])


def test_false_positive_rate_under_the_null_is_near_5_percent():
    rng = np.random.default_rng(3)
    p = [paired_comparison(rng.normal(0, 1, 60), rng.normal(0, 1, 60), n_boot=50, n_perm=400, seed=i)
         ["p_permutation"] for i in range(200)]
    assert 0.01 <= np.mean(np.array(p) < 0.05) <= 0.11


def test_compare_orders_on_candidate_lists():
    from coldrec.candidates import Candidates
    rng = np.random.default_rng(4)
    truth = np.where(rng.random((80, 20)) < 0.15, 5.0, 0.0)
    truth[:, 0] = 5.0                                     # every user has a relevant item
    is_cold = np.zeros((80, 20), bool)
    is_cold[:, 15:] = True
    c = Candidates(np.zeros((80, 20), int), rng.random((80, 20)), rng.random((80, 20)), is_cold, truth,
                   (truth >= 4).sum(1))
    res = compare_orders(c, {"hybrid": c.scores, "llm-lora": truth + 0.01 * rng.random((80, 20))},
                         n_boot=300, n_perm=300)
    row = res[(res.a == "llm-lora") & (res.b == "hybrid") & (res.metric == "ndcg10_all")].iloc[0]
    assert row.mean_a == pytest.approx(1.0) and row["diff"] > 0 and row.p_permutation < 0.01
    assert set(res.a) == {"llm-lora"}                      # pairs with a missing order are skipped
