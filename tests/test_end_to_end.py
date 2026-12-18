import json

import pandas as pd

from coldrec.run import main


def test_pipeline_runs_on_synthetic_data(tmp_path):
    main(["--dataset", "synthetic", "--seeds", "0", "1", "--out", str(tmp_path)])
    raw = pd.read_csv(tmp_path / "results_raw.csv")
    summary = pd.read_csv(tmp_path / "summary.csv")
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert set(raw.seed) == {0, 1}
    assert {"RLS + map", "ALS + map", "content kNN", "random", "popularity"} <= set(raw.method)
    assert (summary.n_seeds == 2).all()
    assert "packages" in info["environment"] and info["seeds"] == [0, 1]
    # On synthetic data, where genres and titles are generated from the item factors,
    # the text map must beat the no-content fallback on cold items.
    cold = raw[raw.section == "cold"].groupby(["method", "feature"]).mse.mean()
    assert cold[("ALS + map", "genre")] < cold[("ALS", "none (mean item)")]
