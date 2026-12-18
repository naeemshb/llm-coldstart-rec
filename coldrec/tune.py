"""Choose RLS and ALS lambdas for the centered variant (and re-check the paper's uncentered values).

The paper's lambdas were tuned on uncentered ratings. Centering changes the scale of RLS's sketch
(roughly 13x smaller Gram matrices on MovieLens), so its lambda must be re-chosen. To keep the test
sets untouched, tuning uses only seed 0's TRAINING ratings of warm items: 10% of them are held out
as a validation fold, every lambda is fit on the rest, and the one with the lowest validation MSE wins.

    python -m coldrec.tune --dataset movielens-1m --data-dir data/ml-1m

Writes results/<dataset>-tuning/tuning.csv and prints the chosen values. They are then written by
hand into CONFIGS in run.py (with a comment pointing here), so the tuning is reproducible.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .data import load_movielens_1m, make_synthetic
from .factor_models import fit_factor_model
from .metrics import mse
from .run import COMMON, CONFIGS
from .split import make_cold_split

GRIDS = {"RLS": [300, 1000, 3000, 10000, 30000, 45000, 100000, 300000, 10**6, 10**7],
         "ALS": [1, 3, 10, 23, 50, 100]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(CONFIGS), default="movielens-1m")
    ap.add_argument("--data-dir", default="data/ml-1m")
    args = ap.parse_args(argv)
    cfg = {**COMMON, **CONFIGS[args.dataset]}
    ds = make_synthetic(**cfg["synthetic"]) if args.dataset == "synthetic" else load_movielens_1m(args.data_dir)

    sp = make_cold_split(ds.R, cfg["cold_frac"], cfg["warm_test_frac"], seed=0)
    train = sp.train[:, sp.warm_items]
    rows, cols = np.nonzero(train)
    held = np.random.default_rng(123).random(len(rows)) < 0.1
    fit, val = train.copy(), np.zeros_like(train)
    fit[rows[held], cols[held]] = 0
    val[rows[held], cols[held]] = train[rows[held], cols[held]]

    out = []
    for center in (False, True):
        for fm, grid in GRIDS.items():
            for lam in grid:
                key = f"{fm.lower()}_lambda" + ("_centered" if center else "")
                F = fit_factor_model(fm, fit, {**cfg, key: lam}, seed=0, center=center)
                out.append(dict(model=fm, centered=center, lam=lam, val_mse=mse(F.predict(), val)))
                print(out[-1], flush=True)
    df = pd.DataFrame(out)
    folder = os.path.join("results", f"{args.dataset}-tuning")
    os.makedirs(folder, exist_ok=True)
    df.to_csv(os.path.join(folder, "tuning.csv"), index=False)
    print(df.loc[df.groupby(["model", "centered"]).val_mse.idxmin()].to_string(index=False))


if __name__ == "__main__":
    main()
