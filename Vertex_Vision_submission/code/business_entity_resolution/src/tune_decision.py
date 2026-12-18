"""Compare decision rules on saved validation predictions.
Tunes on one half of validation S1s and reports on the other half (honest estimate).
Usage: python tune_decision.py DATA CACHE TAG"""
import itertools
import sys

import numpy as np
import pandas as pd

from data_io import load_ground_truth
from decide import expected_f_decision, threshold_decision
from metrics import macro_f05_arrays
from prepare import prepare

if __name__ == "__main__":
    DATA, CACHE, TAG = sys.argv[1:4]
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    val_ids = split.entity_id[split.is_val].values
    val_q = idx.get_indexer(val_ids)
    nt = pd.Series([len(truth[i]) for i in val_ids], index=val_q)
    vp = pd.read_parquet(f"{CACHE}/exp_{TAG}/val_pred.parquet")
    q, p, y = vp.q.values, vp.p.values, vp.y.values.astype(bool)

    rng = np.random.default_rng(0)
    half = rng.random(len(val_q)) < 0.5
    halves = {"tune": val_q[half], "report": val_q[~half]}
    sel = {k: np.isin(q, v) for k, v in halves.items()}
    ntk = {k: nt.loc[v] for k, v in halves.items()}

    def score(rule, part):
        m = sel[part]
        return macro_f05_arrays(q[m], rule(q[m], p[m]), y[m], ntk[part])

    best_t = max(np.round(np.arange(0.3, 0.9, 0.025), 3),
                 key=lambda t: score(lambda a, b: threshold_decision(a, b, t), "tune"))
    print(f"threshold  t={best_t}: tune {score(lambda a, b: threshold_decision(a, b, best_t), 'tune'):.4f}"
          f"  report {score(lambda a, b: threshold_decision(a, b, best_t), 'report'):.4f}")

    grid = list(itertools.product([0.9, 1.0, 1.1, 1.2, 1.35, 1.5], [0.5, 1.0, 1.5, 2.0, 3.0]))
    res = {(a, g): score(lambda qq, pp: expected_f_decision(qq, pp, a, g), "tune") for a, g in grid}
    a, g = max(res, key=res.get)
    print(f"expected-F alpha={a} gamma={g}: tune {res[(a, g)]:.4f}"
          f"  report {score(lambda qq, pp: expected_f_decision(qq, pp, a, g), 'report'):.4f}")
    print("tune-half grid (rows alpha, cols gamma):")
    print(pd.Series(res).unstack().round(4).to_string())
