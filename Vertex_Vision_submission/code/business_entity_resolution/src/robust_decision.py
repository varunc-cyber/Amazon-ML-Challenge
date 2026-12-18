"""Decision parameters under the normal setting vs the hidden-S1 simulation (VALIDATION).
Usage: python robust_decision.py DATA CACHE EXP_DIR"""
import itertools
import sys

import numpy as np
import pandas as pd

from data_io import load_ground_truth
from decide import expected_f_decision
from metrics import macro_f05_arrays
from prepare import prepare


def decide(q, c, p, a, g, floor=0.02):
    keep = expected_f_decision(q, p, a, g, floor)
    cmax = np.zeros(int(c.max()) + 1, np.float32)
    np.maximum.at(cmax, c, p)
    return keep & (p >= cmax[c])


if __name__ == "__main__":
    DATA, CACHE, EXP = sys.argv[1:4]
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_ids = split.entity_id[split.is_val].values
    nt_all = pd.Series([len(truth[x]) for x in val_ids], index=idx.get_indexer(val_ids))
    dr = pd.read_parquet(f"{EXP}/val_pred_drop25.parquet")
    eval_q = np.unique(dr.q.values)
    eval_q = np.intersect1d(nt_all.index.values, np.union1d(eval_q, nt_all.index.values))
    nm = pd.read_parquet(f"{EXP}/val_pred_big.parquet")
    # same S1 set in both: S1s not hidden (every non-hidden val S1 has rows in the drop run or none at all)
    hidden = np.setdiff1d(nt_all.index.values, np.unique(np.r_[dr.q.values]))
    keep_s1 = np.setdiff1d(nt_all.index.values, np.intersect1d(hidden, np.unique(nm.q.values)))
    nt = nt_all.loc[keep_s1]
    nm = nm[np.isin(nm.q.values, keep_s1)]
    dr = dr[np.isin(dr.q.values, keep_s1)]
    res = []
    for a, g in itertools.product([0.8, 0.9, 1.0, 1.1], [1.0, 1.5, 2.0, 3.0]):
        f_n = macro_f05_arrays(nm.q.values, decide(nm.q.values, nm.c.values, nm.p.values, a, g), nm.y.values, nt)
        f_d = macro_f05_arrays(dr.q.values, decide(dr.q.values, dr.c.values, dr.p.values, a, g), dr.y.values, nt)
        res.append((a, g, f_n, f_d))
    r = pd.DataFrame(res, columns=["alpha", "gamma", "normal", "hidden25"])
    print(f"VALIDATION, {len(keep_s1):,} S1s present in both settings")
    print(r.round(4).to_string(index=False))
    for name, d in (("normal", nm), ("hidden25", dr)):
        k = decide(d.q.values, d.c.values, d.p.values, 0.9, 1.0)
        g = pd.DataFrame({"q": d.q.values, "k": k, "tp": k & d.y.values}).groupby("q")[["k", "tp"]].sum().reindex(keep_s1, fill_value=0)
        n = nt.values
        f = np.where(n == 0, (g.k.values == 0) * 1.0, 1.25 * g.tp.values / np.maximum(g.k.values + 0.25 * n, 1e-9))
        fp = g.k.values - g.tp.values
        print(f"{name}: F {f.mean():.4f} | loss singleton-given-match {((n == 0) & (g.k.values > 0)).sum() / len(n):.4f} "
              f"| loss on S1s with false positives {(1 - f)[(n > 0) & (fp > 0)].sum() / len(n):.4f} "
              f"| loss on S1s predicted empty {(1 - f)[(n > 0) & (g.k.values == 0)].sum() / len(n):.4f} "
              f"| other {(1 - f)[(n > 0) & (fp == 0) & (g.k.values > 0)].sum() / len(n):.4f}")
