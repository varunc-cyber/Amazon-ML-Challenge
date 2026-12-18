"""Risk profile of KEPT pairs. VALIDATION: precision per risk category (labels known).
TEST: share of kept pairs per category and country. A category that is much more common
among French kept pairs, and has low validation precision, points at France's errors.
Usage: python kept_profile.py DATA CACHE VAL_PRED ALPHA GAMMA"""
import sys

import numpy as np
import pandas as pd

from decide import expected_f_decision
from experiment import SHIFT
from prepare import prepare
from union import UNION_FEATURES, load_union

COL = {n: i for i, n in enumerate(UNION_FEATURES)}


def decide(q, c, p, a, g):
    keep = expected_f_decision(q, p, a, g)
    cmax = np.zeros(int(c.max()) + 1, np.float32)
    np.maximum.at(cmax, c, p)
    return keep & (p >= cmax[c])


def categories(F):
    empty = F[:, COL["a_c_empty"]] == 1
    num_diff = (F[:, COL["d_first_eq"]] == 0)
    name_diff = F[:, COL["n_tset"]] < 80
    lf_conf = F[:, COL["lf_conflict"]] == 1
    cat = np.full(len(F), "clean", dtype=object)
    cat[num_diff] = "number differs"
    cat[name_diff] = "name differs"
    cat[name_diff & num_diff] = "name+number differ"
    cat[empty] = "cand address empty"
    cat[lf_conf] = "legal-form conflict"
    return cat


def pair_rows(uq, uc, q, c):
    key = pd.Index(uq.astype(np.int64) * SHIFT + uc)
    return key.get_indexer(q.astype(np.int64) * SHIFT + c)


if __name__ == "__main__":
    DATA, CACHE, VP = sys.argv[1:4]
    A, G = float(sys.argv[4]), float(sys.argv[5])
    # validation
    vp = pd.read_parquet(VP)
    k = decide(vp.q.values, vp.c.values, vp.p.values, A, G)
    X, uq, uc, _ = load_union(np.load(f"{CACHE}/featall_train_K30/all_X.npy", mmap_mode="r"), f"{CACHE}/union2_train")
    rows = pair_rows(uq, uc, vp.q.values[k], vp.c.values[k])
    cat = categories(X[np.sort(rows)][np.argsort(np.argsort(rows))])
    y = vp.y.values[k]
    v = pd.DataFrame({"cat": cat, "y": y}).groupby("cat").y.agg(val_share="size", val_precision="mean")
    v["val_share"] /= v.val_share.sum()
    print("VALIDATION kept pairs:\n", v.round(4).to_string())
    del X, uq, uc
    # test
    ctry = prepare(DATA, "test", CACHE).country.to_numpy(dtype=object, na_value="")
    X, q, c, _ = load_union(np.load(f"{CACHE}/featall_test_K30/all_X.npy", mmap_mode="r"), f"{CACHE}/union2_test")
    p = np.load(f"{CACHE}/stage2x_p_test.npy")
    m = np.flatnonzero(p >= 0.001)
    kk = m[decide(q[m], c[m], p[m], A, G)]
    cat = categories(X[kk])
    t = pd.crosstab(pd.Series(cat, name="cat"), pd.Series(ctry[q[kk]], name="country"), normalize="columns")
    print("TEST share of kept pairs by category:\n", t.round(4).to_string())
    s1 = pd.Series(ctry[q[kk]]).value_counts()
    print("kept pairs per country:", s1.to_dict())
