"""Compare stage-1 score profiles by country: TEST (France unseen) vs VALIDATION S1s.
Usage: python country_profile.py DATA CACHE"""
import sys

import numpy as np
import pandas as pd

from prepare import prepare


def profile(q, p, ctry_of_q, label):
    order = np.lexsort((-p, q))
    qs, ps = q[order], p[order]
    start = np.r_[True, qs[1:] != qs[:-1]]
    first = np.flatnonzero(start)
    top = ps[first]
    n50 = np.add.reduceat((ps > 0.5).astype(int), first)
    unc = np.add.reduceat(((ps > 0.1) & (ps < 0.9)).astype(int), first)
    df = pd.DataFrame({"c": ctry_of_q(qs[first]), "top": top, "n50": n50, "unc": unc})
    g = df.groupby("c").agg(S1=("top", "size"), top_gt_05=("top", lambda x: (x > 0.5).mean()),
                            top_mid=("top", lambda x: ((x > 0.2) & (x < 0.8)).mean()),
                            mean_n50=("n50", "mean"), single_match=("n50", lambda x: (x == 1).mean()),
                            mean_uncertain=("unc", "mean"))
    print(f"--- {label}\n{g.round(3).to_string()}")


if __name__ == "__main__":
    DATA, CACHE = sys.argv[1:3]
    for split, pfile in (("train", "stage1u_p_train.npy"), ("test", "stage1u_p_test.npy")):
        clean = prepare(DATA, split, CACHE)
        ctry = clean.country.astype(str).to_numpy(dtype=object)
        del clean
        qcy = np.load(f"{CACHE}/union_{split}/qcy.npy")
        p = np.load(f"{CACHE}/{pfile}")
        q = qcy[:, 0]
        if split == "train":
            split_df = pd.read_parquet(f"{CACHE}/split.parquet")
            ids = prepare(DATA, "train", CACHE).entity_id.astype(str)
            val_q = np.flatnonzero(ids.isin(set(split_df.entity_id[split_df.is_val])).values)
            m = np.isin(q, val_q)
            q, p = q[m], p[m]
            label = "VALIDATION S1s (pipeline stage-1, p1 OOF/avg)"
        else:
            label = "TEST S1s"
        profile(q, p, lambda x: ctry[x], label)
