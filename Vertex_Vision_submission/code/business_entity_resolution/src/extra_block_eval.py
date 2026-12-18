"""VALIDATION check of a supplementary blocking pass: block the validation S1s with
the given token types and report how many true pairs it adds to the current union.
Usage: python extra_block_eval.py DATA CACHE TYPES K MAX_DF"""
import sys
import time

import numpy as np
import pandas as pd

from blocking import block
from data_io import load_ground_truth
from experiment import SHIFT, true_pair_keys
from metrics import macro_f05_arrays
from prepare import prepare

if __name__ == "__main__":
    DATA, CACHE, TYPES, K, MAX_DF = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    t0 = time.time()
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_ids = split.entity_id[split.is_val].values
    val_q = idx.get_indexer(val_ids)
    nt = pd.Series([len(truth[x]) for x in val_ids], index=val_q)
    tk = true_pair_keys(idx, truth)
    tk_val = tk[np.isin(tk // SHIFT, val_q)]
    qcy = np.load(f"{CACHE}/union_train/qcy.npy")
    m = np.isin(qcy[:, 0], val_q)
    uq, uc, uy = qcy[m, 0], qcy[m, 1], qcy[m, 2].astype(bool)
    ukey = uq.astype(np.int64) * SHIFT + uc
    del qcy
    P = block(clean, np.sort(val_q), k=K, max_df=MAX_DF, types=set(TYPES), log=print)
    P.to_parquet(f"{CACHE}/val_extra_{TYPES}_k{K}_df{MAX_DF}.parquet", index=False)
    print(f"blocked in {time.time() - t0:.0f}s: {len(P):,} pairs")
    tot = len(tk_val)
    bkey = P.q.values.astype(np.int64) * SHIFT + P.c.values
    by_all = np.isin(bkey, tk_val)
    print(f"extra pass alone: recall {by_all.sum() / tot:.4f}")
    new = ~np.isin(bkey, ukey)
    for kk in (5, 10, 20, K):
        sel = new & (P.brank.values < kk)
        by = np.isin(bkey[sel], tk_val)
        q2, y2 = np.r_[uq, P.q.values[sel]], np.r_[uy, by]
        print(f"union + extra top-{kk}: +{sel.sum():,} pairs (+{sel.sum() / len(val_q):.1f}/S1), +{by.sum():,} true "
              f"(precision {by.mean():.3f}); recall {y2.sum() / tot:.4f} ceiling {macro_f05_arrays(q2, y2, y2, nt):.4f}")
