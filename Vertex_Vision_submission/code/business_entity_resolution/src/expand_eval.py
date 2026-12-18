"""Measure how much two-hop expansion raises candidate recall / ceiling on validation S1s.
Uses the saved out-of-fold stage-1 scores (validation rows = average of both fold models,
exactly the test-time situation). Usage: python expand_eval.py DATA CACHE FEAT_DIR P1_FILE"""
import sys

import numpy as np
import pandas as pd

from data_io import load_ground_truth
from expand import SHIFT, expansion_pairs
from experiment import true_pair_keys
from metrics import macro_f05_arrays
from prepare import prepare

if __name__ == "__main__":
    DATA, CACHE, FEAT, P1 = sys.argv[1:5]
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_q = idx.get_indexer(split.entity_id[split.is_val].values)
    nt = pd.Series([len(truth[x]) for x in split.entity_id[split.is_val].values], index=val_q)
    tkeys = true_pair_keys(idx, truth)
    del truth, idx
    qcy = np.load(f"{FEAT}/all_qcy.npy")
    p1 = np.load(P1)
    m = np.isin(qcy[:, 0], val_q)
    q, c, y, p = qcy[m, 0], qcy[m, 1], qcy[m, 2].astype(bool), p1[m]
    del qcy, p1
    E = expansion_pairs(clean, q, c, p)
    ey = np.isin(E.q.values.astype(np.int64) * SHIFT + E.c.values, tkeys)
    tot = nt.sum()
    print(f"\nvalidation S1s {len(val_q):,}; true pairs {tot:,}")
    print(f"  original candidates: {len(q):,} pairs, recall {y.sum() / tot:.4f}, "
          f"ceiling {macro_f05_arrays(q, y, y, nt):.4f}")
    q2, y2 = np.r_[q, E.q.values], np.r_[y, ey]
    print(f"  + expansion:         {len(q2):,} pairs (+{len(E):,}, {len(E) / len(val_q):.1f}/S1), "
          f"recall {y2.sum() / tot:.4f}, ceiling {macro_f05_arrays(q2, y2, y2, nt):.4f}")
    print(f"  precision of new pairs: {ey.mean():.3f}; by hits: "
          + str(pd.Series(ey).groupby(E.hits.values).agg(["mean", "size"]).round(3).to_dict()))
