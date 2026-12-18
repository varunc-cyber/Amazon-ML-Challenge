"""Candidate-recall diagnostics on VALIDATION S1s: how much would blocking ranks 30-49
add on top of the current union (top-30 + expansion)? Also profiles the true pairs that
are still missing. Usage: python recall_check.py DATA CACHE"""
import sys

import numpy as np
import pandas as pd

from data_io import load_ground_truth
from experiment import SHIFT, true_pair_keys
from metrics import macro_f05_arrays
from prepare import prepare

if __name__ == "__main__":
    DATA, CACHE = sys.argv[1:3]
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_ids = split.entity_id[split.is_val].values
    val_q = idx.get_indexer(val_ids)
    nt = pd.Series([len(truth[x]) for x in val_ids], index=val_q)
    tk = true_pair_keys(idx, truth)
    tk_val = tk[np.isin(tk // SHIFT, val_q)]
    tot = len(tk_val)
    qcy = np.load(f"{CACHE}/union_train/qcy.npy")
    m = np.isin(qcy[:, 0], val_q)
    uq, uc, uy = qcy[m, 0], qcy[m, 1], qcy[m, 2].astype(bool)
    ukey = uq.astype(np.int64) * SHIFT + uc
    print(f"val S1 {len(val_q):,}, true pairs {tot:,}")
    print(f"union now: {len(uq):,} pairs recall {uy.sum()/tot:.4f} ceiling {macro_f05_arrays(uq, uy, uy, nt):.4f}")
    bp = pd.read_parquet(f"{CACHE}/train_pairs_v3abcdgknq.parquet", filters=[("brank", ">=", 30)])
    bp = bp[np.isin(bp.q.values, val_q)]
    bkey = bp.q.values.astype(np.int64) * SHIFT + bp.c.values
    new = ~np.isin(bkey, ukey)
    by = np.isin(bkey[new], tk_val)
    q2, y2 = np.r_[uq, bp.q.values[new]], np.r_[uy, by]
    print(f"+ ranks 30-49: +{new.sum():,} pairs, +{by.sum():,} true; recall {y2.sum()/tot:.4f} ceiling {macro_f05_arrays(q2, y2, y2, nt):.4f}")
    # profile still-missing true pairs
    have = np.r_[ukey, bkey[new][by]]
    miss = tk_val[~np.isin(tk_val, have)]
    mq, mc = (miss // SHIFT).astype(np.int64), (miss % SHIFT).astype(np.int64)
    core = clean.core.to_numpy(dtype=object, na_value="")
    addr = clean.addr.to_numpy(dtype=object, na_value="")
    nums = clean.nums.to_numpy(dtype=object, na_value="")
    key = clean.key.to_numpy(dtype=object, na_value="")
    ctry = clean.country.to_numpy(dtype=object, na_value="")
    print(f"missing true pairs: {len(miss):,}")
    same_core = np.mean([core[a] == core[b] for a, b in zip(mq, mc)])
    same_num = np.mean([bool(nums[a]) and nums[a].split()[0] in nums[b].split() for a, b in zip(mq, mc)])
    empty_addr = np.mean([addr[b] == "" for b in mc])
    print(f"  same core {same_core:.3f}  shares first number {same_num:.3f}  cand empty addr {empty_addr:.3f}  "
          f"by country {pd.Series(ctry[mq]).value_counts().to_dict()}")
    # sibling reachable: missing record shares a key with a TRUE match already in candidates
    rng = np.random.default_rng(0)
    for i in rng.choice(len(miss), 25, replace=False):
        a, b = mq[i], mc[i]
        print(f"  S1 [{core[a]}] [{addr[a]}] | C [{core[b]}] [{addr[b]}] key {key[a]}/{key[b]}")
