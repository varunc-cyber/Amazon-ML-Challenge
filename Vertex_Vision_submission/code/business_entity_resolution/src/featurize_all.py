"""Stage: features for ALL candidate pairs of a split, streamed to disk.
Usage: python featurize_all.py DATA CACHE SPLIT PAIRS_FILE OUT_DIR [K]

Writes OUT_DIR/all_X.npy (float32 memmap, n_pairs x n_features) and OUT_DIR/all_qcy.npy
(q, c, label; label is 0 for test). Pairs keep the order of PAIRS_FILE (sorted by S1).
Needed for the two-stage model: stage-2 features compare every S1 competing for a
candidate, so every pair must be scored, not just a sample.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from data_io import load_ground_truth
from experiment import FEATURE_NAMES, SHIFT, build_matrix, true_pair_keys
from features import group_features, name_rarity
from prepare import prepare

CHUNK = 3_000_000


def featurize_all(clean, pairs, out_dir, y_all=None, log=print):
    os.makedirs(out_dir, exist_ok=True)
    n = len(pairs)
    gf = group_features(pairs)
    rarity = name_rarity(clean)
    log("group + rarity features done")
    X = np.lib.format.open_memmap(os.path.join(out_dir, "all_X.npy.tmp"), mode="w+",
                                  dtype=np.float32, shape=(n, len(FEATURE_NAMES)))
    q, c = pairs.q.values, pairs.c.values
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        X[s:e] = build_matrix(clean, q[s:e], c[s:e], gf[s:e], rarity)
        log(f"  features {e:,}/{n:,}")
    X.flush()
    del X
    y = y_all if y_all is not None else np.zeros(n, bool)
    np.save(os.path.join(out_dir, "all_qcy.npy"), np.stack([q, c, y], axis=1).astype(np.int32))
    os.replace(os.path.join(out_dir, "all_X.npy.tmp"), os.path.join(out_dir, "all_X.npy"))


if __name__ == "__main__":
    DATA, CACHE, SPLIT, PAIRS_FILE, OUT_DIR = sys.argv[1:6]
    K = int(sys.argv[6]) if len(sys.argv) > 6 else 30
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    clean = prepare(DATA, SPLIT, CACHE)
    pairs = pd.read_parquet(PAIRS_FILE, filters=[("brank", "<", K)])
    log(f"{len(pairs):,} pairs at K={K}")
    y_all = None
    if SPLIT == "train":
        idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
        y_all = np.isin(pairs.q.values.astype(np.int64) * SHIFT + pairs.c.values,
                        true_pair_keys(idx, load_ground_truth(DATA, CACHE)))
        del idx
    featurize_all(clean, pairs, OUT_DIR, y_all, log)
    log("done")
