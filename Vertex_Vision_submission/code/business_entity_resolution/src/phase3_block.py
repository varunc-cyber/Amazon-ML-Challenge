"""Phase 3a/b: clean train data, block validation S1s, report recall vs TOP_K.
Usage: python phase3_block.py DATA CACHE [frac_of_val] [max_df]"""
import sys
import time

import numpy as np
import pandas as pd

from blocking import TOKEN_TYPES, block, to_id_lists
from data_io import load_ground_truth
from metrics import blocking_report, fmt
from prepare import prepare

if __name__ == "__main__":
    DATA, CACHE = sys.argv[1], sys.argv[2]
    frac = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    max_df = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
    types = set(sys.argv[5]) if len(sys.argv) > 5 else TOKEN_TYPES     # e.g. "ncabd"
    t = time.time()
    clean = prepare(DATA, "train", CACHE)
    print(f"prepared {len(clean):,} records in {time.time() - t:.0f}s")
    truth = load_ground_truth(DATA, CACHE)
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_ids = split.entity_id[split.is_val]
    if frac < 1:
        val_ids = val_ids.sample(frac=frac, random_state=0)
    pos = pd.Series(np.arange(len(clean)), index=clean.entity_id.values)
    q_rows = pos[val_ids.values].values
    t = time.time()
    pairs = block(clean, q_rows, k=50, max_df=max_df, types=types)
    print("token types:", "".join(sorted(types)))
    print(f"blocking {len(q_rows):,} S1s: {len(pairs):,} pairs in {time.time() - t:.0f}s")
    ids = val_ids.tolist()
    for k in [5, 10, 20, 30, 50]:
        c = to_id_lists(pairs[pairs.brank < k], clean)
        print(f"TOP_K={k:>3}: " + fmt(blocking_report(c, truth, ids)))
    pairs.to_parquet(f"{CACHE}/val_pairs_maxdf{max_df}_{''.join(sorted(types))}.parquet", index=False)
