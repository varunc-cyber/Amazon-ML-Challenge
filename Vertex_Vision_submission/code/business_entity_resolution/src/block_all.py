"""Stage: block every S1 record of a split, save top-k pairs.
Usage: python block_all.py DATA CACHE SPLIT [k] [max_df] [token_types]
Writes CACHE/{split}_pairs_{CLEAN_VERSION}{types}.parquet"""
import sys
import time

import numpy as np

from blocking import TOKEN_TYPES, block
from prepare import CLEAN_VERSION, prepare

if __name__ == "__main__":
    DATA, CACHE, SPLIT = sys.argv[1:4]
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 50
    max_df = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
    types = set(sys.argv[6]) if len(sys.argv) > 6 else TOKEN_TYPES
    tag = CLEAN_VERSION + "".join(sorted(types))
    t = time.time()
    clean = prepare(DATA, SPLIT, CACHE)
    print(f"prepared {len(clean):,} records ({time.time() - t:.0f}s)", flush=True)
    q_rows = np.flatnonzero(clean.src.values == 1)
    pairs = block(clean, q_rows, k=k, max_df=max_df, types=types, log=lambda m: print(m, flush=True))
    pairs.to_parquet(f"{CACHE}/{SPLIT}_pairs_{tag}.parquet", index=False)
    print(f"{len(pairs):,} pairs for {len(q_rows):,} S1s -> tag {tag} ({time.time() - t:.0f}s)", flush=True)
