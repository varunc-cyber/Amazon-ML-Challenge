"""Smoke test + timing for features on a small pair sample."""
import sys
import time

import pandas as pd

from features import STRING_FEATURES, group_features, string_features
from prepare import prepare

if __name__ == "__main__":
    clean = prepare(sys.argv[1], "train", sys.argv[2])
    pairs = pd.read_parquet(f"{sys.argv[2]}/val_pairs_maxdf1000.parquet")
    pairs = pairs[pairs.brank < 30].reset_index(drop=True)
    t = time.time(); gf = group_features(pairs); print("group", gf.shape, f"{time.time() - t:.1f}s")
    print(gf.describe().T[["mean", "min", "max"]].round(3))
    sub = pairs.iloc[:400_000]
    t = time.time(); X = string_features(clean, sub.q.values, sub.c.values); dt = time.time() - t
    print("string", X.shape, f"{dt:.1f}s -> {len(sub) / dt:,.0f} pairs/s")
    print(pd.DataFrame(X[:3], columns=STRING_FEATURES).T)
