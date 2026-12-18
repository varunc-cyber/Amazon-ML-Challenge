"""Print false positives / false negatives from an experiment's validation predictions.
Usage: python errors.py DATA CACHE TAG THRESHOLD [n]"""
import sys

import numpy as np
import pandas as pd

from prepare import prepare

if __name__ == "__main__":
    DATA, CACHE, TAG, THR = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 30
    clean = prepare(DATA, "train", CACHE)
    vp = pd.read_parquet(f"{CACHE}/exp_{TAG}/val_pred.parquet")
    vp["keep"] = vp.p >= THR
    top = vp.groupby("q").p.transform("max")
    fp = vp[vp.keep & ~vp.y]
    fn = vp[~vp.keep & vp.y]
    print(f"false positives: {len(fp):,}   false negatives (in candidates): {len(fn):,}")
    # How many FP land on true singletons? Those cost a full 1.0 each.
    nt = vp.groupby("q").y.sum()
    print(f"FP pairs whose S1 has no true match among candidates: {(nt.reindex(fp.q).values == 0).mean():.1%}")

    def show(df, title):
        print(f"\n===== {title} =====")
        for r in df.sample(min(n, len(df)), random_state=0).itertuples():
            a, b = clean.iloc[r.q], clean.iloc[r.c]
            print(f"p={r.p:.3f} (best for S1 {top[r.Index]:.3f}) [{a.country}]\n"
                  f"   S1: {a['name']} | {a.addr}\n   S{b.src}: {b['name']} | {b.addr}")

    show(fp, "FALSE POSITIVES (predicted match, not true)")
    show(fn, "FALSE NEGATIVES (true match, below threshold)")
