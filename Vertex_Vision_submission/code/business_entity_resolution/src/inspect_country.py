"""Print uncertain candidates (0.1 < p1 < 0.9) for random TEST S1s of one country label.
Usage: python inspect_country.py DATA CACHE COUNTRY N"""
import sys

import numpy as np
import pandas as pd

from prepare import prepare

if __name__ == "__main__":
    DATA, CACHE, CTRY, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    clean = prepare(DATA, "test", CACHE)
    raw = pd.concat([pd.read_parquet(f"{CACHE}/test_source{k}.parquet") for k in (1, 2, 3)], ignore_index=True)
    qcy = np.load(f"{CACHE}/union_test/qcy.npy")
    p = np.load(f"{CACHE}/stage1u_p_test.npy")
    q, c = qcy[:, 0], qcy[:, 1]
    ctry = clean.country.to_numpy(dtype=object, na_value="")
    unc = (p > 0.1) & (p < 0.9) & (ctry[q] == CTRY)
    qs = np.random.default_rng(3).choice(np.unique(q[unc]), N, replace=False)
    for s in qs:
        r = np.flatnonzero(q == s)
        r = r[np.argsort(-p[r])][:6]
        print(f"\nS1 {raw.business_name.iat[s]} | {raw.business_address.iat[s]}")
        for i in r:
            print(f"   {p[i]:.2f}  {raw.entity_id.iat[c[i]][:2]} {raw.business_name.iat[c[i]]} | {raw.business_address.iat[c[i]]}")
