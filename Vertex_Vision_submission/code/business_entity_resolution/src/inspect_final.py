"""Print random TEST S1s of one country with the final decision: kept candidates (+) and the
best rejected ones (-), using the saved stage-2 scores. Usage:
python inspect_final.py DATA CACHE COUNTRY N ALPHA GAMMA [SEED]"""
import sys

import numpy as np
import pandas as pd

from decide import expected_f_decision
from prepare import prepare

if __name__ == "__main__":
    DATA, CACHE, CTRY, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    ALPHA, GAMMA = float(sys.argv[5]), float(sys.argv[6])
    seed = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    clean = prepare(DATA, "test", CACHE)
    ctry = clean.country.to_numpy(dtype=object, na_value="")
    del clean
    raw = pd.concat([pd.read_parquet(f"{CACHE}/test_source{k}.parquet") for k in (1, 2, 3)], ignore_index=True)
    qcy = np.load(f"{CACHE}/union2_test/qcy.npy")
    p = np.load(f"{CACHE}/stage2x_p_test.npy")
    m = p >= 0.001
    q, c, p = qcy[m, 0], qcy[m, 1], p[m]
    keep = expected_f_decision(q, p, ALPHA, GAMMA)
    cmax = np.zeros(int(c.max()) + 1, np.float32)
    np.maximum.at(cmax, c, p)
    keep &= p >= cmax[c]
    s1s = np.flatnonzero((ctry == CTRY) & (raw.entity_id.str.startswith("S1-").values))
    order = np.argsort(q, kind="stable")
    qs = q[order]
    for s in np.random.default_rng(seed).choice(s1s, N, replace=False):
        a, b = np.searchsorted(qs, s), np.searchsorted(qs, s, side="right")
        r = order[a:b]
        r = r[np.argsort(-p[r])][:8]
        print(f"\nS1 {raw.business_name.iat[s]} | {raw.business_address.iat[s]}")
        for i in r:
            flag = "+" if keep[i] else ("x" if p[i] < cmax[c[i]] else "-")
            print(f"  {flag} {p[i]:.2f} {raw.entity_id.iat[c[i]][:2]} {raw.business_name.iat[c[i]]} | {raw.business_address.iat[c[i]]}")
