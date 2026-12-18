"""Does a legal-form conflict (e.g. SARL vs SAS, LLC vs Inc) mean 'different business'?
Checks match rates on VALIDATION S1 candidate pairs with 0.05 < p1 < 0.95.
Usage: python legal_check.py DATA CACHE"""
import sys

import numpy as np
import pandas as pd

from normalize import LEGAL_FORMS
from prepare import prepare

if __name__ == "__main__":
    DATA, CACHE = sys.argv[1:3]
    clean = prepare(DATA, "train", CACHE)
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    ids = clean.entity_id.to_numpy(dtype=object, na_value="")
    val_q = np.flatnonzero(pd.Series(ids).isin(set(split.entity_id[split.is_val])).values)
    qcy = np.load(f"{CACHE}/union_train/qcy.npy")
    p = np.load(f"{CACHE}/stage1u_p_train.npy")
    m = np.isin(qcy[:, 0], val_q) & (p > 0.05) & (p < 0.95)
    q, c, y = qcy[m, 0], qcy[m, 1], qcy[m, 2].astype(bool)
    name = clean.name.to_numpy(dtype=object, na_value="")
    ctry = clean.country.to_numpy(dtype=object, na_value="")
    lf = lambda s: frozenset(t for t in s.split() if t in LEGAL_FORMS)
    a = [lf(name[i]) for i in q]
    b = [lf(name[i]) for i in c]
    state = np.array(["both, same" if x and z and x == z else "both, overlap" if x & z else
                      "both, conflict" if x and z else "one side only" if x or z else "neither"
                      for x, z in zip(a, b)])
    df = pd.DataFrame({"state": state, "y": y, "ctry": ctry[q]})
    print(df.groupby(["ctry", "state"]).y.agg(["mean", "size"]).round(3).to_string())
