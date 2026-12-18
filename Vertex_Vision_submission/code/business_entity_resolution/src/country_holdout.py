"""Country hold-out check (stand-in for the unseen test country, France).
Trains equal-sized single-stage models on US-only, India-only and mixed training pairs
(cached round-1 features) and scores each on the validation S1s of every country.
If a model trained on the *other* country scores close to the mixed model, the features
carry no country-specific shortcut. All numbers are VALIDATION estimates.
Usage: python country_holdout.py DATA CACHE FEAT_DIR"""
import os
import sys

import numpy as np
import pandas as pd

import model
from data_io import load_ground_truth
from experiment import FEATURE_NAMES, sweep
from prepare import CLEAN_VERSION

if __name__ == "__main__":
    DATA, CACHE, FEAT = sys.argv[1:4]
    cl = pd.read_parquet(os.path.join(CACHE, f"train_clean_{CLEAN_VERSION}.parquet"), columns=["entity_id", "country"])
    country = cl.country.to_numpy(dtype=object)
    truth = load_ground_truth(DATA, CACHE)
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    idx = pd.Index(cl.entity_id.to_numpy(dtype=object))
    val_q = idx.get_indexer(split.entity_id[split.is_val].values)
    nt_all = pd.Series([len(truth[i]) for i in split.entity_id[split.is_val].values], index=val_q)
    del cl, truth, idx

    ld = lambda n: (np.load(os.path.join(FEAT, f"{n}_X.npy"), mmap_mode="r"), np.load(os.path.join(FEAT, f"{n}_qcy.npy")))
    Xt, qcyt = ld("train")
    Xe, qcye = ld("es")
    Xv, qcyv = ld("val")
    ct, ce, cv = country[qcyt[:, 0]], country[qcye[:, 0]], country[qcyv[:, 0]]
    rng = np.random.default_rng(42)
    n_rows = min((ct == "US").sum(), (ct == "India").sum())
    res = {}
    for name, pick in [("US only", ct == "US"), ("India only", ct == "India"), ("mixed", np.ones(len(ct), bool))]:
        r = np.flatnonzero(pick)
        r = np.sort(rng.choice(r, size=min(n_rows, len(r)), replace=False))   # equal training size
        re_ = np.flatnonzero(ce == "US") if name == "US only" else (
            np.flatnonzero(ce == "India") if name == "India only" else np.arange(len(ce)))
        b = model.train(np.asarray(Xt[r]), qcyt[r, 2].astype(bool), np.asarray(Xe[re_]),
                        qcye[re_, 2].astype(bool), FEATURE_NAMES, rounds=800, params=model.PARAMS_FAST)
        for vc in ("US", "India"):
            m = cv == vc
            qs = np.unique(qcyv[m, 0])
            p = model.predict(b, np.asarray(Xv[np.flatnonzero(m)]))
            nt = nt_all.loc[val_q[np.isin(val_q, qs) | (country[val_q] == vc)]]
            res[(name, vc)] = sweep(qcyv[m, 0], p, qcyv[m, 2].astype(bool), nt, f"train {name:<10} -> val {vc}")[0]
    print("\nValidation macro F0.5 (rows: training data, cols: evaluated country)")
    print(pd.Series(res).unstack().round(4).to_string())
