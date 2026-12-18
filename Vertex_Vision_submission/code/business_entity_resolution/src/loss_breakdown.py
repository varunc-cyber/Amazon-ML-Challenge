"""Where does macro F0.5 get lost? Splits the validation loss by entity type.
Usage: python loss_breakdown.py DATA CACHE TAG THRESHOLD"""
import sys

import numpy as np
import pandas as pd

from data_io import load_ground_truth
from prepare import prepare

if __name__ == "__main__":
    DATA, CACHE, TAG, THR = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    val_ids = split.entity_id[split.is_val].values
    val_q = idx.get_indexer(val_ids)
    vp = pd.read_parquet(f"{CACHE}/exp_{TAG}/val_pred.parquet")
    vp["k"] = vp.p >= THR
    g = vp.assign(tp=vp.k & vp.y).groupby("q").agg(npred=("k", "sum"), tp=("tp", "sum"), incand=("y", "sum"))
    g = g.reindex(val_q, fill_value=0)
    nt = np.array([len(truth[i]) for i in val_ids])
    npred, tp, incand = g.npred.values, g.tp.values, g.incand.values
    f = np.where(nt == 0, (npred == 0).astype(float), 1.25 * tp / np.maximum(npred + 0.25 * nt, 1e-9))
    loss = 1 - f
    fp = npred - tp
    country = clean.country.to_numpy(dtype=object)[val_q]
    cats = {
        "singleton predicted non-empty": (nt == 0) & (npred > 0),
        "non-singleton predicted empty": (nt > 0) & (npred == 0),
        "has false positives (non-singleton)": (nt > 0) & (npred > 0) & (fp > 0),
        "only misses, all found by blocking": (nt > 0) & (npred > 0) & (fp == 0) & (tp < incand),
        "only misses due to blocking": (nt > 0) & (npred > 0) & (fp == 0) & (tp == incand) & (tp < nt),
    }
    N = len(nt)
    print(f"macro F0.5 = {f.mean():.4f}; total loss = {loss.sum() / N:.4f}")
    for name, m in cats.items():
        print(f"  {name:<40} entities {m.sum():>7,}  loss share {loss[m].sum() / N:.4f}")
    for ctry in pd.unique(country):
        m = country == ctry
        print(f"  country {ctry:<8} F0.5 {f[m].mean():.4f}  singleton rate {(nt[m] == 0).mean():.3f}")
    n_pred_single = ((nt == 0) & (npred > 0)).sum()
    print(f"singletons: {(nt == 0).sum():,}, wrongly given a match: {n_pred_single:,}")
