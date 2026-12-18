"""VALIDATION: average of 2 cascades (normal + hidden 17%) vs 3 cascades (+ hidden 25%, seed 12),
in the normal world and in the reference hidden world (17%, seed 11), same S1s as ens_eval.py.
Usage: python ens_eval3.py DATA CACHE"""
import itertools
import sys

import numpy as np
import pandas as pd

from data_io import load_ground_truth
from ens_eval import decide
from hidden_world import hidden_s1_set
from metrics import macro_f05_arrays
from prepare import prepare


def avg(frames):
    m = None
    for i, f in enumerate(frames):
        f = f.rename(columns={"p": f"p{i}", "y": f"y{i}"})
        m = f if m is None else m.merge(f, on=["q", "c"], how="outer")
    ps = m[[f"p{i}" for i in range(len(frames))]].fillna(0).to_numpy()
    ys = m[[f"y{i}" for i in range(len(frames))]].bfill(axis=1).iloc[:, 0].astype(bool).to_numpy()
    return pd.DataFrame({"q": m.q.values, "c": m.c.values, "p": ps.mean(1).astype(np.float32), "y": ys})


if __name__ == "__main__":
    DATA, CACHE = sys.argv[1:3]
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    vid = split.entity_id[split.is_val].values
    vq = idx.get_indexer(vid)
    nt_all = pd.Series([len(truth[x]) for x in vid], index=vq)
    q = np.load(f"{CACHE}/union2_train/qcy.npy")[:, 0]
    eq = np.setdiff1d(vq, hidden_s1_set(np.unique(q), 0.17, 11))
    nt = nt_all.loc[eq]
    r5, r6, r8 = (f"{CACHE}/{d}" for d in ("exp_r5_union2", "exp_r6_hidden17", "exp_r8_hidden25s12"))
    rd = lambda path: (lambda d: d[np.isin(d.q.values, eq)])(pd.read_parquet(path))
    W = {"normal": [rd(f"{r5}/val_pred_big.parquet"), rd(f"{r6}/val_pred_normal.parquet"), rd(f"{r8}/val_pred_normal.parquet")],
         "hidden": [rd(f"{r6}/val_pred_r5_hidden.parquet"), rd(f"{r6}/val_pred_hidden.parquet"), rd(f"{r8}/val_pred_ref_hidden.parquet")]}
    rows = []
    for a, g in itertools.product([0.8, 0.9, 1.0, 1.1], [1.0, 1.5, 2.0]):
        r = [a, g]
        for w, fr in W.items():
            for name, sel in (("2cas", fr[:2]), ("3cas", fr)):
                d = avg(sel)
                r.append(macro_f05_arrays(d.q.values, decide(d.q.values, d.c.values, d.p.values, a, g), d.y.values, nt))
        rows.append(r)
    df = pd.DataFrame(rows, columns=["alpha", "gamma", "normal_2cas", "normal_3cas", "hidden_2cas", "hidden_3cas"])
    print(f"VALIDATION, {len(eq):,} validation S1s (not hidden in the reference hidden world)")
    print(df.round(4).to_string(index=False))
