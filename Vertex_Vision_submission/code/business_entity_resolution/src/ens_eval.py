"""VALIDATION: round-5 model, round-6 (hidden-world) model and their average, scored in the
normal world and in the hidden world (hidden_world.py, same hidden S1s as round 6).
Usage: python ens_eval.py DATA CACHE HIDE_SHARE"""
import itertools
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from data_io import load_ground_truth
from decide import expected_f_decision
from experiment import SHIFT
from hidden_world import HiddenWorldX, hidden_s1_set
from metrics import macro_f05_arrays
from prepare import prepare
from union import load_union
from union3_experiment import predict_all, stage2_on


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


def decide(q, c, p, a, g):
    keep = expected_f_decision(q, p, a, g)
    cmax = np.zeros(int(c.max()) + 1, np.float32)
    np.maximum.at(cmax, c, p)
    return keep & (p >= cmax[c])


def preds(path, make):
    if not os.path.exists(path):
        q, c, y, p = make()
        pd.DataFrame({"q": q, "c": c, "p": p, "y": y}).to_parquet(path)
    return pd.read_parquet(path)


def scored(name, d, eval_q, nt):
    half = np.random.default_rng(0).random(len(eval_q)) < 0.5
    H = {"tune": eval_q[half], "report": eval_q[~half]}
    M = {k: np.isin(d.q.values, v) for k, v in H.items()}
    q, c, p, y = d.q.values, d.c.values, d.p.values, d.y.values
    f = lambda part, a, g: macro_f05_arrays(q[M[part]], decide(q[M[part]], c[M[part]], p[M[part]], a, g),
                                            y[M[part]], nt.loc[H[part]])
    grid = {(a, g): f("tune", a, g) for a, g in itertools.product([0.8, 0.9, 1.0, 1.1], [1.0, 1.5, 2.0])}
    a, g = max(grid, key=grid.get)
    full = macro_f05_arrays(q, decide(q, c, p, a, g), y, nt)
    log(f"VALIDATION {name:<28} alpha={a} gamma={g}: tune {grid[(a, g)]:.4f} report-half {f('report', a, g):.4f} all {full:.4f}")
    return full


def merge(a, b):
    m = a.merge(b, on=["q", "c"], how="outer", suffixes=("_a", "_b"))
    y = np.where(m.y_a.isna(), m.y_b, m.y_a).astype(bool)
    p = (m.p_a.fillna(0).values + m.p_b.fillna(0).values) / 2
    return pd.DataFrame({"q": m.q.values, "c": m.c.values, "p": p.astype(np.float32), "y": y})


if __name__ == "__main__":
    DATA, CACHE, HIDE = sys.argv[1], sys.argv[2], float(sys.argv[3])
    r5, r6 = os.path.join(CACHE, "exp_r5_union2"), os.path.join(CACHE, "exp_r6_hidden17")
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_ids = split.entity_id[split.is_val].values
    val_q = idx.get_indexer(val_ids)
    nt_all = pd.Series([len(truth[x]) for x in val_ids], index=val_q)
    del truth, idx
    X, q, c, y = load_union(np.load(f"{CACHE}/featall_train_K30/all_X.npy", mmap_mode="r"), f"{CACHE}/union2_train")
    hidden = hidden_s1_set(np.unique(q), HIDE)
    eval_q = np.setdiff1d(val_q, hidden)
    nt = nt_all.loc[eval_q]
    sel = lambda qq: np.isin(qq, eval_q)

    def r6_normal():
        b1 = [lgb.Booster(model_file=os.path.join(r6, f"stage1_{k}.txt")) for k in ("A", "B")]
        p1 = (predict_all(b1[0], X, len(q)) + predict_all(b1[1], X, len(q))) / 2
        return stage2_on(X, q, c, y, p1, clean, sel, lgb.Booster(model_file=os.path.join(r6, "stage2.txt")))

    def r5_hidden():
        XH = HiddenWorldX(X, f"{CACHE}/union2_train", clean, q, c, hidden)
        qh, ch, yh = q[XH.rows], c[XH.rows], y[XH.rows]
        b1 = [lgb.Booster(model_file=os.path.join(r5, f"stage1_{k}.txt")) for k in ("A", "B")]
        p1 = (predict_all(b1[0], XH, len(qh)) + predict_all(b1[1], XH, len(qh))) / 2
        return stage2_on(XH, qh, ch, yh, p1, clean, sel, lgb.Booster(model_file=os.path.join(r5, "stage2_big.txt")))

    worlds = {
        "normal": (pd.read_parquet(os.path.join(r5, "val_pred_big.parquet")),
                   preds(os.path.join(r6, "val_pred_normal.parquet"), r6_normal)),
        "hidden": (preds(os.path.join(r6, "val_pred_r5_hidden.parquet"), r5_hidden),
                   pd.read_parquet(os.path.join(r6, "val_pred_hidden.parquet"))),
    }
    for w, (a5, a6) in worlds.items():
        a5, a6 = a5[sel(a5.q.values)], a6[sel(a6.q.values)]
        scored(f"{w}: round 5", a5, eval_q, nt)
        scored(f"{w}: round 6", a6, eval_q, nt)
        scored(f"{w}: average of both", merge(a5, a6), eval_q, nt)
