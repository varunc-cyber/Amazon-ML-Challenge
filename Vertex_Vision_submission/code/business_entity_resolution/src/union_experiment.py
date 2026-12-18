"""Validation of the full improved design:
  candidates = blocking top-30 ∪ two-hop expansion      (union.py / expand.py)
  stage 1    = two cross-fitted LightGBMs on union features (up to 1500 trees)
  stage 2    = union features + competition features + sibling-agreement features
  decision   = expected-F0.5 per S1 (alpha, gamma tuned on one half of validation,
               reported on the other half) + one-to-one
Usage: python union_experiment.py DATA CACHE FEAT_DIR P1_OLD UNION_DIR TAG
All printed scores are VALIDATION estimates."""
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd

import model
from data_io import load_ground_truth
from decide import expected_f_decision
from experiment import sweep, true_pair_keys
from metrics import macro_f05_arrays
from prepare import prepare
from siblings import SIB_FEATURES, sibling_features
from twostage import STAGE2_FEATURES, stage2_features
from union_v1 import UNION_FEATURES, build_union, load_union

SEED = 42
N_FOLD = 400_000
STAGE1_ROUNDS = 1500
PRED_CHUNK = 2_000_000


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


def split_es(qs):
    return qs[len(qs) // 10:], qs[: len(qs) // 10]


def predict_rows(b, X, rows):
    return np.concatenate([model.predict(b, X[rows[s:s + PRED_CHUNK]]) for s in range(0, len(rows), PRED_CHUNK)])


class Stack:
    def __init__(self, X, *extra):
        self.X, self.extra = X, extra

    def __getitem__(self, rows):
        return np.hstack([self.X[rows]] + [e[rows] for e in self.extra])


def decide(q, c, p, alpha, gamma):
    keep = expected_f_decision(q, p, alpha, gamma)
    return keep & (p >= pd.Series(p).groupby(c).transform("max").values)


if __name__ == "__main__":
    DATA, CACHE, FEAT, P1_OLD, UDIR, TAG = sys.argv[1:7]
    out_dir = os.path.join(CACHE, f"exp_{TAG}")
    os.makedirs(out_dir, exist_ok=True)
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_q = idx.get_indexer(split.entity_id[split.is_val].values)
    tr_all = idx.get_indexer(split.entity_id[~split.is_val].values)
    nt_val = pd.Series([len(truth[x]) for x in split.entity_id[split.is_val].values], index=val_q)
    X_old = np.load(os.path.join(FEAT, "all_X.npy"), mmap_mode="r")

    if not os.path.exists(os.path.join(UDIR, "qcy.npy")):
        qcy = np.load(os.path.join(FEAT, "all_qcy.npy"))
        build_union(clean, X_old, qcy[:, 0], qcy[:, 1], np.load(P1_OLD), 30, UDIR,
                    true_keys=true_pair_keys(idx, truth), log=log)
        del qcy
    del truth, idx
    X, q, c, y = load_union(X_old, UDIR)
    log(f"union: {len(q):,} pairs x {X.shape[1]} features; positives {y.sum():,}")

    perm = np.random.default_rng(SEED).permutation(tr_all)
    fold = {"A": perm[:N_FOLD], "B": perm[N_FOLD:2 * N_FOLD]}
    p1_path = os.path.join(out_dir, "p1.npy")
    if not os.path.exists(p1_path):
        p1 = np.zeros(len(q), np.float32)
        nm = np.zeros(len(q), np.int8)
        for k in ("A", "B"):
            tr, es = split_es(fold[k])
            b = model.train_rows(X, y, np.flatnonzero(np.isin(q, tr)), np.flatnonzero(np.isin(q, es)),
                                 UNION_FEATURES, rounds=STAGE1_ROUNDS, params=model.PARAMS_FAST)
            b.save_model(os.path.join(out_dir, f"stage1_{k}.txt"))
            target = np.flatnonzero(~np.isin(q, fold[k]))
            p1[target] += predict_rows(b, X, target)
            nm[target] += 1
            log(f"stage-1 {k}: {b.best_iteration} trees, scored {len(target):,} pairs")
        p1 /= np.maximum(nm, 1)
        np.save(p1_path, p1)
    p1 = np.load(p1_path)
    rv = np.flatnonzero(np.isin(q, val_q))
    sweep(q[rv], p1[rv], y[rv], nt_val, "VALIDATION union stage-1")

    sib_path = os.path.join(out_dir, "sib.npy")
    if not os.path.exists(sib_path):
        np.save(sib_path, sibling_features(clean, q, c, p1))
    SB = np.load(sib_path)
    del clean
    S2 = stage2_features(q, c, p1)
    log("stage-2 + sibling features ready")

    names = UNION_FEATURES + STAGE2_FEATURES + SIB_FEATURES
    s2_tr = np.concatenate([split_es(fold[k])[0][: N_FOLD // 2] for k in ("A", "B")])
    s2_es = np.concatenate([split_es(fold[k])[1] for k in ("A", "B")])
    XS = Stack(X, S2, SB)
    b2 = model.train_rows(XS, y, np.flatnonzero(np.isin(q, s2_tr)), np.flatnonzero(np.isin(q, s2_es)), names)
    b2.save_model(os.path.join(out_dir, "stage2.txt"))
    log(f"stage-2: {b2.best_iteration} trees")

    qv, cv, yv = q[rv], c[rv], y[rv]
    pv = predict_rows(b2, XS, rv)
    log(f"VALIDATION union ceiling: {macro_f05_arrays(qv, yv, yv, nt_val):.4f}")
    best = sweep(qv, pv, yv, nt_val, "VALIDATION union stage-2 (threshold)")

    # tune decision on one half of validation S1s, report on the other half
    half = np.random.default_rng(0).random(len(val_q)) < 0.5
    H = {"tune": val_q[half], "report": val_q[~half]}
    M = {k: np.isin(qv, v) for k, v in H.items()}
    score = lambda part, a, g: macro_f05_arrays(qv[M[part]], decide(qv[M[part]], cv[M[part]], pv[M[part]], a, g),
                                                yv[M[part]], nt_val.loc[H[part]])
    grid = {(a, g): score("tune", a, g) for a, g in itertools.product([0.9, 1.0, 1.1, 1.25], [0.75, 1.0, 1.5, 2.0])}
    a, g = max(grid, key=grid.get)
    rep = score("report", a, g)
    full = macro_f05_arrays(qv, decide(qv, cv, pv, a, g), yv, nt_val)
    log(f"VALIDATION union expected-F alpha={a} gamma={g}: tune {grid[(a, g)]:.4f}  report-half {rep:.4f}  all {full:.4f}")
    imp = pd.Series(b2.feature_importance("gain"), index=names).sort_values(ascending=False)
    print("top features:\n", (imp / imp.sum()).round(3).head(12).to_string())
    pd.DataFrame({"q": qv, "c": cv, "p": pv, "y": yv}).to_parquet(os.path.join(out_dir, "val_pred.parquet"))
    with open(os.path.join(CACHE, "results.tsv"), "a") as f:
        f.write(f"{TAG}\tunion+siblings\tthr={best[0]:.4f}@{best[1]}\texpF(a={a},g={g}) report={rep:.4f} all={full:.4f}\n")
