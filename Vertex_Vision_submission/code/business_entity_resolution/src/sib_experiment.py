"""Phase A experiment: stage 2 + sibling-agreement features, on the SAME candidates.
Reuses the round-2 stage-1 models (same folds, same seed) and caches p1 and sibling
features. Usage: python sib_experiment.py DATA CACHE FEAT_DIR R2_TAG TAG [n_fold]
All printed scores are VALIDATION estimates."""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import model
from data_io import load_ground_truth
from decide import expected_f_decision
from experiment import FEATURE_NAMES, sweep
from metrics import macro_f05_arrays
from prepare import prepare
from siblings import SIB_FEATURES, sibling_features
from twostage import STAGE2_FEATURES, stage2_features

SEED = 42
PRED_CHUNK = 2_000_000


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


def split_es(qs):
    return qs[len(qs) // 10:], qs[: len(qs) // 10]


class Stacked:
    def __init__(self, X, *extra):
        self.X, self.extra = X, extra

    def __getitem__(self, rows):
        return np.hstack([np.asarray(self.X[rows])] + [e[rows] for e in self.extra])


if __name__ == "__main__":
    DATA, CACHE, FEAT_DIR, R2, TAG = sys.argv[1:6]
    N_FOLD = int(sys.argv[6]) if len(sys.argv) > 6 else 400_000
    r2_dir, out_dir = os.path.join(CACHE, f"exp_{R2}"), os.path.join(CACHE, f"exp_{TAG}")
    os.makedirs(out_dir, exist_ok=True)

    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_q = idx.get_indexer(split.entity_id[split.is_val].values)
    tr_all = idx.get_indexer(split.entity_id[~split.is_val].values)
    nt_val = pd.Series([len(truth[x]) for x in split.entity_id[split.is_val].values], index=val_q)
    del idx, truth

    X = np.load(os.path.join(FEAT_DIR, "all_X.npy"), mmap_mode="r")
    qcy = np.load(os.path.join(FEAT_DIR, "all_qcy.npy"))
    q_all, c_all, y_all = qcy[:, 0], qcy[:, 1], qcy[:, 2].astype(bool)
    del qcy
    perm = np.random.default_rng(SEED).permutation(tr_all)       # identical folds to round 2
    fold = {"A": perm[:N_FOLD], "B": perm[N_FOLD:2 * N_FOLD]}

    p1_path = os.path.join(r2_dir, "p1_train.npy")
    if not os.path.exists(p1_path):
        p1 = np.zeros(len(q_all), np.float32)
        n_m = np.zeros(len(q_all), np.int8)
        for k in ("A", "B"):
            b = lgb.Booster(model_file=os.path.join(r2_dir, f"stage1_{k}.txt"))
            target = np.flatnonzero(~np.isin(q_all, fold[k]))
            for s in range(0, len(target), PRED_CHUNK):
                r = target[s:s + PRED_CHUNK]
                p1[r] += b.predict(np.asarray(X[r]))
            n_m[target] += 1
            log(f"re-scored stage-1 model {k}")
        p1 /= np.maximum(n_m, 1)
        np.save(p1_path, p1)
    p1 = np.load(p1_path)

    sib_path = os.path.join(r2_dir, "sib_train.npy")
    if not os.path.exists(sib_path):
        np.save(sib_path, sibling_features(clean, q_all, c_all, p1))
    SB = np.load(sib_path)
    log("sibling features ready")
    del clean

    S2 = stage2_features(q_all, c_all, p1)
    names = FEATURE_NAMES + STAGE2_FEATURES + SIB_FEATURES
    s2_tr = np.concatenate([split_es(fold["A"])[0][: N_FOLD // 2], split_es(fold["B"])[0][: N_FOLD // 2]])
    s2_es = np.concatenate([split_es(fold["A"])[1], split_es(fold["B"])[1]])
    r_tr, r_es = np.flatnonzero(np.isin(q_all, s2_tr)), np.flatnonzero(np.isin(q_all, s2_es))
    XS = Stacked(X, S2, SB)
    b2 = model.train_rows(XS, y_all, r_tr, r_es, names)
    b2.save_model(os.path.join(out_dir, "stage2.txt"))
    log(f"stage-2 + siblings: {b2.best_iteration} trees")

    rv = np.flatnonzero(np.isin(q_all, val_q))
    p2 = np.concatenate([model.predict(b2, XS[rv[s:s + PRED_CHUNK]]) for s in range(0, len(rv), PRED_CHUNK)])
    qv, cv, yv = q_all[rv], c_all[rv], y_all[rv]
    best = sweep(qv, p2, yv, nt_val, "VALIDATION stage-2 + siblings (threshold)")
    keep = expected_f_decision(qv, p2, 1.0, 1.0)
    keep &= p2 >= pd.Series(p2).groupby(cv).transform("max").values
    fe = macro_f05_arrays(qv, keep, yv, nt_val)
    log(f"VALIDATION stage-2 + siblings (expected-F + one-to-one): {fe:.4f}")
    imp = pd.Series(b2.feature_importance("gain"), index=names).sort_values(ascending=False)
    print("top features:\n", (imp / imp.sum()).round(3).head(12).to_string())
    pd.DataFrame({"q": qv, "c": cv, "p": p2, "y": yv}).to_parquet(os.path.join(out_dir, "val_pred.parquet"))
    with open(os.path.join(CACHE, "results.tsv"), "a") as f:
        f.write(f"{TAG}\tstage2+siblings\tthr={best[0]:.4f}@{best[1]}\texpF+1to1={fe:.4f}\n")
