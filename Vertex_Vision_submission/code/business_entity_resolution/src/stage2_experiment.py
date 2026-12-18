"""Round 2: two-stage model on validation.
Usage: python stage2_experiment.py DATA CACHE FEAT_DIR TAG [n_fold_entities] [stage1_rounds]
FEAT_DIR holds all_X.npy / all_qcy.npy from featurize_all.py (all train pairs).
All printed scores are VALIDATION estimates."""
import os
import sys
import time

import numpy as np
import pandas as pd

import model
from data_io import load_ground_truth
from experiment import FEATURE_NAMES, sweep
from metrics import macro_f05_arrays
from prepare import prepare
from twostage import STAGE2_FEATURES, stage2_features

SEED = 42
PRED_CHUNK = 2_000_000


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


def rows_of(q_all, qs):
    return np.flatnonzero(np.isin(q_all, qs))


def split_es(qs):
    return qs[len(qs) // 10:], qs[: len(qs) // 10]


def predict_rows(booster, X, rows):
    out = np.empty(len(rows), np.float32)
    for s in range(0, len(rows), PRED_CHUNK):
        out[s:s + PRED_CHUNK] = model.predict(booster, np.asarray(X[rows[s:s + PRED_CHUNK]]))
    return out


if __name__ == "__main__":
    DATA, CACHE, FEAT_DIR, TAG = sys.argv[1:5]
    N_FOLD = int(sys.argv[5]) if len(sys.argv) > 5 else 400_000
    R1 = int(sys.argv[6]) if len(sys.argv) > 6 else 800
    out_dir = os.path.join(CACHE, f"exp_{TAG}")
    os.makedirs(out_dir, exist_ok=True)

    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_q = idx.get_indexer(split.entity_id[split.is_val].values)
    tr_all = idx.get_indexer(split.entity_id[~split.is_val].values)
    nt_val = pd.Series([len(truth[x]) for x in split.entity_id[split.is_val].values], index=val_q)
    del clean, idx, truth, split, tr_all   # free ~3 GB before the heavy part

    X = np.load(os.path.join(FEAT_DIR, "all_X.npy"), mmap_mode="r")
    qcy = np.load(os.path.join(FEAT_DIR, "all_qcy.npy"))
    q_all, c_all, y_all = qcy[:, 0], qcy[:, 1], qcy[:, 2].astype(bool)
    del qcy
    log(f"{len(q_all):,} pairs x {X.shape[1]} features (memmap)")

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(tr_all)
    fold = {"A": perm[:N_FOLD], "B": perm[N_FOLD:2 * N_FOLD]}

    # ---- stage 1: two fold models, out-of-fold scores for every pair ----
    p1 = np.zeros(len(q_all), np.float32)
    n_models = np.zeros(len(q_all), np.int8)
    in_fold = {k: np.isin(q_all, v) for k, v in fold.items()}
    for k, other in (("A", "B"), ("B", "A")):
        tr, es = split_es(fold[k])
        r_tr, r_es = rows_of(q_all, tr), rows_of(q_all, es)
        b = model.train_rows(X, y_all, r_tr, r_es, FEATURE_NAMES, rounds=R1, params=model.PARAMS_FAST)
        b.save_model(os.path.join(out_dir, f"stage1_{k}.txt"))
        log(f"stage-1 model {k}: {b.best_iteration} trees")
        target = np.flatnonzero(~in_fold[k])          # never score its own training entities
        p1[target] += predict_rows(b, X, target)
        n_models[target] += 1
        log(f"stage-1 model {k} scored {len(target):,} pairs")
    p1 /= np.maximum(n_models, 1)

    rv = rows_of(q_all, val_q)
    f1 = sweep(q_all[rv], p1[rv], y_all[rv], nt_val, "VALIDATION stage-1 (avg of A,B)")

    # ---- stage 2 ----
    S2 = stage2_features(q_all, c_all, p1)
    log("stage-2 features done")
    names = FEATURE_NAMES + STAGE2_FEATURES
    s2_tr = np.concatenate([split_es(fold["A"])[0][: N_FOLD // 2], split_es(fold["B"])[0][: N_FOLD // 2]])
    s2_es = np.concatenate([split_es(fold["A"])[1], split_es(fold["B"])[1]])
    r_tr, r_es = rows_of(q_all, s2_tr), rows_of(q_all, s2_es)
    Xtr = np.hstack([np.asarray(X[r_tr]), S2[r_tr]])
    Xes = np.hstack([np.asarray(X[r_es]), S2[r_es]])
    b2 = model.train(Xtr, y_all[r_tr], Xes, y_all[r_es], names)
    b2.save_model(os.path.join(out_dir, "stage2.txt"))
    log(f"stage-2 model: {b2.best_iteration} trees on {len(r_tr):,} pairs")
    del Xtr, Xes

    p2 = np.empty(len(rv), np.float32)
    for s in range(0, len(rv), PRED_CHUNK):
        r = rv[s:s + PRED_CHUNK]
        p2[s:s + PRED_CHUNK] = model.predict(b2, np.hstack([np.asarray(X[r]), S2[r]]))
    qv, cv, yv = q_all[rv], c_all[rv], y_all[rv]
    ceiling = macro_f05_arrays(qv, yv, yv, nt_val)
    log(f"VALIDATION ceiling: {ceiling:.4f}")
    f2 = sweep(qv, p2, yv, nt_val, "VALIDATION stage-2")
    is_best = p2 >= pd.Series(p2).groupby(cv).transform("max").values
    f21 = sweep(qv, np.where(is_best, p2, 0), yv, nt_val, "VALIDATION stage-2 + one-to-one")

    imp = pd.Series(b2.feature_importance("gain"), index=names).sort_values(ascending=False)
    print("top stage-2 features by gain:\n", (imp / imp.sum()).round(3).head(15).to_string())
    pd.DataFrame({"q": qv, "c": cv, "p": p2, "y": yv}).to_parquet(os.path.join(out_dir, "val_pred.parquet"))
    with open(os.path.join(CACHE, "results.tsv"), "a") as f:
        f.write(f"{TAG}\ttwo-stage\tceiling={ceiling:.4f}\tstage1={f1[0]:.4f}@{f1[1]}"
                f"\tthr={f2[0]:.4f}@{f2[1]}\tthr+1to1={f21[0]:.4f}@{f21[1]}\n")
