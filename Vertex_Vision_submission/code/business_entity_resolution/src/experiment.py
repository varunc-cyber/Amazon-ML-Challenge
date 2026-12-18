"""Train on 80% of train S1 entities, evaluate macro F0.5 on the 20% validation entities.
Usage: python experiment.py DATA CACHE TAG PAIRS_TAG [K] [n_train_entities]
  PAIRS_TAG selects CACHE/train_pairs_{PAIRS_TAG}.parquet (written by block_all.py).

Stages: cleaned records -> blocking pairs (top-K) -> features -> LightGBM -> threshold sweep.
Feature matrices are cached per (PAIRS_TAG, K) so model-only experiments are fast.
All numbers printed here are VALIDATION estimates (held-out train entities), not test scores.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import model
from data_io import load_ground_truth
from features import (GROUP_FEATURES, RARITY_FEATURES, STRING_FEATURES, group_features,
                      name_rarity, string_features)
from metrics import macro_f05_arrays
from prepare import prepare

SEED = 42
SHIFT = np.int64(1 << 24)   # pair key = q * 2^24 + c   (c < 16.7M records)
FEATURE_NAMES = STRING_FEATURES + GROUP_FEATURES + RARITY_FEATURES + ["c_src"]


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


def true_pair_keys(idx, truth):
    s1 = [k for k, v in truth.items() for _ in v]
    m = [x for v in truth.values() for x in v]
    return idx.get_indexer(s1).astype(np.int64) * SHIFT + idx.get_indexer(m)


def build_matrix(clean, q, c, gf_rows, rarity):
    Xs = string_features(clean, q, c)
    src = clean.src.values[c].astype(np.float32)[:, None]
    return np.hstack([Xs, gf_rows, rarity[q], rarity[c], src])


def sweep(q, p, y, n_true, label):
    best = (0, None)
    for t in np.round(np.arange(0.05, 0.96, 0.025), 3):
        f = macro_f05_arrays(q, p >= t, y, n_true)
        best = max(best, (f, t))
    log(f"{label}: best macro F0.5 = {best[0]:.4f} at threshold {best[1]}")
    return best


if __name__ == "__main__":
    DATA, CACHE, TAG, PAIRS_TAG = sys.argv[1:5]
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 30
    N_TRAIN = int(sys.argv[6]) if len(sys.argv) > 6 else 500_000
    out_dir = os.path.join(CACHE, f"exp_{TAG}")
    feat_dir = os.path.join(CACHE, f"feat_{PAIRS_TAG}_K{K}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(feat_dir, exist_ok=True)

    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))   # entity_id -> row position
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_q = idx.get_indexer(split.entity_id[split.is_val].values)
    tr_all = idx.get_indexer(split.entity_id[~split.is_val].values)
    rng = np.random.default_rng(SEED)
    tr_q = rng.choice(tr_all, size=min(N_TRAIN, len(tr_all)), replace=False)
    es_q = tr_q[: len(tr_q) // 10]            # early-stopping slice of TRAIN entities
    tr_q = tr_q[len(tr_q) // 10:]
    sets = [("train", tr_q), ("es", es_q), ("val", val_q)]

    if not all(os.path.exists(os.path.join(feat_dir, f"{n}_X.npy")) for n, _ in sets):
        # filter while reading: never hold all top-50 pairs (110M rows) in memory
        pairs = pd.read_parquet(f"{CACHE}/train_pairs_{PAIRS_TAG}.parquet", filters=[("brank", "<", K)])
        log(f"{len(pairs):,} candidate pairs at K={K}")
        y_all = np.isin(pairs.q.values.astype(np.int64) * SHIFT + pairs.c.values, true_pair_keys(idx, truth))
        gf = group_features(pairs)             # needs ALL pairs so reverse ranks see every competitor
        rarity = name_rarity(clean)
        log("group + rarity features done")
        for name, qs in sets:
            r = np.flatnonzero(np.isin(pairs.q.values, qs))
            q, c = pairs.q.values[r], pairs.c.values[r]
            X = build_matrix(clean, q, c, gf[r], rarity)
            np.save(os.path.join(feat_dir, f"{name}_X.npy"), X)
            np.save(os.path.join(feat_dir, f"{name}_qcy.npy"), np.stack([q, c, y_all[r]], axis=1).astype(np.int32))
            log(f"features {name}: {X.shape[0]:,} pairs x {X.shape[1]} features, positive rate {y_all[r].mean():.4f}")
            del X
        del pairs, gf, y_all

    def get(name):
        X = np.load(os.path.join(feat_dir, f"{name}_X.npy"))
        qcy = np.load(os.path.join(feat_dir, f"{name}_qcy.npy"))
        return X, qcy[:, 0], qcy[:, 1], qcy[:, 2].astype(bool)

    Xt, _, _, yt = get("train")
    Xe, _, _, ye = get("es")
    booster = model.train(Xt, yt, Xe, ye, FEATURE_NAMES)
    booster.save_model(os.path.join(out_dir, "model.txt"))
    log(f"trained {booster.best_iteration} trees")
    del Xt, Xe

    Xv, qv, cv, yv = get("val")
    pv = model.predict(booster, Xv)
    ids = idx.values
    nt = pd.Series([len(truth[ids[x]]) for x in val_q], index=val_q)
    ceiling = macro_f05_arrays(qv, yv, yv, nt)
    log(f"VALIDATION ceiling (perfect model on these candidates): {ceiling:.4f}")
    best = sweep(qv, pv, yv, nt, "VALIDATION threshold only")

    # One-to-one: a record belongs to at most one S1, so keep it only for its best-scoring S1
    df = pd.DataFrame({"c": cv, "p": pv})
    is_best = df.p.values >= df.groupby("c").p.transform("max").values
    best11 = sweep(qv, np.where(is_best, pv, 0), yv, nt, "VALIDATION threshold + one-to-one (val S1s only)")

    imp = pd.Series(booster.feature_importance("gain"), index=FEATURE_NAMES).sort_values(ascending=False)
    print("top features by gain:\n", (imp / imp.sum()).round(3).head(15).to_string())
    pd.DataFrame({"q": qv, "c": cv, "p": pv, "y": yv}).to_parquet(os.path.join(out_dir, "val_pred.parquet"))
    with open(os.path.join(CACHE, "results.tsv"), "a") as f:
        f.write(f"{TAG}\tpairs={PAIRS_TAG}\tK={K}\tceiling={ceiling:.4f}\tthr={best[0]:.4f}@{best[1]}"
                f"\tthr+1to1={best11[0]:.4f}@{best11[1]}\n")
