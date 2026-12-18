"""VALIDATION experiment for round 5:
  candidates = blocking top-30 + two-hop expansion + combined-token pass top-10 (union.py)
  stage 1    = two cross-fitted LightGBMs on union features (as before)
  stage 2    = trained only on pairs with p1 >= P1_MIN (keeps 99.98% of true pairs, ~17%
               of rows), which lets it use ALL training S1s instead of 400k.
               Variants: small (the old 400k S1s), big (all train S1s), big255
               (all train S1s, num_leaves 255).
  decision   = expected-F0.5 (alpha, gamma tuned on one half of validation, reported on
               the other half) + one-to-one.
Usage: python union2_experiment.py DATA CACHE TAG [variants]
All printed scores are VALIDATION estimates (held-out train entities)."""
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
from union import UNION_FEATURES, build_union, ensure_extra_features, load_union

SEED = 42
N_FOLD = 400_000
STAGE1_ROUNDS = 1500
P1_MIN = 1e-3
PRED_CHUNK = 2_000_000


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


def split_es(qs):
    return qs[len(qs) // 10:], qs[: len(qs) // 10]


def predict_rows(b, X, rows):
    return np.concatenate([model.predict(b, X[rows[s:s + PRED_CHUNK]]) for s in range(0, len(rows), PRED_CHUNK)])


class SubStack:
    """Rows of [union features | stage-2 | sibling] for the kept pairs only.
    Row r refers to kept pair r (global pair index kidx[r])."""
    def __init__(self, X, kidx, *extra):
        self.X, self.kidx, self.extra = X, kidx, extra

    def __getitem__(self, rows):
        return np.hstack([self.X[self.kidx[rows]]] + [e[rows] for e in self.extra])


def decide(q, c, p, alpha, gamma):
    keep = expected_f_decision(q, p, alpha, gamma)
    return keep & (p >= pd.Series(p).groupby(c).transform("max").values)


def report(name, qv, cv, pv, yv, val_q, nt_val, cache, tag):
    best = sweep(qv, pv, yv, nt_val, f"VALIDATION {name} (threshold)")
    half = np.random.default_rng(0).random(len(val_q)) < 0.5
    H = {"tune": val_q[half], "report": val_q[~half]}
    M = {k: np.isin(qv, v) for k, v in H.items()}
    score = lambda part, a, g: macro_f05_arrays(qv[M[part]], decide(qv[M[part]], cv[M[part]], pv[M[part]], a, g),
                                                yv[M[part]], nt_val.loc[H[part]])
    grid = {(a, g): score("tune", a, g) for a, g in itertools.product([0.9, 1.0, 1.1, 1.25], [0.75, 1.0, 1.5, 2.0])}
    a, g = max(grid, key=grid.get)
    rep = score("report", a, g)
    full = macro_f05_arrays(qv, decide(qv, cv, pv, a, g), yv, nt_val)
    log(f"VALIDATION {name} expected-F alpha={a} gamma={g}: tune {grid[(a, g)]:.4f}  report-half {rep:.4f}  all {full:.4f}")
    with open(os.path.join(cache, "results.tsv"), "a") as f:
        f.write(f"{tag}_{name}\tunion2(+xw top10)\tthr={best[0]:.4f}@{best[1]}\texpF(a={a},g={g}) report={rep:.4f} all={full:.4f}\n")
    return full


if __name__ == "__main__":
    DATA, CACHE, TAG = sys.argv[1:4]
    variants = sys.argv[4].split(",") if len(sys.argv) > 4 else ["small", "big", "big255"]
    FEAT = os.path.join(CACHE, "featall_train_K30")
    UDIR = os.path.join(CACHE, "union2_train")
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
        xpairs = pd.read_parquet(os.path.join(CACHE, "train_pairs_v3wx.parquet"))
        build_union(clean, X_old, qcy[:, 0], qcy[:, 1], np.load(os.path.join(CACHE, "stage0_p_train.npy")), 30, UDIR,
                    xpairs, true_keys=true_pair_keys(idx, truth), log=log)
        del qcy, xpairs
    ensure_extra_features(clean, UDIR, log)
    del truth, idx
    X, q, c, y = load_union(X_old, UDIR)
    log(f"union: {len(q):,} pairs x {X.shape[1]} features; positives {y.sum():,}")
    rv = np.flatnonzero(np.isin(q, val_q))
    log(f"VALIDATION ceiling on union: {macro_f05_arrays(q[rv], y[rv], y[rv], nt_val):.4f}  "
        f"(recall {y[rv].sum() / nt_val.sum():.4f})")

    perm = np.random.default_rng(SEED).permutation(tr_all)
    fold = {"A": perm[:N_FOLD], "B": perm[N_FOLD:2 * N_FOLD]}
    p1_path = os.path.join(out_dir, "p1.npy")
    if not os.path.exists(p1_path):
        p1 = np.zeros(len(q), np.float32)
        nm = np.zeros(len(q), np.int8)
        for k in ("A", "B"):
            mpath = os.path.join(out_dir, f"stage1_{k}.txt")
            if os.path.exists(mpath):
                import lightgbm as lgb
                b = lgb.Booster(model_file=mpath)
            else:
                tr, es = split_es(fold[k])
                b = model.train_rows(X, y, np.flatnonzero(np.isin(q, tr)), np.flatnonzero(np.isin(q, es)),
                                     UNION_FEATURES, rounds=STAGE1_ROUNDS, params=model.PARAMS_FAST)
                b.save_model(mpath)
            target = np.flatnonzero(~np.isin(q, fold[k]))
            p1[target] += predict_rows(b, X, target)
            nm[target] += 1
            log(f"stage-1 {k}: {b.best_iteration} trees, scored {len(target):,} pairs")
        p1 /= np.maximum(nm, 1)
        np.save(p1_path, p1)
    p1 = np.load(p1_path)
    sweep(q[rv], p1[rv], y[rv], nt_val, "VALIDATION union2 stage-1")

    sib_path = os.path.join(out_dir, "sib.npy")
    if not os.path.exists(sib_path):
        np.save(sib_path, sibling_features(clean, q, c, p1))
    del clean
    kidx = np.flatnonzero(p1 >= P1_MIN)
    SBk = np.load(sib_path, mmap_mode="r")[kidx]
    S2k = stage2_features(q, c, p1)[kidx]
    qk, yk = q[kidx], y[kidx]
    log(f"stage-2 rows kept (p1 >= {P1_MIN}): {len(kidx):,} of {len(q):,}; positives kept "
        f"{yk.sum():,} of {y.sum():,}")
    XS = SubStack(X, kidx, S2k, SBk)
    names = UNION_FEATURES + STAGE2_FEATURES + SIB_FEATURES
    kv = np.flatnonzero(np.isin(qk, val_q))
    qv, cv, yv = q[rv], c[rv], y[rv]
    pos_in_rv = pd.Index(rv).get_indexer(kidx[kv])

    small_tr = np.concatenate([split_es(fold[k])[0][: N_FOLD // 2] for k in ("A", "B")])
    small_es = np.concatenate([split_es(fold[k])[1] for k in ("A", "B")])
    big_es = perm[: len(perm) // 20]
    big_tr = perm[len(perm) // 20:]
    for name in variants:
        tr, es = (small_tr, small_es) if name == "small" else (big_tr, big_es)
        params = dict(model.PARAMS, num_leaves=255) if name == "big255" else model.PARAMS
        mpath = os.path.join(out_dir, f"stage2_{name}.txt")
        if os.path.exists(mpath):
            import lightgbm as lgb
            b2 = lgb.Booster(model_file=mpath)
        else:
            r_tr, r_es = np.flatnonzero(np.isin(qk, tr)), np.flatnonzero(np.isin(qk, es))
            log(f"stage-2 {name}: training on {len(r_tr):,} rows ({len(tr):,} S1s)")
            b2 = model.train_rows(XS, yk, r_tr, r_es, names, rounds=3000, params=params)
            b2.save_model(mpath)
        log(f"stage-2 {name}: {b2.best_iteration} trees")
        pv = np.zeros(len(rv), np.float32)
        pv[pos_in_rv] = predict_rows(b2, XS, kv)
        report(name, qv, cv, pv, yv, val_q, nt_val, CACHE, TAG)
        pd.DataFrame({"q": qv, "c": cv, "p": pv, "y": yv}).to_parquet(os.path.join(out_dir, f"val_pred_{name}.parquet"))
        imp = pd.Series(b2.feature_importance("gain"), index=names).sort_values(ascending=False)
        print("top features:\n", (imp / imp.sum()).round(3).head(10).to_string(), flush=True)
