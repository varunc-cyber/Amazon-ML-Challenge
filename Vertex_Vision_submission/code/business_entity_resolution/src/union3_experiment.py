"""VALIDATION experiment for round 6: stages 1-2 trained in the hidden world (hidden_world.py),
on the round-5 candidate set (union2_train).

Reports, on the validation S1s that are not hidden:
  (a) new models in the hidden world      -> best proxy for test (ownerless records present)
  (b) round-5 models in the same hidden world
  (c) new models in the normal world      -> check nothing breaks when all S1s are present
Usage: python union3_experiment.py DATA CACHE TAG HIDE_SHARE
All printed scores are VALIDATION estimates."""
import itertools
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import model
from data_io import load_ground_truth
from decide import expected_f_decision
from experiment import sweep
from hidden_world import HiddenWorldX, hidden_s1_set
from metrics import macro_f05_arrays
from prepare import prepare
from siblings import SIB_FEATURES, sibling_features
from twostage import STAGE2_FEATURES, stage2_features
from union import UNION_FEATURES, load_union

SEED = 42
N_FOLD = 400_000
STAGE1_ROUNDS = 1500
P1_MIN = 1e-3
PRED_CHUNK = 2_000_000


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


def split_es(qs):
    return qs[len(qs) // 10:], qs[: len(qs) // 10]


def predict_all(b, X, n):
    out = np.empty(n, np.float32)
    for s in range(0, n, PRED_CHUNK):
        out[s:s + PRED_CHUNK] = model.predict(b, X[np.arange(s, min(s + PRED_CHUNK, n))])
    return out


def predict_rows(b, X, rows):
    return np.concatenate([model.predict(b, X[rows[s:s + PRED_CHUNK]]) for s in range(0, len(rows), PRED_CHUNK)]) \
        if len(rows) else np.zeros(0, np.float32)


class Sub:
    def __init__(self, X, kidx, *extra):
        self.X, self.kidx, self.extra = X, kidx, extra

    def __getitem__(self, r):
        return np.hstack([self.X[self.kidx[r]]] + [np.asarray(e[r]) for e in self.extra])


def decide(q, c, p, a, g):
    keep = expected_f_decision(q, p, a, g)
    cmax = np.zeros(int(c.max()) + 1, np.float32)
    np.maximum.at(cmax, c, p)
    return keep & (p >= cmax[c])


def report(name, qv, cv, pv, yv, eval_q, nt, cache, tag):
    best = sweep(qv, pv, yv, nt, f"VALIDATION {name} (threshold)")
    half = np.random.default_rng(0).random(len(eval_q)) < 0.5
    H = {"tune": eval_q[half], "report": eval_q[~half]}
    M = {k: np.isin(qv, v) for k, v in H.items()}
    score = lambda part, a, g: macro_f05_arrays(qv[M[part]], decide(qv[M[part]], cv[M[part]], pv[M[part]], a, g),
                                                yv[M[part]], nt.loc[H[part]])
    grid = {(a, g): score("tune", a, g) for a, g in itertools.product([0.8, 0.9, 1.0, 1.1], [1.0, 1.5, 2.0])}
    a, g = max(grid, key=grid.get)
    rep = score("report", a, g)
    full = macro_f05_arrays(qv, decide(qv, cv, pv, a, g), yv, nt)
    at_r5 = macro_f05_arrays(qv, decide(qv, cv, pv, 0.9, 1.0), yv, nt)
    log(f"VALIDATION {name} expected-F alpha={a} gamma={g}: tune {grid[(a, g)]:.4f} report-half {rep:.4f} "
        f"all {full:.4f} (at round-5 alpha=0.9 gamma=1.0: {at_r5:.4f})")
    with open(os.path.join(cache, "results.tsv"), "a") as f:
        f.write(f"{tag}_{name}\thidden-world training\tthr={best[0]:.4f}@{best[1]}\t"
                f"expF(a={a},g={g}) report={rep:.4f} all={full:.4f}\n")


def stage2_on(X, q, c, y, p1, clean, sib_rows_mask, b2):
    """Score stage 2 for pairs with p1 >= P1_MIN whose S1 is selected by sib_rows_mask(q)."""
    kidx = np.flatnonzero(p1 >= P1_MIN)
    S2 = stage2_features(q[kidx], c[kidx], p1[kidx])
    v = np.flatnonzero(sib_rows_mask(q[kidx]))
    SB = sibling_features(clean, q[kidx][v], c[kidx][v], p1[kidx][v])
    pv = predict_rows(b2, Sub(X, kidx[v], S2[v], SB), np.arange(len(v)))
    return q[kidx][v], c[kidx][v], y[kidx][v], pv


if __name__ == "__main__":
    DATA, CACHE, TAG, HIDE = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    HSEED = int(sys.argv[5]) if len(sys.argv) > 5 else 11
    out_dir = os.path.join(CACHE, f"exp_{TAG}")
    os.makedirs(out_dir, exist_ok=True)
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_ids = split.entity_id[split.is_val].values
    val_q = idx.get_indexer(val_ids)
    tr_all = idx.get_indexer(split.entity_id[~split.is_val].values)
    nt_all = pd.Series([len(truth[x]) for x in val_ids], index=val_q)
    del truth, idx
    X, q, c, y = load_union(np.load(f"{CACHE}/featall_train_K30/all_X.npy", mmap_mode="r"), f"{CACHE}/union2_train")
    hidden = hidden_s1_set(np.unique(q), HIDE, HSEED)
    eval_q = np.setdiff1d(val_q, hidden)
    nt = nt_all.loc[eval_q]
    XH = HiddenWorldX(X, f"{CACHE}/union2_train", clean, q, c, hidden)
    rows = XH.rows
    qh, ch, yh = q[rows], c[rows], y[rows]
    log(f"hidden world: {len(hidden):,} S1s hidden; {len(rows):,} of {len(q):,} pairs; "
        f"evaluating {len(eval_q):,} validation S1s")

    # stage 1 in the hidden world
    trh = np.setdiff1d(tr_all, hidden)
    perm = np.random.default_rng(SEED).permutation(trh)
    fold = {"A": perm[:N_FOLD], "B": perm[N_FOLD:2 * N_FOLD]}
    p1_path = os.path.join(out_dir, "p1_hidden.npy")
    if not os.path.exists(p1_path):
        p1 = np.zeros(len(rows), np.float32)
        nm = np.zeros(len(rows), np.int8)
        for k in ("A", "B"):
            mpath = os.path.join(out_dir, f"stage1_{k}.txt")
            if os.path.exists(mpath):
                b = lgb.Booster(model_file=mpath)
            else:
                tr, es = split_es(fold[k])
                b = model.train_rows(XH, yh, np.flatnonzero(np.isin(qh, tr)), np.flatnonzero(np.isin(qh, es)),
                                     UNION_FEATURES, rounds=STAGE1_ROUNDS, params=model.PARAMS_FAST)
                b.save_model(mpath)
            target = np.flatnonzero(~np.isin(qh, fold[k]))
            p1[target] += predict_rows(b, XH, target)
            nm[target] += 1
            log(f"stage-1 {k}: {b.best_iteration} trees, scored {len(target):,} pairs")
        p1 /= np.maximum(nm, 1)
        np.save(p1_path, p1)
    p1 = np.load(p1_path)
    rv = np.flatnonzero(np.isin(qh, eval_q))
    sweep(qh[rv], p1[rv], yh[rv], nt, "VALIDATION hidden world, new stage-1")

    # stage 2 in the hidden world, trained on all non-hidden training S1s
    kidx = np.flatnonzero(p1 >= P1_MIN)
    sib_path = os.path.join(out_dir, "sib_hidden.npy")
    if not os.path.exists(sib_path):
        np.save(sib_path, sibling_features(clean, qh[kidx], ch[kidx], p1[kidx]))
    SBk = np.load(sib_path)
    S2k = stage2_features(qh[kidx], ch[kidx], p1[kidx])
    qk, yk = qh[kidx], yh[kidx]
    XS = Sub(XH, kidx, S2k, SBk)
    names = UNION_FEATURES + STAGE2_FEATURES + SIB_FEATURES
    mpath = os.path.join(out_dir, "stage2.txt")
    if os.path.exists(mpath):
        b2 = lgb.Booster(model_file=mpath)
    else:
        es_s1, tr_s1 = perm[: len(perm) // 20], perm[len(perm) // 20:]
        r_tr, r_es = np.flatnonzero(np.isin(qk, tr_s1)), np.flatnonzero(np.isin(qk, es_s1))
        log(f"stage-2: training on {len(r_tr):,} rows")
        b2 = model.train_rows(XS, yk, r_tr, r_es, names, rounds=5000, params=model.PARAMS)
        b2.save_model(mpath)
    log(f"stage-2: {b2.best_iteration} trees")
    kv = np.flatnonzero(np.isin(qk, eval_q))
    pv = predict_rows(b2, XS, kv)
    qv, cv, yv = qk[kv], ch[kidx][kv], yk[kv]
    report("A_new_hidden", qv, cv, pv, yv, eval_q, nt, CACHE, TAG)
    pd.DataFrame({"q": qv, "c": cv, "p": pv, "y": yv}).to_parquet(os.path.join(out_dir, "val_pred_hidden.parquet"))
    del XS, S2k, SBk

    # (b) round-5 models in the same hidden world
    r5 = os.path.join(CACHE, "exp_r5_union2")
    if HSEED == 11:
        p1o = np.zeros(len(rows), np.float32)
        for k in ("A", "B"):
            p1o += predict_all(lgb.Booster(model_file=os.path.join(r5, f"stage1_{k}.txt")), XH, len(rows)) / 2
        qv, cv, yv, pv = stage2_on(XH, qh, ch, yh, p1o, clean, lambda qq: np.isin(qq, eval_q),
                                   lgb.Booster(model_file=os.path.join(r5, "stage2_big.txt")))
        report("B_round5_hidden", qv, cv, pv, yv, eval_q, nt, CACHE, TAG)
        del p1o
    else:
        # extra cascade: also score it in the reference hidden world (share 0.17, seed 11) so it
        # can be averaged with the other cascades on identical validation S1s (ens_eval3.py)
        ref_hidden = hidden_s1_set(np.unique(q), 0.17, 11)
        XR = HiddenWorldX(X, f"{CACHE}/union2_train", clean, q, c, ref_hidden)
        qr, cr, yr = q[XR.rows], c[XR.rows], y[XR.rows]
        b1r = [lgb.Booster(model_file=os.path.join(out_dir, f"stage1_{k}.txt")) for k in ("A", "B")]
        p1r = (predict_all(b1r[0], XR, len(qr)) + predict_all(b1r[1], XR, len(qr))) / 2
        ref_eval = np.setdiff1d(val_q, ref_hidden)
        qv, cv, yv, pv = stage2_on(XR, qr, cr, yr, p1r, clean, lambda qq: np.isin(qq, ref_eval), b2)
        pd.DataFrame({"q": qv, "c": cv, "p": pv, "y": yv}).to_parquet(os.path.join(out_dir, "val_pred_ref_hidden.parquet"))
        log("scored in the reference hidden world")
        del XR, p1r

    # (c) new models in the normal world (all S1s present, original group/rarity features)
    b1 = {k: lgb.Booster(model_file=os.path.join(out_dir, f"stage1_{k}.txt")) for k in ("A", "B")}
    p1n = (predict_all(b1["A"], X, len(q)) + predict_all(b1["B"], X, len(q))) / 2
    qv, cv, yv, pv = stage2_on(X, q, c, y, p1n, clean, lambda qq: np.isin(qq, val_q), b2)
    report("C_new_normal", qv, cv, pv, yv, eval_q, nt, CACHE, TAG)
    pd.DataFrame({"q": qv, "c": cv, "p": pv, "y": yv}).to_parquet(os.path.join(out_dir, "val_pred_normal.parquet"))
    vp5 = pd.read_parquet(os.path.join(r5, "val_pred_big.parquet"))
    vp5 = vp5[np.isin(vp5.q.values, eval_q)]
    f5 = macro_f05_arrays(vp5.q.values, decide(vp5.q.values, vp5.c.values, vp5.p.values, 0.9, 1.0), vp5.y.values, nt)
    log(f"VALIDATION round-5 models, normal world, same S1s (alpha=0.9 gamma=1.0): {f5:.4f}")
