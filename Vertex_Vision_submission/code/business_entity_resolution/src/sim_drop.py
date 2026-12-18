"""VALIDATION simulation of 'ownerless look-alikes': hide a random share of train S1 entities
(their S2/S3 records stay in the pool with no owner), recompute everything that depends on
the set of S1s (reverse-rank group features, stage-1 scores, competition features), and score
the remaining validation S1s with the round-5 models. Compares with the same S1s scored in
the normal setting. Usage: python sim_drop.py DATA CACHE EXP_DIR DROP_SHARE ALPHA GAMMA"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import model
from data_io import load_ground_truth
from decide import expected_f_decision
from features import group_features
from metrics import macro_f05_arrays
from prepare import prepare
from siblings import sibling_features
from twostage import stage2_features
from union import G0, G1, load_union

PRED_CHUNK = 2_000_000


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


class GfOverride:
    """UnionX rows with the group-feature columns replaced by recomputed values."""
    def __init__(self, X, rows, gf):
        self.X, self.rows, self.gf = X, rows, gf

    def __getitem__(self, r):
        out = self.X[self.rows[r]]
        out[:, G0:G1] = self.gf[r]
        return out


class Sub:
    def __init__(self, base, idx, *extra):
        self.base, self.idx, self.extra = base, idx, extra

    def __getitem__(self, r):
        return np.hstack([self.base[self.idx[r]]] + [e[r] for e in self.extra])


def predict(b, X, n):
    out = np.empty(n, np.float32)
    for s in range(0, n, PRED_CHUNK):
        out[s:s + PRED_CHUNK] = model.predict(b, X[np.arange(s, min(s + PRED_CHUNK, n))])
    return out


def decide(q, c, p, a, g):
    keep = expected_f_decision(q, p, a, g)
    cmax = np.zeros(int(c.max()) + 1, np.float32)
    np.maximum.at(cmax, c, p)
    return keep & (p >= cmax[c])


if __name__ == "__main__":
    DATA, CACHE, EXP = sys.argv[1:4]
    DROP, A, G = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_ids = split.entity_id[split.is_val].values
    val_q = idx.get_indexer(val_ids)
    nt_all = pd.Series([len(truth[x]) for x in val_ids], index=val_q)
    del truth
    X, q, c, y = load_union(np.load(f"{CACHE}/featall_train_K30/all_X.npy", mmap_mode="r"), f"{CACHE}/union2_train")
    all_s1 = np.unique(q)
    dropped = np.random.default_rng(7).choice(all_s1, int(DROP * len(all_s1)), replace=False)
    rows = np.flatnonzero(~np.isin(q, dropped))
    qk, ck, yk = q[rows], c[rows], y[rows]
    eval_q = np.setdiff1d(val_q, dropped)
    nt = nt_all.loc[eval_q]
    log(f"hid {len(dropped):,} of {len(all_s1):,} S1s; {len(rows):,} pairs remain; evaluating {len(eval_q):,} validation S1s")

    # baseline: the same validation S1s in the normal setting
    vp = pd.read_parquet(os.path.join(EXP, "val_pred_big.parquet"))
    vp = vp[np.isin(vp.q.values, eval_q)]
    base = macro_f05_arrays(vp.q.values, decide(vp.q.values, vp.c.values, vp.p.values, A, G), vp.y.values, nt)
    log(f"VALIDATION normal setting (same S1s): {base:.4f}")

    gfile = np.load(f"{CACHE}/union2_train/gf.npy", mmap_mode="r")
    bs = np.asarray(gfile[rows, 0])
    br = np.asarray(gfile[rows, 1])
    gf = group_features(pd.DataFrame({"q": qk, "c": ck, "bscore": bs, "brank": br}))
    del bs, br
    log("group features recomputed without the hidden S1s")
    XG = GfOverride(X, rows, gf)
    p1 = np.zeros(len(rows), np.float32)
    for k in ("A", "B"):
        b = lgb.Booster(model_file=os.path.join(EXP, f"stage1_{k}.txt"))
        p1 += predict(b, XG, len(rows)) / 2
        log(f"stage-1 {k} rescored")
    kidx = np.flatnonzero(p1 >= 1e-3)
    S2 = stage2_features(qk[kidx], ck[kidx], p1[kidx])
    vk = np.flatnonzero(np.isin(qk[kidx], eval_q))
    SB = sibling_features(clean, qk[kidx][vk], ck[kidx][vk], p1[kidx][vk])
    log("competition + sibling features ready")
    b2 = lgb.Booster(model_file=os.path.join(EXP, "stage2_big.txt"))
    pv = model.predict(b2, np.hstack([XG[kidx[vk]], S2[vk], SB]))
    qv, cv, yv = qk[kidx][vk], ck[kidx][vk], yk[kidx][vk]
    sim = macro_f05_arrays(qv, decide(qv, cv, pv, A, G), yv, nt)
    log(f"VALIDATION with {DROP:.0%} of S1s hidden: {sim:.4f}  (normal {base:.4f})")
    pd.DataFrame({"q": qv, "c": cv, "p": pv, "y": yv}).to_parquet(os.path.join(EXP, f"val_pred_drop{int(DROP * 100)}.parquet"))
