"""Candidate set = blocking top-K  ∪  two-hop expansion (expand.py)  ∪  combined-token
blocking pass (house number × name key, street word × name key; blocking.py types "xw").

Old pairs keep their cached string/rarity features (featurize_all.py); only the group
features are recomputed, because adding candidates changes ranks and competitors.
New pairs (expansion or combined-token pass) get fresh string features, blocking score 0
and rank K + i, plus extra columns:
  is_exp   1 for expansion pairs          exp_hits  how many seed/key links
  is_x     1 for pairs found only by the combined-token pass
  xscore   combined-token cosine of the pair (0 if that pass did not return it)
  xrank    its rank in that pass (X_K if not returned)
UnionX serves rows of the combined matrix on demand, so no 10+ GB copy is written.
"""
import os

import numpy as np
import pandas as pd

from expand import MAX_NEW, expansion_pairs
from extra_features import EXTRA_FEATURES, pair_features, record_tables
from experiment import FEATURE_NAMES, SHIFT
from features import group_features, name_rarity, string_features

G0, G1 = 31, 39                      # group-feature columns inside the 44-column layout
X_K = 10                             # pairs kept per S1 from the combined-token pass
N_EXTRA = 5
UNION_FEATURES = FEATURE_NAMES + ["is_exp", "exp_hits", "is_x", "xscore", "xrank"] + EXTRA_FEATURES


def build_union(clean, X_old, q, c, p1, K, out_dir, xpairs, true_keys=None, log=print):
    """xpairs: DataFrame (q, c, bscore, brank) from the combined-token blocking pass.
    Writes out_dir/{qcy.npy, gf.npy, newX.npy, extra.npy}. Returns nothing."""
    os.makedirs(out_dir, exist_ok=True)
    E = expansion_pairs(clean, q, c, p1, log=log)
    xp = xpairs[xpairs.brank.values < X_K]
    xkey = xp.q.values.astype(np.int64) * SHIFT + xp.c.values
    have = np.r_[q.astype(np.int64) * SHIFT + c, E.q.values.astype(np.int64) * SHIFT + E.c.values]
    xo = xp[~np.isin(xkey, have)]
    del have
    n_old, n_e, n_x = len(q), len(E), len(xo)
    nq = np.r_[E.q.values, xo.q.values].astype(np.int32)
    nc = np.r_[E.c.values, xo.c.values].astype(np.int32)
    qu = np.r_[q, nq].astype(np.int32)
    cu = np.r_[c, nc].astype(np.int32)
    bs = np.r_[np.asarray(X_old[:, G0]), np.zeros(n_e + n_x, np.float32)]       # col G0 = bscore
    br = np.r_[np.asarray(X_old[:, G0 + 1]), K + E.groupby("q").cumcount().values,
               K + MAX_NEW + xo.brank.values].astype(np.float32)
    gf = group_features(pd.DataFrame({"q": qu, "c": cu, "bscore": bs, "brank": br}))
    del bs, br
    np.save(os.path.join(out_dir, "gf.npy"), gf)
    log(f"  union: {n_old:,} blocked + {n_e:,} expansion + {n_x:,} combined-token pairs; group features recomputed")
    Xs = string_features(clean, nq, nc)
    rar = name_rarity(clean)
    src = clean.src.values[nc].astype(np.float32)[:, None]
    newX = np.hstack([Xs, gf[n_old:], rar[nq], rar[nc], src]).astype(np.float32)
    del Xs, gf
    np.save(os.path.join(out_dir, "newX.npy"), newX)
    del newX
    n = n_old + n_e + n_x
    extra = np.zeros((n, 5), np.float32)
    extra[n_old:n_old + n_e, 0] = 1
    extra[n_old:n_old + n_e, 1] = E.hits.values
    extra[n_old + n_e:, 2] = 1
    pos = pd.Index(xkey).get_indexer(qu.astype(np.int64) * SHIFT + cu)
    found = pos >= 0
    extra[:, 3] = np.where(found, xp.bscore.values[np.maximum(pos, 0)], 0)
    extra[:, 4] = np.where(found, xp.brank.values[np.maximum(pos, 0)], X_K)
    np.save(os.path.join(out_dir, "extra.npy"), extra)
    y = np.zeros(n, bool) if true_keys is None else np.isin(qu.astype(np.int64) * SHIFT + cu, true_keys)
    np.save(os.path.join(out_dir, "qcy.npy"), np.stack([qu, cu, y], axis=1).astype(np.int32))
    ensure_extra_features(clean, out_dir, log)
    log(f"  union written to {out_dir}")


def ensure_extra_features(clean, out_dir, log=print):
    """Decoy features (extra_features.py) for every union pair -> out_dir/xf.npy."""
    path = os.path.join(out_dir, "xf.npy")
    if os.path.exists(path):
        return
    qcy = np.load(os.path.join(out_dir, "qcy.npy"))
    xf = pair_features(record_tables(clean), qcy[:, 0], qcy[:, 1])
    np.save(path + ".tmp.npy", xf)
    os.replace(path + ".tmp.npy", path)
    log(f"  decoy features written ({len(xf):,} pairs)")


class UnionX:
    """Row-indexable view: X[rows] -> float32 (len(rows), len(UNION_FEATURES))."""

    def __init__(self, X_old, out_dir):
        self.X_old = X_old
        self.n_old = X_old.shape[0]
        self.gf = np.load(os.path.join(out_dir, "gf.npy"), mmap_mode="r")
        self.newX = np.load(os.path.join(out_dir, "newX.npy"), mmap_mode="r")
        self.extra = np.load(os.path.join(out_dir, "extra.npy"), mmap_mode="r")
        self.xf = np.load(os.path.join(out_dir, "xf.npy"), mmap_mode="r")
        self.shape = (self.n_old + self.newX.shape[0], len(UNION_FEATURES))

    def __getitem__(self, rows):
        rows = np.asarray(rows)
        out = np.empty((len(rows), self.shape[1]), np.float32)
        old = rows < self.n_old
        if old.any():
            r = rows[old]
            block = np.asarray(self.X_old[r])
            block[:, G0:G1] = self.gf[r]
            out[old, :44] = block
        if (~old).any():
            out[~old, :44] = np.asarray(self.newX[rows[~old] - self.n_old])
        out[:, 44:44 + N_EXTRA] = self.extra[rows]
        out[:, 44 + N_EXTRA:] = self.xf[rows]
        return out


def load_union(X_old, out_dir):
    qcy = np.load(os.path.join(out_dir, "qcy.npy"))
    return UnionX(X_old, out_dir), qcy[:, 0], qcy[:, 1], qcy[:, 2].astype(bool)
