"""(Round-4 version, kept so union_experiment.py reproduces its validation numbers; the
pipeline uses union.py.)
Candidate set = blocking top-K  ∪  two-hop expansion (expand.py), with features.

Old pairs keep their cached string/rarity features (featurize_all.py); only the group
features are recomputed, because adding candidates changes ranks and competitors.
Expansion pairs get fresh string features, blocking score 0 and rank K + i, plus two
extra columns: is_exp (1 for expansion pairs) and exp_hits (how many seed/key links).
UnionX serves rows of the combined matrix on demand, so no 10+ GB copy is written.
"""
import os

import numpy as np
import pandas as pd

from expand import expansion_pairs
from experiment import FEATURE_NAMES, SHIFT
from features import group_features, name_rarity, string_features

G0, G1 = 31, 39                      # group-feature columns inside the 44-column layout
UNION_FEATURES = FEATURE_NAMES + ["is_exp", "exp_hits"]


def build_union(clean, X_old, q, c, p1, K, out_dir, true_keys=None, log=print):
    """Writes out_dir/{qcy.npy, gf.npy, newX.npy, extra.npy}. Returns nothing."""
    os.makedirs(out_dir, exist_ok=True)
    E = expansion_pairs(clean, q, c, p1, log=log)
    n_old, n_new = len(q), len(E)
    qu = np.r_[q, E.q.values].astype(np.int32)
    cu = np.r_[c, E.c.values].astype(np.int32)
    bs = np.r_[np.asarray(X_old[:, G0]), np.zeros(n_new, np.float32)]       # col G0 = bscore
    br = np.r_[np.asarray(X_old[:, G0 + 1]), K + E.groupby("q").cumcount().values].astype(np.float32)
    gf = group_features(pd.DataFrame({"q": qu, "c": cu, "bscore": bs, "brank": br}))
    np.save(os.path.join(out_dir, "gf.npy"), gf)
    log(f"  union: {n_old:,} + {n_new:,} pairs; group features recomputed")
    Xs = string_features(clean, E.q.values, E.c.values)
    rar = name_rarity(clean)
    src = clean.src.values[E.c.values].astype(np.float32)[:, None]
    newX = np.hstack([Xs, gf[n_old:], rar[E.q.values], rar[E.c.values], src]).astype(np.float32)
    np.save(os.path.join(out_dir, "newX.npy"), newX)
    extra = np.zeros((n_old + n_new, 2), np.float32)
    extra[n_old:, 0] = 1
    extra[n_old:, 1] = E.hits.values
    np.save(os.path.join(out_dir, "extra.npy"), extra)
    y = np.zeros(n_old + n_new, bool) if true_keys is None else \
        np.isin(qu.astype(np.int64) * SHIFT + cu, true_keys)
    np.save(os.path.join(out_dir, "qcy.npy"), np.stack([qu, cu, y], axis=1).astype(np.int32))
    log(f"  union written to {out_dir}")


class UnionX:
    """Row-indexable view: X[rows] -> float32 (len(rows), len(UNION_FEATURES))."""

    def __init__(self, X_old, out_dir):
        self.X_old = X_old
        self.n_old = X_old.shape[0]
        self.gf = np.load(os.path.join(out_dir, "gf.npy"))
        self.newX = np.load(os.path.join(out_dir, "newX.npy"), mmap_mode="r")
        self.extra = np.load(os.path.join(out_dir, "extra.npy"))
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
        out[:, 44:] = self.extra[rows]
        return out


def load_union(X_old, out_dir):
    qcy = np.load(os.path.join(out_dir, "qcy.npy"))
    return UnionX(X_old, out_dir), qcy[:, 0], qcy[:, 1], qcy[:, 2].astype(bool)
