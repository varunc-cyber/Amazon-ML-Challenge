"""Training in a world with absent S1 records ("hidden world").

On test, about 40% of S2/S3 records are claimed by no S1 (stage-1 score >= 0.5 from any S1),
against about 29% on train: the test S1 file lacks the S1 records of many businesses whose
S2/S3 records are present. A look-alike record then has no S1 of its own competing for it,
which the models never saw in training (false merges double in that situation on validation).

To train for that, a random share of train S1 entities is hidden: their candidate pairs are
dropped (their S2/S3 records stay in the pool, ownerless), and every feature that depends on
the set of S1s is recomputed: reverse-rank group features and the S1 name-rarity counts.
Stage-2 competition features are recomputed downstream from the new stage-1 scores.
Nothing depends on the country label.
"""
import numpy as np
import pandas as pd

from features import group_features, name_rarity
from union import G0, G1

R0 = 39                                   # rarity columns 39..42 inside the 44-column layout
HIDE_SEED = 11


def hidden_s1_set(all_s1, share, seed=HIDE_SEED):
    return np.sort(np.random.default_rng(seed).choice(all_s1, int(share * len(all_s1)), replace=False))


class HiddenWorldX:
    """Rows of the union matrix restricted to non-hidden S1s, with group and rarity columns
    recomputed. Row r of this view is union pair rows[r]."""

    def __init__(self, X, union_dir, clean, q, c, hidden):
        self.X = X
        self.rows = np.flatnonzero(~np.isin(q, hidden))
        gfile = np.load(f"{union_dir}/gf.npy", mmap_mode="r")
        qk, ck = q[self.rows], c[self.rows]
        self.gf = group_features(pd.DataFrame({"q": qk, "c": ck, "bscore": np.asarray(gfile[self.rows, 0]),
                                               "brank": np.asarray(gfile[self.rows, 1])}))
        rar = name_rarity(clean, hidden)
        self.rar = np.hstack([rar[qk], rar[ck]])
        self.shape = (len(self.rows), X.shape[1])

    def __getitem__(self, r):
        out = self.X[self.rows[r]]
        out[:, G0:G1] = self.gf[r]
        out[:, R0:R0 + 4] = self.rar[r]
        return out
