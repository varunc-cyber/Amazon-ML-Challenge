"""Two-stage matching.

Stage 1: LightGBM on pair features gives p1 = P(match) for every candidate pair.
Stage 2: features that compare p1 across competitors, then a second LightGBM.
  - within the S1:        rank of p1, p1 / best p1, best and runner-up p1, #candidates with p1 > 0.5
  - within the candidate: rank of p1 among all S1s that have this candidate, best p1 from any
                          OTHER S1, margin over it, #S1s with p1 > 0.5 for it
Why: every S2/S3 record belongs to at most one S1, and a S1 usually has several matches.
The blocking-score version of these ideas (c_gap) was already the strongest feature;
with model scores instead of blocking scores the competition signal is much sharper.

To train stage 2 honestly, p1 on training entities must be out-of-fold: two stage-1
models (fold A, fold B) each score the other fold; all other pairs (validation, test)
get the average of both models, which is exactly what happens at test time.
"""
import numpy as np

from features import _group_stats

STAGE2_FEATURES = ["p1", "p1_q_rank", "p1_rel_q", "p1_q_max", "p1_q_second", "p1_q_n50",
                   "p1_c_rank", "p1_c_other_best", "p1_c_margin", "p1_c_n50"]


def stage2_features(q, c, p1):
    p1 = p1.astype(np.float32)
    out = np.empty((len(p1), len(STAGE2_FEATURES)), np.float32)
    out[:, 0] = p1
    qrank, _, qmax, q2 = _group_stats(q, p1)
    out[:, 1] = qrank
    out[:, 2] = p1 / np.maximum(qmax, 1e-6)
    out[:, 3] = qmax
    out[:, 4] = q2
    hi = (p1 > 0.5).astype(np.float32)
    qinv = np.unique(q, return_inverse=True)[1]
    out[:, 5] = np.bincount(qinv, weights=hi)[qinv]
    crank, _, cmax, c2 = _group_stats(c, p1)
    other_best = np.where(crank == 1, c2, cmax)      # best p1 any other S1 gives this candidate
    out[:, 6] = crank
    out[:, 7] = other_best
    out[:, 8] = p1 - other_best
    cinv = np.unique(c, return_inverse=True)[1]
    out[:, 9] = np.bincount(cinv, weights=hi)[cinv]
    return out
