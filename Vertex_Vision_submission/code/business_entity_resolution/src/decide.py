"""Turning pair probabilities into match lists.

threshold_decision: keep every pair with p >= t (simple, pair by pair).

expected_f_decision: per S1, choose how many of its top candidates to keep so that the
*expected* F0.5 is highest. With candidates sorted by p (p_1 >= p_2 >= ...):
    keep top j:   E[F] ~ 1.25 * (p_1 + ... + p_j) / (j + 0.25 * mu)
    keep nothing: E[F] ~ P(no true match at all) ~ gamma * prod(1 - p_i)
where mu = alpha * (p_1 + ... + p_n) estimates how many true matches the S1 has
(alpha > 1 allows for matches blocking never found). This follows the metric's own
formula F0.5 = 1.25 TP / (#predicted + 0.25 #true): an S1 with one decent candidate
gets it (a lone 0.6 is worth ~0.7 expected, an empty list scores 0), while a
likely singleton stays empty. alpha and gamma are tuned on validation.
"""
import numpy as np


def threshold_decision(q, p, t):
    return p >= t


def expected_f_decision(q, p, alpha=1.0, gamma=1.0, floor=0.02):
    """q: S1 index per pair, p: match probability per pair. Returns bool keep per pair.
    Pairs with p < floor are never kept (they only add noise to the argmax)."""
    n = len(p)
    order = np.lexsort((-p, q))
    qs, ps = q[order], p[order].astype(np.float64)
    start = np.r_[True, qs[1:] != qs[:-1]]
    first = np.flatnonzero(start)
    gid = np.cumsum(start) - 1
    j = np.arange(n) - first[gid] + 1                         # 1-based position in group
    cum = np.cumsum(ps)
    base = np.r_[0.0, cum[first[1:] - 1]] if len(first) > 1 else np.zeros(1)
    cum_in = cum - base[gid]                                  # cumulative p within group
    total = np.add.reduceat(ps, first)
    mu = alpha * total[gid]
    ef = 1.25 * cum_in / (j + 0.25 * mu)
    ef[ps < floor] = -1.0
    log_none = np.add.reduceat(np.log1p(-np.minimum(ps, 1 - 1e-6)), first)
    e0 = gamma * np.exp(log_none)
    gmax = np.maximum.reduceat(ef, first)
    # best j = first position reaching the group max
    is_max = ef >= gmax[gid] - 1e-12
    best_pos = np.full(len(first), n, dtype=np.int64)
    np.minimum.at(best_pos, gid[is_max], j[is_max])
    use = gmax > e0
    keep_sorted = use[gid] & (j <= best_pos[gid])
    keep = np.empty(n, bool)
    keep[order] = keep_sorted
    return keep
