"""Pair features for the matching model.

Two kinds:
1. String features per (S1, candidate) pair (rapidfuzz, token overlap, numbers),
   computed in parallel worker processes.
2. Group features from the blocking scores: how this candidate ranks for the
   S1 ("forward") and how this S1 ranks among all S1s that picked this candidate
   ("reverse"). Reverse rank matters because in train every S2/S3 record belongs
   to at most one S1, so the best-scoring S1 for a record is usually the owner.

Country is deliberately NOT a feature: the model must behave the same for an
unseen country label (France).
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

PAIR_CHUNK = 200_000

STRING_FEATURES = [
    "n_ratio", "n_tsort", "n_tset", "n_partial", "n_jw", "n_full_ratio", "n_glued_ratio",
    "n_jacc", "n_first_eq", "n_q_len", "n_c_len", "n_c_indic",
    "k_ratio", "k_tset", "k_jacc",
    "a_ratio", "a_tset", "a_partial", "a_jacc", "a_c_empty", "a_c_len",
    "d_jacc", "d_first_eq", "d_shared", "d_q_in_c", "d_c_in_q", "d_glued_eq", "d_c_empty",
    "d_ratio", "d_first_ratio", "d_first_affix",
]


def _jacc(a, b):
    if not a or not b:
        return -1.0          # "unknown" differs from "no overlap"
    return len(a & b) / len(a | b)


def _affix(a, b):
    """1 if one number is a prefix/suffix of the other (noise drops digits: 1660 vs 166)."""
    if a == b:
        return 2.0
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return float(long_.startswith(short) or long_.endswith(short))


def _pair_row(qn, qc, qa, qd, qk, cn, cc, ca, cd, ck, c_indic):
    qct, cct = set(qc.split()), set(cc.split())
    qat, cat = set(qa.split()), set(ca.split())
    qdl, cdl = qd.split(), cd.split()
    qds, cds = set(qdl), set(cdl)
    shared = len(qds & cds)
    both_d = bool(qdl and cdl)
    return (
        fuzz.ratio(qc, cc), fuzz.token_sort_ratio(qc, cc), fuzz.token_set_ratio(qc, cc),
        fuzz.partial_ratio(qc, cc), JaroWinkler.normalized_similarity(qc, cc),
        fuzz.ratio(qn, cn), fuzz.ratio(qc.replace(" ", ""), cc.replace(" ", "")),
        _jacc(qct, cct), float(qc.split(" ", 1)[0] == cc.split(" ", 1)[0]),
        len(qc), len(cc), float(bool(c_indic)),
        # phonetic keys: compare a transliterated name with its Latin form
        fuzz.ratio(qk, ck), fuzz.token_set_ratio(qk, ck), _jacc(set(qk.split()), set(ck.split())),
        fuzz.ratio(qa, ca) if ca else -1.0, fuzz.token_set_ratio(qa, ca) if ca else -1.0,
        fuzz.partial_ratio(qa, ca) if ca else -1.0, _jacc(qat, cat), float(not ca), len(ca),
        _jacc(qds, cds), float(qdl[0] == cdl[0]) if both_d else -1.0,
        shared, shared / len(qds) if qds else -1.0, shared / len(cds) if cds else -1.0,
        float("".join(qdl) == "".join(cdl)) if both_d else -1.0, float(not cdl),
        # fuzzy numbers: noise changes/drops single digits (13 vs 33, 297 vs 97)
        fuzz.ratio(qd, cd) if both_d else -1.0,
        fuzz.ratio(qdl[0], cdl[0]) if both_d else -1.0,
        _affix(qdl[0], cdl[0]) if both_d else -1.0,
    )


def _chunk_features(args):
    return np.array([_pair_row(*r) for r in zip(*args)], dtype=np.float32).reshape(-1, len(STRING_FEATURES))


def string_features(clean, q, c, workers=None):
    """q, c: positional index arrays into `clean`. Returns float32 array (n_pairs, n_features)."""
    cols = ["name", "core", "addr", "nums", "key"]

    def jobs():
        for s in range(0, len(q), PAIR_CHUNK):
            qs, cs = q[s:s + PAIR_CHUNK], c[s:s + PAIR_CHUNK]
            yield tuple(clean[col].iloc[qs].tolist() for col in cols) +                 tuple(clean[col].iloc[cs].tolist() for col in cols) + (clean.indic.iloc[cs].tolist(),)

    with Pool(workers or max(1, os.cpu_count() - 2)) as pool:
        parts = list(pool.imap(_chunk_features, jobs()))
    return np.vstack(parts) if parts else np.zeros((0, len(STRING_FEATURES)), np.float32)


RARITY_FEATURES = ["q_name_s1_count", "q_name_pool_count", "c_name_s1_count", "c_name_pool_count"]


def name_rarity(clean, hidden_s1=None):
    """Per record: how many S1 records and how many S2/S3 records in the same country
    share its exact core name. An exact-name match is strong evidence only if the name
    is rare ("lower enterprise" vs a common "city pharmacy"). Returns float32 (n_records, 2).
    hidden_s1: optional S1 row indices to leave out of the S1 counts (training-time
    simulation of S1 records that are absent, as in the test file)."""
    key = pd.Series(clean.country.to_numpy(dtype=object, na_value="")) + "|" + clean.core.to_numpy(dtype=object, na_value="")
    codes, uniq = pd.factorize(key)
    is_s1 = clean.src.to_numpy() == 1
    if hidden_s1 is not None:
        is_s1 = is_s1.copy()
        is_s1[hidden_s1] = False
    n_s1 = np.bincount(codes[is_s1], minlength=len(uniq))
    n_pool = np.bincount(codes[~is_s1], minlength=len(uniq))
    return np.stack([n_s1[codes], n_pool[codes]], axis=1).astype(np.float32)


GROUP_FEATURES = ["bscore", "brank", "b_rel_q", "q_ncand", "c_rank", "b_rel_c", "c_nq", "c_gap"]


def _group_stats(key, score):
    """For each row: rank of its score within its key-group (1 = highest), group size,
    group max, and group runner-up score (0 if none). Pure numpy sort: pandas groupby
    on ~1e8 rows makes several full copies and exhausts RAM."""
    order = np.lexsort((-score, key))                 # by key, then score descending
    k = key[order]
    start = np.r_[True, k[1:] != k[:-1]]
    gid = np.cumsum(start) - 1
    first = np.flatnonzero(start)
    size = np.diff(np.r_[first, len(k)])
    pos_in_group = np.arange(len(k)) - first[gid]
    s_sorted = score[order]
    gmax = s_sorted[first]
    second = np.where(size > 1, s_sorted[np.minimum(first + 1, len(k) - 1)], 0).astype(np.float32)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    del order, k, start, s_sorted
    g = gid[inv]
    return (pos_in_group[inv] + 1).astype(np.float32), size[g].astype(np.float32), gmax[g], second[g]


def group_features(pairs):
    """Blocking-score features within each S1 (forward) and each candidate (reverse).
    `pairs` must contain ALL pairs of the split (all S1s), so reverse ranks see every competitor.
    Returns a float32 array (n_pairs, len(GROUP_FEATURES))."""
    s = pairs.bscore.to_numpy(np.float32)
    out = np.empty((len(s), len(GROUP_FEATURES)), np.float32)
    out[:, 0] = s
    out[:, 1] = pairs.brank.to_numpy()
    _, qsize, qmax, _ = _group_stats(pairs.q.to_numpy(), s)
    out[:, 2] = s / qmax                  # 1.0 = best candidate of this S1
    out[:, 3] = qsize
    crank, csize, cmax, c2 = _group_stats(pairs.c.to_numpy(), s)
    out[:, 4] = crank                     # 1 = this S1 is the best S1 for the candidate
    out[:, 5] = s / cmax
    out[:, 6] = csize                     # how many S1s picked this candidate
    out[:, 7] = np.where(crank == 1, s - c2, s - cmax)   # margin over the runner-up S1
    return out
