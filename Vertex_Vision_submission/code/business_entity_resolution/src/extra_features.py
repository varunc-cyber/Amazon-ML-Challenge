"""Decoy-detection features for every candidate pair (vectorised, no per-pair Python).

Many non-matching candidates are look-alikes of the true business: the same name with a
different legal form ("X SARL" vs "X SAS", "X LLC" vs "X Inc"), the same name plus an
extra word ("X Holding", "X Groupe"), or the same street with a neighbouring house number.
On validation, uncertain pairs whose legal forms conflict are true matches only 0.2-1.3%
of the time, against ~45% otherwise; the core-name features cannot see this because
legal words are removed from the core name.

  lf_q, lf_c        1 if the S1 / candidate name contains a legal-form word
  lf_same           1 if both have legal forms and the sets are equal
  lf_conflict       1 if both have legal forms and the sets share nothing
  core_q_extra      S1 core-name words missing from the candidate core name (count)
  core_c_extra      candidate core-name words missing from the S1 core name
  key_q_extra, key_c_extra   the same on phonetic keys (typo-tolerant)
  d_first_absdiff   log1p(|first house number of S1 - of candidate|), -1 if either missing
All rules are word lists applied to every record; nothing depends on the country label.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from normalize import LEGAL_FORMS

EXTRA_FEATURES = ["lf_q", "lf_c", "lf_same", "lf_conflict", "core_q_extra", "core_c_extra",
                  "key_q_extra", "key_c_extra", "d_first_absdiff"]
CHUNK = 2_000_000


def _token_matrix(texts):
    """Binary record x token CSR matrix (tokens factorised globally)."""
    lens = np.fromiter((len(set(t.split())) for t in texts), np.int64, len(texts))
    toks = [w for t in texts for w in dict.fromkeys(t.split())]
    codes, _ = pd.factorize(pd.Series(toks, dtype=object))
    indptr = np.r_[0, np.cumsum(lens)]
    M = sp.csr_matrix((np.ones(len(codes), np.float32), codes, indptr), shape=(len(texts), codes.max() + 1 if len(codes) else 1))
    return M, lens.astype(np.float32)


def record_tables(clean):
    """Per-record arrays used by pair_features (computed once per split)."""
    name = clean.name.to_numpy(dtype=object, na_value="")
    lf = [frozenset(w for w in s.split() if w in LEGAL_FORMS) for s in name]
    lf_code, lf_uniq = pd.factorize(pd.Series(lf, dtype=object))
    n = len(lf_uniq)
    same = np.zeros((n, n), np.float32)
    conflict = np.zeros((n, n), np.float32)
    for i, a in enumerate(lf_uniq):
        for j, b in enumerate(lf_uniq):
            if a and b:
                same[i, j] = float(a == b)
                conflict[i, j] = float(not (a & b))
    has = np.array([float(bool(a)) for a in lf_uniq], np.float32)
    core_M, core_len = _token_matrix(clean.core.to_numpy(dtype=object, na_value=""))
    key_M, key_len = _token_matrix(clean.key.to_numpy(dtype=object, na_value=""))
    nums = clean.nums.to_numpy(dtype=object, na_value="")
    first = np.array([float(s.split(" ", 1)[0][:9]) if s else -1.0 for s in nums], np.float64)
    return dict(lf_code=lf_code, has=has, same=same, conflict=conflict, core_M=core_M, core_len=core_len,
                key_M=key_M, key_len=key_len, first=first)


def _overlap(M, q, c):
    return np.asarray(M[q].multiply(M[c]).sum(axis=1)).ravel().astype(np.float32)


def pair_features(T, q, c):
    """T: record_tables(clean); q, c: positional record indices. Returns float32 (n, 9)."""
    out = np.empty((len(q), len(EXTRA_FEATURES)), np.float32)
    for s in range(0, len(q), CHUNK):
        qq, cc = q[s:s + CHUNK], c[s:s + CHUNK]
        a, b = T["lf_code"][qq], T["lf_code"][cc]
        o = out[s:s + CHUNK]
        o[:, 0] = T["has"][a]
        o[:, 1] = T["has"][b]
        o[:, 2] = T["same"][a, b]
        o[:, 3] = T["conflict"][a, b]
        ov = _overlap(T["core_M"], qq, cc)
        o[:, 4] = T["core_len"][qq] - ov
        o[:, 5] = T["core_len"][cc] - ov
        ov = _overlap(T["key_M"], qq, cc)
        o[:, 6] = T["key_len"][qq] - ov
        o[:, 7] = T["key_len"][cc] - ov
        fq, fc = T["first"][qq], T["first"][cc]
        o[:, 8] = np.where((fq >= 0) & (fc >= 0), np.log1p(np.abs(fq - fc)), -1)
    return out
