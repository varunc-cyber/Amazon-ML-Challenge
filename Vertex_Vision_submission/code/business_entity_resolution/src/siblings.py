"""Sibling-agreement features.

A business usually has several S2/S3 records. Once stage 1 is confident about some of
them ("siblings"), every other candidate can also be compared with those siblings,
not only with the S1 record. A record with an empty address but the same (maybe
Indic-script) name as a confirmed sibling is then an easy yes; a record at the right
address whose name matches no sibling is an easy no.

For pair (q, c): siblings = the S1's top candidates with p1 >= SIB_P (at most MAX_SIB),
excluding c itself. Features are computed only for pairs with p1 >= MIN_P; the rest
(~most pairs, never matches) get -1.
"""
import os
from multiprocessing import Pool

import numpy as np
from rapidfuzz import fuzz

SIB_P = 0.5
MAX_SIB = 5
MIN_P = 0.02
CHUNK = 300_000
SIB_FEATURES = ["sib_n", "sib_name_max", "sib_name_pw", "sib_key_max", "sib_addr_max",
                "sib_addr_eq", "sib_num_eq", "sib_best_p"]


def _row(cc, ck, ca, cd, sibs):
    """sibs: list of (core, key, addr, nums, p). Returns the feature tuple."""
    if not sibs:
        return (0, -1, -1, -1, -1, -1, -1, -1)
    nm = [fuzz.token_set_ratio(cc, s[0]) for s in sibs]
    ky = [fuzz.ratio(ck, s[1]) for s in sibs]
    ad = [fuzz.token_set_ratio(ca, s[2]) if ca and s[2] else -1 for s in sibs]
    aeq = float(any(ca and ca == s[2] for s in sibs))
    cd0 = cd.split(" ", 1)[0]
    neq = float(any(cd0 and cd0 == s[3].split(" ", 1)[0] for s in sibs)) if cd0 else -1.0
    return (len(sibs), max(nm), max(n * s[4] for n, s in zip(nm, sibs)), max(ky), max(ad),
            aeq, neq, max(s[4] for s in sibs))


def _chunk(args):
    return np.array([_row(*r) for r in zip(*args)], np.float32).reshape(-1, len(SIB_FEATURES))


def sibling_features(clean, q, c, p1, workers=None):
    """q, c: positional indices into `clean` for every pair; p1: stage-1 probability.
    Returns float32 (n_pairs, len(SIB_FEATURES))."""
    n = len(q)
    out = np.full((n, len(SIB_FEATURES)), -1.0, np.float32)
    out[:, 0] = 0
    # siblings per S1: its top-MAX_SIB candidates with p1 >= SIB_P
    conf = np.flatnonzero(p1 >= SIB_P)
    order = conf[np.lexsort((-p1[conf], q[conf]))]
    qs = q[order]
    start = np.r_[True, qs[1:] != qs[:-1]] if len(qs) else np.zeros(0, bool)
    rank = np.arange(len(qs)) - np.flatnonzero(start)[np.cumsum(start) - 1] if len(qs) else qs
    order = order[rank < MAX_SIB]
    need_idx = np.unique(np.r_[c[order], c[p1 >= MIN_P]])
    col = {k: dict(zip(need_idx.tolist(), clean[k].iloc[need_idx].tolist())) for k in ("core", "key", "addr", "nums")}
    sib = {}
    for qq, cc, pp in zip(q[order].tolist(), c[order].tolist(), p1[order].tolist()):
        sib.setdefault(qq, []).append((cc, pp))
    rows = np.flatnonzero(p1 >= MIN_P)

    def jobs():
        for s in range(0, len(rows), CHUNK):
            r = rows[s:s + CHUNK]
            cs, qs_ = c[r].tolist(), q[r].tolist()
            sl = [[(col["core"][x], col["key"][x], col["addr"][x], col["nums"][x], pp)
                   for x, pp in sib.get(qq, ()) if x != cc] for qq, cc in zip(qs_, cs)]
            yield ([col["core"][x] for x in cs], [col["key"][x] for x in cs],
                   [col["addr"][x] for x in cs], [col["nums"][x] for x in cs], sl)

    with Pool(workers or max(1, os.cpu_count() - 2)) as pool:
        pos = 0
        for part in pool.imap(_chunk, jobs()):
            out[rows[pos:pos + len(part)]] = part
            pos += len(part)
    return out
