"""Candidate generation (blocking) with rare-token TF-IDF cosine.

Each record becomes a bag of prefixed tokens (name words, glued name, address
words, address word-pairs, numbers). Tokens shared by more than `max_df` pool
records are dropped: they are too common to help and would make the sparse
product explode. Every S1 record is compared only with S2/S3 records of the
same country label (true pairs always share it), and keeps its top-k by cosine.

We never build all pairs: S1 is processed in chunks of CHUNK rows, and a sparse
matrix product only touches pool records sharing at least one rare token.
Countries are taken from the data, so an unseen label (France) just forms its
own block.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

N_FEATURES = 2 ** 24   # hashing space; ~16M buckets makes collisions negligible
CHUNK = 4000


TOKEN_TYPES = {"n", "c", "a", "b", "d", "k", "g", "q", "m"}
NAME_TYPES = {"n", "c", "k", "q", "m"}


def block_tokens(core, addr, nums, key="", types=TOKEN_TYPES):
    """n name word, c glued name, a address word, b address word pair, d number,
    k phonetic key of name word (matches transliterated names), g glued digits
    ("4 16" == "416"), q character 4-grams of the glued name (survive typos),
    m name word pairs ("pediatric_dentistry" is rare even if both words are common)."""
    ct = core.split()
    at = [t for t in addr.split() if not t.isdecimal()]
    aw = addr.split()
    ns = nums.split()
    toks = ["n:" + t for t in ct] if "n" in types else []
    if "c" in types and len(ct) > 1:
        toks.append("c:" + "".join(ct))                        # "#akhileshbank" == "akhilesh bank"
    if "a" in types:
        toks += ["a:" + t for t in at]
    if "b" in types:
        toks += ["b:" + aw[i] + "_" + aw[i + 1] for i in range(len(aw) - 1)]  # "309_main"
    if "d" in types:
        toks += ["d:" + n for n in ns]
    if "k" in types:
        toks += ["k:" + k for k in key.split() if len(k) >= 2]
    if "g" in types and len(ns) > 1:
        toks += ["g:" + "".join(ns), "g:" + "".join(ns[:2])]
    if "m" in types:
        toks += ["m:" + ct[i] + "_" + ct[i + 1] for i in range(len(ct) - 1)]
        if len(ct) > 2:
            toks.append("m:" + ct[0] + "_" + ct[-1])
    if "q" in types:
        glued = "".join(ct)
        toks += ["q:" + glued[i:i + 4] for i in range(len(glued) - 3)]
    # Combined tokens: a house number or street word is common on its own, and so is a
    # name word, but the pair is rare -> survives max_df. Phonetic keys tolerate typos.
    kt = [k for k in key.split() if len(k) >= 2]
    if "x" in types:
        toks += ["x:" + n + "_" + k for n in ns[:3] for k in kt]
    if "w" in types:
        toks += ["w:" + a + "_" + k for a in dict.fromkeys(t for t in at if len(t) >= 4) for k in kt]
    return toks


def _tokens(clean, rows, types):
    # Generated lazily per country: materialising tokens for all 12M records needs ~20 GB
    sub = clean.iloc[rows]
    for c, a, n, k in zip(sub.core.tolist(), sub.addr.tolist(), sub.nums.tolist(), sub.key.tolist()):
        yield block_tokens(c, a, n, k, types)


def _vectorize(docs):
    hv = HashingVectorizer(analyzer=lambda d: d, n_features=N_FEATURES, alternate_sign=False,
                           norm=None, binary=True, dtype=np.float32)
    return hv.transform(docs)


def _topk_rows(S, k, q_offset, out):
    indptr, indices, data = S.indptr, S.indices, S.data
    for r in range(S.shape[0]):
        a, b = indptr[r], indptr[r + 1]
        if a == b:
            continue
        d = data[a:b]
        if b - a > k:
            sel = np.argpartition(-d, k)[:k]
        else:
            sel = np.arange(b - a)
        sel = sel[np.argsort(-d[sel], kind="stable")]
        out.append((np.full(len(sel), q_offset + r, np.int64), indices[a:b][sel], d[sel]))


def block(clean, q_rows, k=50, max_df=1000, types=TOKEN_TYPES, log=print):
    """clean: prepared table (src 1/2/3). q_rows: positional indices of S1 rows to query.
    Returns DataFrame q, c (positional indices into `clean`), bscore, brank (0 = best)."""
    country = clean.country.to_numpy(dtype=object)
    is_pool = clean.src.values != 1
    q_rows = np.asarray(q_rows)
    parts = []
    for ctry in pd.unique(country[q_rows]):
        qi = q_rows[country[q_rows] == ctry]
        pi = np.flatnonzero(is_pool & (country == ctry))
        log(f"  block {ctry}: {len(qi):,} queries vs {len(pi):,} pool records")
        if len(pi) == 0:
            continue
        P = _vectorize(_tokens(clean, pi, types)).tocsr()
        df = np.bincount(P.indices, minlength=N_FEATURES)
        idf = np.log((len(pi) + 1) / (df + 1)) + 1
        w = np.where((df >= 1) & (df <= max_df), idf, 0).astype(np.float32)
        W = sp.diags(w)
        P = P @ W
        P.eliminate_zeros()
        PT = normalize(P).T.tocsr()
        del P
        Q = _vectorize(_tokens(clean, qi, types)).tocsr() @ W
        Q.eliminate_zeros()
        Q = normalize(Q)
        out = []
        for s in range(0, len(qi), CHUNK):
            S = (Q[s:s + CHUNK] @ PT).tocsr()
            _topk_rows(S, k, s, out)
        if out:
            qq = np.concatenate([o[0] for o in out])
            cc = np.concatenate([o[1] for o in out])
            ss = np.concatenate([o[2] for o in out])
            rk = np.concatenate([np.arange(len(o[0])) for o in out])
            parts.append(pd.DataFrame({"q": qi[qq].astype(np.int32), "c": pi[cc].astype(np.int32),
                                       "bscore": ss.astype(np.float32), "brank": rk.astype(np.int16)}))
        del PT, Q
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["q", "c", "bscore", "brank"])


def to_id_lists(pairs, clean):
    """pairs (q, c) -> dict s1_entity_id -> list of candidate entity_ids."""
    ids = clean.entity_id.to_numpy(dtype=object)
    d = {}
    for q, c in zip(pairs.q.values, pairs.c.values):
        d.setdefault(ids[q], []).append(ids[c])
    return d
