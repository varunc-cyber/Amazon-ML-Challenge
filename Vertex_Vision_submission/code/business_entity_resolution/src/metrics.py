"""Evaluation: the official macro F0.5 and blocking-quality reports.

Both functions take plain dicts: s1_id -> list/set of S2/S3 ids.
"""
import numpy as np


def f05_single(pred, true):
    """F0.5 for one Source 1 entity, following the problem statement exactly."""
    pred, true = set(pred), set(true)
    if not true:                       # singleton: only an empty prediction is correct
        return 1.0 if not pred else 0.0
    if not pred:                       # missed everything: precision undefined -> score 0
        return 0.0
    tp = len(pred & true)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(true)
    return 1.25 * p * r / (0.25 * p + r)


def macro_f05(pred, truth, ids=None):
    """Average F0.5 over every S1 entity in `ids` (default: all of truth).
    Entities missing from `pred` count as an empty prediction."""
    ids = list(truth) if ids is None else list(ids)
    return float(np.mean([f05_single(pred.get(i, ()), truth[i]) for i in ids]))


def blocking_report(cands, truth, ids=None, n_pool=None):
    """How good is the candidate set?
    - pair_recall: fraction of true pairs that appear among candidates
    - entity_full_recall: fraction of non-singleton S1s whose *every* match is a candidate
    - ceiling_f05: macro F0.5 of a perfect model that picks exactly the true
      matches present in the candidates (the best we can possibly score)
    - avg / max candidates per entity, and reduction ratio vs. all pairs."""
    ids = list(truth) if ids is None else list(ids)
    tp = tot = full = nonsingle = ncand = 0
    maxc = 0
    ceiling = {}
    for i in ids:
        c = set(cands.get(i, ()))
        t = set(truth[i])
        hit = c & t
        tp += len(hit); tot += len(t); ncand += len(c); maxc = max(maxc, len(c))
        if t:
            nonsingle += 1
            full += hit == t
        ceiling[i] = hit
    rep = {
        "entities": len(ids),
        "pair_recall": tp / max(tot, 1),
        "entity_full_recall": full / max(nonsingle, 1),
        "ceiling_f05": macro_f05(ceiling, truth, ids),
        "avg_candidates": ncand / max(len(ids), 1),
        "max_candidates": maxc,
        "total_candidates": ncand,
    }
    if n_pool:
        rep["reduction_ratio"] = 1 - ncand / (len(ids) * n_pool)
    return rep


def fmt(rep):
    return "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v:,}" for k, v in rep.items())


def macro_f05_arrays(q, keep, is_true, n_true_by_q):
    """Vectorised macro F0.5 (same formula as f05_single).
    q: S1 index per scored pair; keep: bool predicted-match per pair; is_true: bool label per pair;
    n_true_by_q: pd.Series indexed by every evaluated S1 index -> number of true matches.
    Uses F0.5 = 1.25*TP / (npred + 0.25*ntrue), with singletons scored 1 if nothing predicted."""
    import pandas as pd
    df = pd.DataFrame({"q": q, "k": keep, "tp": keep & is_true})
    agg = df.groupby("q")[["k", "tp"]].sum().reindex(n_true_by_q.index, fill_value=0)
    npred, tp, nt = agg.k.to_numpy(float), agg.tp.to_numpy(float), n_true_by_q.to_numpy(float)
    f = np.where(nt == 0, (npred == 0).astype(float), 1.25 * tp / np.maximum(npred + 0.25 * nt, 1e-9))
    return float(f.mean())
