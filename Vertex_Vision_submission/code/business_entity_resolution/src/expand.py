"""Two-hop candidate expansion ("sibling expansion").

Blocking compares S2/S3 records only with the S1 record. But a business's records also
resemble EACH OTHER: a record with an Indic-script name and empty address may look
nothing like the S1 record, yet share its exact name or phonetic key with a record that
stage 1 already matched confidently. On validation, 64% of the true pairs blocking
missed were very similar to a sibling that blocking did find.

For each S1: seeds = its top candidates with p1 >= SEED_P. Every other pool record that
shares an exact key with a seed becomes a new candidate:
  - same country + same sorted core-name tokens
  - same country + same phonetic key (catches transliterated names)
  - same country + same full cleaned address (only long addresses)
Key groups with more than MAX_GROUP records are skipped (generic names, big buildings),
and each S1 gets at most MAX_NEW new candidates, preferring records hit by more seeds/keys.
Pure hash joins: a few minutes for ~10M records.
"""
import numpy as np
import pandas as pd

SEED_P = 0.5
MAX_SEED = 5
MAX_GROUP = 30
MAX_NEW = 20
SHIFT = np.int64(1 << 24)


def _sorted_tokens(s):
    return " ".join(sorted(set(s.split())))


def record_keys(clean):
    """Per record: three string join keys ('' = no key)."""
    country = clean.country.to_numpy(dtype=object, na_value="")
    core = clean.core.to_numpy(dtype=object, na_value="")
    key = clean.key.to_numpy(dtype=object, na_value="")
    addr = clean.addr.to_numpy(dtype=object, na_value="")
    k_core = np.array([c + "|" + _sorted_tokens(x) if len(x) >= 4 else "" for c, x in zip(country, core)], dtype=object)
    k_key = np.array([c + "|" + _sorted_tokens(x) if len(x.replace(" ", "")) >= 4 else "" for c, x in zip(country, key)], dtype=object)
    k_addr = np.array([c + "|" + x if len(x) >= 12 else "" for c, x in zip(country, addr)], dtype=object)
    return {"core": k_core, "key": k_key, "addr": k_addr}


def expansion_pairs(clean, q, c, p1, keys=None, log=print):
    """q, c, p1: existing candidate pairs and their stage-1 scores.
    Returns DataFrame (q, c, hits) of NEW pairs not already in (q, c)."""
    keys = keys if keys is not None else record_keys(clean)
    is_pool = clean.src.to_numpy() != 1
    # seeds: top-MAX_SEED confident candidates per S1
    conf = np.flatnonzero(p1 >= SEED_P)
    order = conf[np.lexsort((-p1[conf], q[conf]))]
    qs = q[order]
    start = np.r_[True, qs[1:] != qs[:-1]]
    rank = np.arange(len(qs)) - np.flatnonzero(start)[np.cumsum(start) - 1]
    order = order[rank < MAX_SEED]
    seeds = pd.DataFrame({"q": q[order], "s": c[order]})
    log(f"  expansion: {len(seeds):,} seed records for {seeds.q.nunique():,} S1s")

    found = []
    for name, k in keys.items():
        pool_idx = np.flatnonzero(is_pool & (k != ""))
        codes, _ = pd.factorize(k[pool_idx])
        size = np.bincount(codes)
        ok = (size[codes] >= 2) & (size[codes] <= MAX_GROUP)
        members = pd.DataFrame({"g": codes[ok], "r": pool_idx[ok]})
        rec2g = pd.Series(members.g.values, index=members.r.values)
        sg = seeds[seeds.s.isin(rec2g.index)]
        sg = sg.assign(g=rec2g.loc[sg.s.values].values)
        j = sg.merge(members, on="g")[["q", "s", "r"]]
        j = j[j.r != j.s]
        found.append(j[["q", "r"]])
        log(f"  expansion via {name}: {len(j):,} raw hits")
    allp = pd.concat(found, ignore_index=True)
    allp = allp.groupby(["q", "r"]).size().rename("hits").reset_index()
    existing = q.astype(np.int64) * SHIFT + c
    new_key = allp.q.values.astype(np.int64) * SHIFT + allp.r.values
    allp = allp[~np.isin(new_key, existing)]
    allp = allp.sort_values(["q", "hits"], ascending=[True, False])
    allp = allp[allp.groupby("q").cumcount() < MAX_NEW]
    log(f"  expansion: {len(allp):,} new pairs for {allp.q.nunique():,} S1s")
    return allp.rename(columns={"r": "c"}).reset_index(drop=True)
