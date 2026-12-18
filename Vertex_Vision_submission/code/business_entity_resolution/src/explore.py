"""Phase 1: exploratory statistics on train (and a quick look at test)."""
import collections
import random
import re
import sys

import pandas as pd

from data_io import load, load_ground_truth

DATA, CACHE = sys.argv[1], sys.argv[2]
random.seed(0)


def script_of(s):
    # Rough script detection: Devanagari vs Latin-only vs other
    if re.search(r"[ऀ-ॿ]", s):
        return "devanagari"
    if re.search(r"[^\x00-\x7F]", s):
        return "latin+accents/other"
    return "ascii"


src = {}
for split in ["train", "test"]:
    for n in ["source1", "source2", "source3"]:
        df = load(DATA, split, n, CACHE)
        src[(split, n)] = df
        print(f"\n== {split}_{n}: {len(df):,} rows, unique ids {df.entity_id.nunique():,}")
        print("  country:", df.country.value_counts().to_dict())
        print("  empty name %.2f%%  empty address %.2f%%" % (
            100 * (df.business_name == "").mean(), 100 * (df.business_address == "").mean()))
        samp = df.sample(min(200000, len(df)), random_state=0)
        print("  name script:", samp.business_name.map(script_of).value_counts(normalize=True).round(3).to_dict())

gt = load_ground_truth(DATA, CACHE)
s1 = src[("train", "source1")].set_index("entity_id")
print(f"\n== ground truth: {len(gt):,} S1 entities (S1 file has {len(s1):,})")
n_match = pd.Series({k: len(v) for k, v in gt.items()})
country = s1.country.reindex(n_match.index)
print("singleton rate overall: %.4f" % (n_match == 0).mean())
print("singleton rate by country:", (n_match == 0).groupby(country).mean().round(4).to_dict())
print("matches per entity distribution:", n_match.value_counts().sort_index().head(15).to_dict())
print("mean matches (non-singleton): %.2f" % n_match[n_match > 0].mean())
n2 = pd.Series({k: sum(x.startswith("S2-") for x in v) for k, v in gt.items()})
n3 = n_match - n2
print("S2 matches per entity:", n2.value_counts().sort_index().head(10).to_dict())
print("S3 matches per entity:", n3.value_counts().sort_index().head(10).to_dict())

# How many S2/S3 records are matched to some S1, and is any record matched twice?
cnt = collections.Counter(x for v in gt.values() for x in v)
print("S2/S3 ids appearing in GT: %s, max times one id is matched: %d" % (f"{len(cnt):,}", max(cnt.values())))
for n in ["source2", "source3"]:
    ids = src[("train", n)].entity_id
    print(f"  train_{n}: {ids.isin(cnt.keys()).mean():.4f} of records are matched to some S1 (rest are distractors)")
# Do true matches always share the country label?
cc = src[("train", "source2")].set_index("entity_id").country
cc = pd.concat([cc, src[("train", "source3")].set_index("entity_id").country])
pairs = [(k, x) for k, v in list(gt.items())[:300000] for x in v]
pc = pd.DataFrame(pairs, columns=["s1", "o"])
pc["c1"] = s1.country.reindex(pc.s1).values
pc["c2"] = cc.reindex(pc.o).values
print("country agreement in true pairs (sample): %.4f" % (pc.c1 == pc.c2).mean())

# 10 examples
other = pd.concat([src[("train", "source2")], src[("train", "source3")]]).set_index("entity_id")
keys = [k for k, v in gt.items() if len(v) >= 2]
random.shuffle(keys)
for k in keys[:10]:
    r = s1.loc[k]
    print(f"\n[{k}] ({r.country}) {r.business_name} | {r.business_address}")
    for x in gt[k]:
        o = other.loc[x]
        print(f"    {x}: {o.business_name} | {o.business_address}")
