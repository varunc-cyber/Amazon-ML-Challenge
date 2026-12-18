"""Show true pairs that blocking missed, and categorise why."""
import sys
import random

import numpy as np
import pandas as pd

from blocking import block_tokens
from data_io import load_ground_truth
from prepare import prepare

DATA, CACHE, PAIRS = sys.argv[1], sys.argv[2], sys.argv[3]
clean = prepare(DATA, "train", CACHE)
truth = load_ground_truth(DATA, CACHE)
pairs = pd.read_parquet(PAIRS)
ids = clean.entity_id.to_numpy(dtype=object)
pos = pd.Series(np.arange(len(clean)), index=ids)
got = set(zip(pairs.q.values.tolist(), pairs.c.values.tolist()))
qs = np.unique(pairs.q.values)
miss = [(q, pos[t]) for q in qs.tolist() for t in truth[ids[q]] if (q, pos[t]) not in got]
print(f"missed pairs: {len(miss):,}")
cols = ["name", "core", "addr", "nums", "src"]
sub = clean.iloc[sorted({i for m in miss for i in m})][cols]
nonlatin = sub.core.str.contains(r"[ऀ-෿]", regex=True)
m_nl = sum(bool(nonlatin.get(c, False)) for _, c in miss)
m_ea = sum(sub.addr.get(c, "x") == "" for _, c in miss)
print(f"  candidate name in Indic script: {m_nl / len(miss):.1%}")
print(f"  candidate address empty      : {m_ea / len(miss):.1%}")
random.seed(1)
for q, c in random.sample(miss, 25):
    a, b = clean.iloc[q], clean.iloc[c]
    shared = set(block_tokens(a.core, a.addr, a.nums, a.key)) & set(block_tokens(b.core, b.addr, b.nums, b.key))
    print(f"\nS1: {a['name']} | {a.addr}\n S{b.src}: {b['name']} | {b.addr}\n  shared tokens: {sorted(shared)[:8]}")
