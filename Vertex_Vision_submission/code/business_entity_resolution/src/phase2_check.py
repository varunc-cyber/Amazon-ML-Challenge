"""Phase 2 check: build the split, save it, and score trivial reference predictions."""
import sys

import pandas as pd

from data_io import load, load_ground_truth
from metrics import blocking_report, fmt, macro_f05
from split import make_split

DATA, CACHE = sys.argv[1], sys.argv[2]
s1 = load(DATA, "train", "source1", CACHE)
truth = load_ground_truth(DATA, CACHE)
s1["is_val"] = make_split(s1, truth)
s1[["entity_id", "is_val"]].to_parquet(f"{CACHE}/split.parquet", index=False)

nm = s1.entity_id.map(lambda i: len(truth[i]))
print(s1.groupby("is_val").agg(n=("entity_id", "size")).assign(
    singleton_rate=(nm == 0).groupby(s1.is_val).mean(),
    mean_matches=nm.groupby(s1.is_val).mean()))
print(pd.crosstab(s1.is_val, s1.country, normalize="index").round(4))

val_ids = s1.entity_id[s1.is_val].tolist()
print("\nReference scores on validation (sanity checks of the scorer):")
print("  predict nothing for everyone :", round(macro_f05({}, truth, val_ids), 4))
print("  perfect prediction           :", round(macro_f05({i: truth[i] for i in val_ids}, truth, val_ids), 4))
half = {i: truth[i][: (len(truth[i]) + 1) // 2] for i in val_ids}
print("  first half of each true list :", round(macro_f05(half, truth, val_ids), 4))
print("\nBlocking report if candidates == truth:", fmt(blocking_report({i: truth[i] for i in val_ids}, truth, val_ids)))
