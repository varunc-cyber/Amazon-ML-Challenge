"""Measure recall of union(main pass top-K, name-only pass top-k) on the 5% val slice."""
import sys
import numpy as np
import pandas as pd
from blocking import NAME_TYPES, block, to_id_lists
from data_io import load_ground_truth
from metrics import blocking_report, fmt
from prepare import prepare

if __name__ == "__main__":
    DATA, CACHE, MAIN = sys.argv[1:4]
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    main = pd.read_parquet(MAIN)
    q_rows = np.unique(main.q.values)
    ids = clean.entity_id.to_numpy(dtype=object)[q_rows].tolist()
    name = block(clean, q_rows, k=30, types=NAME_TYPES)
    name.to_parquet(f"{CACHE}/val_pairs_namepass.parquet", index=False)
    for km, kn in [(30, 0), (50, 0), (30, 5), (30, 10), (30, 20), (40, 10), (20, 10), (20, 20)]:
        u = pd.concat([main[main.brank < km][["q", "c"]], name[name.brank < kn][["q", "c"]]]).drop_duplicates()
        print(f"main K={km:>2} + name k={kn:>2}: " + fmt(blocking_report(to_id_lists(u, clean), truth, ids)))
