"""Reading/writing the challenge TSV files.

Why QUOTE_NONE: business names contain stray quote characters, and the official
validator splits raw lines on tabs, so we must not let pandas interpret quotes.
Why a parquet cache: parsing ~1 GB of TSV takes minutes; parquet reloads in seconds.
"""
import csv
import os

import pandas as pd

SOURCE_COLS = ["entity_id", "business_name", "business_address", "country"]


def read_tsv(path):
    return pd.read_csv(path, sep="\t", dtype=str, na_filter=False,
                       quoting=csv.QUOTE_NONE, keep_default_na=False)


def load(data_dir, split, name, cache_dir=None):
    """Load e.g. load(data_dir, 'train', 'source2') -> DataFrame of strings."""
    path = os.path.join(data_dir, split, f"{split}_{name}.tsv")
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cpath = os.path.join(cache_dir, f"{split}_{name}.parquet")
        if os.path.exists(cpath) and os.path.getmtime(cpath) >= os.path.getmtime(path):
            return pd.read_parquet(cpath, dtype_backend="pyarrow")  # compact Arrow strings
    df = read_tsv(path)
    if cache_dir:
        df.to_parquet(cpath, index=False)
    return df


def load_ground_truth(data_dir, cache_dir=None):
    """Returns dict: source1_entity_id -> list of matched S2/S3 ids ([] for singletons)."""
    gt = load(data_dir, "train", "ground_truth", cache_dir)
    return {s1: (m.split(",") if m else [])
            for s1, m in zip(gt["source1_entity_id"], gt["matched_entity_ids"])}


def write_id_lists(path, s1_ids, id_lists, value_col):
    """Write one row per S1 id; id_lists maps s1 -> iterable of ids (order kept, deduped)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"source1_entity_id\t{value_col}\n")
        for s1 in s1_ids:
            ids = list(dict.fromkeys(id_lists.get(s1, ())))
            f.write(f"{s1}\t{','.join(ids)}\n")
