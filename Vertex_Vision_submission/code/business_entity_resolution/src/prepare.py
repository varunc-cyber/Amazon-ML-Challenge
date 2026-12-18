"""Load all three sources of a split, clean every record in parallel, cache result.

Output table (one row per record, S1 first, then S2, then S3):
  entity_id, country, src (1/2/3), name, core, addr, nums, key (phonetic), indic ("1" if Indic script)
"""
import os
from multiprocessing import Pool

import pandas as pd

from data_io import load
from normalize import clean_record

CHUNK = 100_000
CLEAN_VERSION = "v3"   # bump when normalize.py changes, so stale caches are not reused
COLS = ["name", "core", "addr", "nums", "key", "indic"]


def _clean_chunk(args):
    names, addrs = args
    rows = [clean_record(n, a) for n, a in zip(names, addrs)]
    # Arrow-backed strings: ~3x less RAM than Python string objects
    return pd.DataFrame(rows, columns=COLS).astype("string[pyarrow]")


def prepare(data_dir, split, cache_dir, workers=None):
    path = os.path.join(cache_dir, f"{split}_clean_{CLEAN_VERSION}.parquet")
    if os.path.exists(path):
        df = pd.read_parquet(path, dtype_backend="pyarrow")
        df["src"] = df.src.astype("int8")
        return df
    frames = []
    for k, name in enumerate(["source1", "source2", "source3"], start=1):
        df = load(data_dir, split, name, cache_dir)
        df["src"] = k
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    jobs = ((df.business_name.iloc[i:i + CHUNK].tolist(), df.business_address.iloc[i:i + CHUNK].tolist())
            for i in range(0, len(df), CHUNK))
    with Pool(workers or max(1, os.cpu_count() - 2)) as pool:
        out = pd.concat(pool.imap(_clean_chunk, jobs), ignore_index=True)
    out.insert(0, "entity_id", df.entity_id.astype("string[pyarrow]").values)
    out.insert(1, "country", df.country.astype("string[pyarrow]").values)
    out.insert(2, "src", df.src.values.astype("int8"))
    out.to_parquet(path, index=False)
    return out
