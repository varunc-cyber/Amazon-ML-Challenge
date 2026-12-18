"""Compare two matching_results.tsv files (descriptive only: test has no labels).
Usage: python compare_outputs.py OLD NEW TEST_S1_TSV"""
import csv
import sys

import pandas as pd


def read(path):
    d = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    return dict(zip(d.iloc[:, 0], (set(x.split(",")) if x else set() for x in d.iloc[:, 1])))


if __name__ == "__main__":
    old, new = read(sys.argv[1]), read(sys.argv[2])
    s1 = pd.read_csv(sys.argv[3], sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    country = dict(zip(s1.entity_id, s1.country))
    rows = []
    for k in new:
        a, b = old.get(k, set()), new[k]
        rows.append((country[k], a != b, len(b - a), len(a - b), len(a), len(b)))
    df = pd.DataFrame(rows, columns=["country", "changed", "added", "removed", "n_old", "n_new"])
    tot = df.sum(numeric_only=True)
    print(f"S1 rows changed {int(df.changed.sum()):,} ({df.changed.mean():.1%}); matches added {int(tot.added):,}, "
          f"removed {int(tot.removed):,}; total {int(tot.n_old):,} -> {int(tot.n_new):,}")
    g = df.groupby("country").agg(S1=("changed", "size"), changed=("changed", "mean"), added=("added", "sum"),
                                  removed=("removed", "sum"), mean_old=("n_old", "mean"), mean_new=("n_new", "mean"),
                                  empty_old=("n_old", lambda x: (x == 0).mean()),
                                  empty_new=("n_new", lambda x: (x == 0).mean()))
    print(g.round(3).to_string())
