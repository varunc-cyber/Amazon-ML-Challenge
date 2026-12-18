"""Full evaluation of the final design on validation, following the official criteria:
per-S1 F0.5 = 1.25*P*R / (0.25*P + R), macro-averaged over ALL S1s, singletons included
(1.0 for an empty prediction, 0.0 for any prediction).
Uses the two-stage validation predictions + the expected-F0.5 decision + one-to-one.
Usage: python evaluate_report.py DATA CACHE TAG"""
import sys

import numpy as np
import pandas as pd

from data_io import load_ground_truth
from decide import expected_f_decision
from metrics import f05_single
from prepare import CLEAN_VERSION

if __name__ == "__main__":
    DATA, CACHE, TAG = sys.argv[1:4]
    cl = pd.read_parquet(f"{CACHE}/train_clean_{CLEAN_VERSION}.parquet", columns=["entity_id", "country"])
    ids = cl.entity_id.to_numpy(dtype=object)
    country = cl.country.to_numpy(dtype=object)
    truth = load_ground_truth(DATA, CACHE)
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    val_ids = split.entity_id[split.is_val].tolist()

    vp = pd.read_parquet(f"{CACHE}/exp_{TAG}/val_pred.parquet")
    q, c, p = vp.q.values, vp.c.values, vp.p.values
    keep = expected_f_decision(q, p, 1.0, 1.0)
    keep &= p >= pd.Series(p).groupby(c).transform("max").values
    pred = {}
    for qi, ci in zip(q[keep], c[keep]):
        pred.setdefault(ids[qi], []).append(ids[ci])

    rows = []
    for s1 in val_ids:
        pr, tr = set(pred.get(s1, ())), set(truth[s1])
        tp = len(pr & tr)
        P = tp / len(pr) if pr else np.nan
        R = tp / len(tr) if tr else np.nan
        rows.append((s1, len(tr), len(pr), tp, P, R, f05_single(pr, tr)))
    df = pd.DataFrame(rows, columns=["s1", "n_true", "n_pred", "tp", "P", "R", "F"])
    df["country"] = country[pd.Index(ids).get_indexer(df.s1)]
    single = df.n_true == 0

    print(f"Validation S1 entities: {len(df):,} (singletons {single.sum():,} = {single.mean():.2%})")
    print(f"\nMACRO F0.5 (official formula, all S1s):  {df.F.mean():.4f}")
    print(f"  micro precision (all predicted pairs): {df.tp.sum() / df.n_pred.sum():.4f}")
    print(f"  micro recall    (all true pairs):      {df.tp.sum() / df.n_true.sum():.4f}")
    ns = df[~single]
    print(f"  mean per-entity precision (non-singletons with a prediction): {ns.P.mean():.4f}")
    print(f"  mean per-entity recall    (non-singletons):                   {ns.R.fillna(0).mean():.4f}")
    print("\nSingletons (worth 1.0 if predicted empty):")
    print(f"  correctly left empty: {(single & (df.n_pred == 0)).sum():,} / {single.sum():,}"
          f" = {(df.F[single]).mean():.4f}")
    print("Non-singletons:")
    print(f"  mean F0.5 {ns.F.mean():.4f}; perfect (F=1) {(ns.F == 1).mean():.2%}; "
          f"predicted empty (F=0) {(ns.n_pred == 0).mean():.2%}")
    print("\nPer-entity F0.5 distribution (all S1s):")
    bins = pd.cut(df.F, [-0.01, 0, 0.5, 0.8, 0.9999, 1.0], labels=["0", "(0,0.5]", "(0.5,0.8]", "(0.8,1)", "1.0"])
    print(bins.value_counts().sort_index().apply(lambda n: f"{n:,} ({n / len(df):.1%})").to_string())
    print("\nBy country:")
    g = df.groupby("country")
    print(pd.DataFrame({"S1s": g.size(), "macro_F0.5": g.F.mean().round(4),
                        "singleton_acc": df[single].groupby("country").F.mean().round(4),
                        "micro_P": (g.tp.sum() / g.n_pred.sum()).round(4),
                        "micro_R": (g.tp.sum() / g.n_true.sum()).round(4)}).to_string())
    # README worked example, to show the scorer follows the stated formula
    ex = f05_single(["S2-00047", "S2-00193", "S3-00812"], ["S2-00047", "S3-00812"])
    print(f"\nREADME example check: P=2/3, R=1 -> F0.5 = {ex:.3f} (README: 0.714)")
