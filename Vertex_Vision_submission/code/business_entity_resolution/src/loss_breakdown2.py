"""Where is macro F0.5 still lost? VALIDATION loss breakdown + sample errors for a saved
val_pred parquet (q, c, p, y), using the final decision (expected-F0.5 + one-to-one).
Usage: python loss_breakdown2.py DATA CACHE VAL_PRED ALPHA GAMMA [N_EXAMPLES]"""
import sys

import numpy as np
import pandas as pd

from data_io import load_ground_truth
from decide import expected_f_decision
from prepare import prepare

if __name__ == "__main__":
    DATA, CACHE, VP = sys.argv[1:4]
    ALPHA, GAMMA = float(sys.argv[4]), float(sys.argv[5])
    NEX = int(sys.argv[6]) if len(sys.argv) > 6 else 15
    clean = prepare(DATA, "train", CACHE)
    truth = load_ground_truth(DATA, CACHE)
    split = pd.read_parquet(f"{CACHE}/split.parquet")
    idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
    val_ids = split.entity_id[split.is_val].values
    val_q = idx.get_indexer(val_ids)
    vp = pd.read_parquet(VP)
    q, c, p, y = vp.q.values, vp.c.values, vp.p.values, vp.y.values
    keep = expected_f_decision(q, p, ALPHA, GAMMA)
    cmax = np.zeros(int(c.max()) + 1, np.float32)
    np.maximum.at(cmax, c, p)
    keep &= p >= cmax[c]
    g = pd.DataFrame({"q": q, "k": keep, "tp": keep & y, "y": y}).groupby("q")[["k", "tp", "y"]].sum()
    g = g.reindex(val_q, fill_value=0)
    nt = np.array([len(truth[i]) for i in val_ids])
    npred, tp, incand = g.k.values, g.tp.values, g.y.values
    f = np.where(nt == 0, (npred == 0).astype(float), 1.25 * tp / np.maximum(npred + 0.25 * nt, 1e-9))
    loss, fp, N = 1 - f, npred - tp, len(nt)
    print(f"VALIDATION macro F0.5 = {f.mean():.4f}; total loss = {loss.sum() / N:.4f}")
    print(f"micro precision {tp.sum() / max(npred.sum(), 1):.4f}  micro recall {tp.sum() / nt.sum():.4f}  "
          f"perfect S1s {(f == 1).mean():.3f}")
    cats = {
        "singleton predicted non-empty": (nt == 0) & (npred > 0),
        "non-singleton predicted empty": (nt > 0) & (npred == 0),
        "has false positives (non-singleton)": (nt > 0) & (npred > 0) & (fp > 0),
        "only misses, all found by candidates": (nt > 0) & (npred > 0) & (fp == 0) & (tp < incand),
        "only misses due to candidates": (nt > 0) & (npred > 0) & (fp == 0) & (tp == incand) & (tp < nt),
    }
    for name, m in cats.items():
        print(f"  {name:<40} entities {m.sum():>7,}  loss share {loss[m].sum() / N:.4f}")
    country = clean.country.to_numpy(dtype=object, na_value="")[val_q]
    for ctry in pd.unique(country):
        m = country == ctry
        print(f"  country {ctry:<8} F0.5 {f[m].mean():.4f}")

    raw = pd.concat([pd.read_parquet(f"{CACHE}/train_source{k}.parquet") for k in (1, 2, 3)], ignore_index=True)
    show = lambda i: f"{raw.business_name.iat[i]} | {raw.business_address.iat[i]}"
    rng = np.random.default_rng(0)
    fp_rows = np.flatnonzero(keep & ~y)
    print(f"\n--- {NEX} false positives (kept, not true) of {len(fp_rows):,}")
    for r in rng.choice(fp_rows, min(NEX, len(fp_rows)), replace=False):
        print(f"  p={p[r]:.2f}  S1 {show(q[r])}\n          C  {show(c[r])}")
    fn_rows = np.flatnonzero(~keep & y)
    print(f"\n--- {NEX} false negatives (true, not kept) of {len(fn_rows):,}")
    for r in rng.choice(fn_rows, min(NEX, len(fn_rows)), replace=False):
        print(f"  p={p[r]:.2f}  S1 {show(q[r])}\n          C  {show(c[r])}")
