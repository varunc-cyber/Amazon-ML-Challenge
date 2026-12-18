"""Model-estimated F0.5 per country: for each S1, the expected F0.5 of the chosen match list
under the model's own probabilities (same approximation as decide.py). On VALIDATION it can
be compared with the true score (calibration check); on TEST it shows whether an unseen
country is predicted with lower confidence (genuinely ambiguous) or with the same confidence
(then its lower leaderboard score means the model is confidently wrong there).
Usage: python self_estimate.py DATA CACHE VAL_PRED ALPHA GAMMA"""
import sys

import numpy as np
import pandas as pd

from decide import expected_f_decision
from prepare import prepare


def estimate(q, c, p, alpha, gamma):
    keep = expected_f_decision(q, p, alpha, gamma)
    cmax = np.zeros(int(c.max()) + 1, np.float32)
    np.maximum.at(cmax, c, p)
    keep &= p >= cmax[c]
    df = pd.DataFrame({"q": q, "p": p.astype(np.float64), "k": keep})
    df["pk"] = df.p * df.k
    df["l0"] = np.log1p(-np.minimum(df.p, 1 - 1e-6))
    g = df.groupby("q").agg(sp=("p", "sum"), spk=("pk", "sum"), nk=("k", "sum"), l0=("l0", "sum"))
    mu = alpha * g.sp
    ef = np.where(g.nk > 0, 1.25 * g.spk / (g.nk + 0.25 * mu), np.exp(g.l0))
    return pd.Series(ef, index=g.index), g.nk


if __name__ == "__main__":
    DATA, CACHE, VP = sys.argv[1:4]
    ALPHA, GAMMA = float(sys.argv[4]), float(sys.argv[5])
    for split in ("train", "test"):
        clean = prepare(DATA, split, CACHE)
        ctry = clean.country.to_numpy(dtype=object, na_value="")
        del clean
        if split == "train":
            vp = pd.read_parquet(VP)
            q, c, p = vp.q.values, vp.c.values, vp.p.values
            label = "VALIDATION (true score known: 0.9817 overall)"
        else:
            qcy = np.load(f"{CACHE}/union2_test/qcy.npy")
            q, c = qcy[:, 0], qcy[:, 1]
            p = np.load(f"{CACHE}/stage2x_p_test.npy")
            m = p >= 0.001
            q, c, p = q[m], c[m], p[m]
            label = "TEST (leaderboard 0.970 overall)"
        ef, nk = estimate(q, c, p, ALPHA, GAMMA)
        df = pd.DataFrame({"ef": ef.values, "nk": nk.values, "ctry": ctry[ef.index.values]})
        out = df.groupby("ctry").agg(S1=("ef", "size"), est_F=("ef", "mean"),
                                     share_ef_lt_09=("ef", lambda x: (x < 0.9).mean()),
                                     share_ef_lt_05=("ef", lambda x: (x < 0.5).mean()),
                                     mean_kept=("nk", "mean"))
        print(f"--- {label}  model-estimated F0.5 (S1s with any pair p >= 0.001)")
        print(out.round(4).to_string())
