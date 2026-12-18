"""Entity-level train/validation split of Source 1.

We split S1 *entities* (never pairs) so that no business contributes pairs to
both sides. Stratified by country and by number of matches (capped at 6) so the
validation set has the same singleton rate and match-count mix as train.
S2/S3 are NOT split: in the test set every S1 competes against the full S2/S3
pool, so validation entities are matched against the full train S2/S3 pool too.
"""
import numpy as np
import pandas as pd

SEED = 42


def make_split(s1, truth, val_frac=0.2, seed=SEED):
    """Returns a boolean numpy array aligned with s1 rows: True = validation."""
    rng = np.random.default_rng(seed)
    nm = np.minimum(s1["entity_id"].map(lambda i: len(truth.get(i, ()))).to_numpy(), 6)
    strata = s1["country"].astype(str).to_numpy() + "_" + nm.astype(str)
    is_val = np.zeros(len(s1), dtype=bool)
    for _, idx in pd.Series(np.arange(len(s1))).groupby(strata):
        idx = idx.to_numpy()
        pick = rng.choice(idx, size=int(round(len(idx) * val_frac)), replace=False)
        is_val[pick] = True
    return is_val
