"""Sanity tests for the scorer. Run: python src/test_metrics.py"""
from metrics import blocking_report, f05_single, macro_f05

# README worked example: P=2/3, R=1 -> 0.714
assert abs(f05_single(["S2-00047", "S2-00193", "S3-00812"], ["S2-00047", "S3-00812"]) - 0.7142857) < 1e-6
assert f05_single([], []) == 1.0                    # singleton, predicted empty
assert f05_single(["S2-1"], []) == 0.0              # singleton, false merge
assert f05_single([], ["S2-1"]) == 0.0              # missed everything
assert f05_single(["S2-9"], ["S2-1"]) == 0.0        # all wrong
assert f05_single(["S2-1"], ["S2-1", "S2-2"]) == 1.25 * 0.5 / (0.25 + 0.5)  # P=1, R=0.5 -> 0.833
assert f05_single(["S2-1", "S2-1"], ["S2-1"]) == 1.0  # duplicates don't count twice

truth = {"a": ["S2-1"], "b": [], "c": ["S2-2", "S3-3"]}
pred = {"a": ["S2-1"], "c": ["S2-2"]}               # b missing -> treated as empty -> 1.0
assert abs(macro_f05(pred, truth) - (1 + 1 + 1.25 * 0.5 / 0.75) / 3) < 1e-9

rep = blocking_report({"a": ["S2-1", "S2-5"], "c": ["S3-3"]}, truth)
assert rep["pair_recall"] == 2 / 3 and rep["entity_full_recall"] == 0.5
print("all metric tests passed")

# vectorised scorer must agree with the exact one
import numpy as np, pandas as pd
from metrics import macro_f05_arrays
rng = np.random.default_rng(0)
truth = {i: [f"S2-{i}-{j}" for j in range(rng.integers(0, 4))] for i in range(300)}
q, c, y = [], [], []
for i in truth:
    for cand in truth[i] + [f"S3-x{i}-{j}" for j in range(3)]:
        q.append(i); c.append(cand); y.append(cand in truth[i])
q, y = np.array(q), np.array(y)
keep = rng.random(len(q)) < 0.6
pred = {}
for qi, ci, k in zip(q, c, keep):
    if k: pred.setdefault(qi, []).append(ci)
nt = pd.Series({i: len(v) for i, v in truth.items()})
assert abs(macro_f05_arrays(q, keep, y, nt) - macro_f05(pred, truth)) < 1e-12
print("vectorised scorer matches exact scorer")
