"""End-to-end pipeline: dataset -> cleaning -> blocking -> expansion -> features ->
two-stage LightGBM with sibling features -> output TSVs.

Usage (from code/business_entity_resolution/):
    python src/run_pipeline.py --data-dir ../../dataset --out-dir ../../output --work-dir ./work

Steps (every step caches its result in --work-dir, so a rerun resumes where it stopped)
 1. Clean all train and test records (normalize.py / translit.py).
 2. Block every S1 record against S2+S3 records with the same country label (blocking.py);
    keep the top-K candidates per S1.
 3. Pair features for all blocked pairs, train and test (featurize_all.py), on disk.
 4. Stage 0: two cross-fitted LightGBMs on those features give a first score p0 to every
    pair (out-of-fold on train, average of both models on test).
 5. More candidates (union.py):
    - two-hop expansion (expand.py): records sharing an exact name / phonetic / address key
      with an S1's confident candidates;
    - combined-token blocking pass (blocking.py types "xw"): house number x phonetic name
      word and street word x phonetic name word, top-10 per S1.
    Decoy features (extra_features.py: legal-form conflict, extra name words, house-number
    gap) are added for every candidate pair.
 6. Stage 1: two cross-fitted LightGBMs on the full candidate set -> p1.
 7. Stage 2, on pairs with p1 >= P1_MIN only (99.98% of true pairs): union features +
    competition features on p1 (twostage.py) + sibling-agreement features (siblings.py) ->
    a second LightGBM trained on all training S1s -> p2 (other pairs: 0).
    Steps 6-7 run once per entry of CASCADES: with a share > 0, that share of train S1s is
    left out while training (hidden_world.py), because ~40% of test S2/S3 records have no S1
    in the test file; the final p2 is the average over the cascades.
 8. Decision: per S1, the candidate set with the highest expected F0.5 (decide.py); then each
    S2/S3 record is kept only for the S1 that scores it highest (one-to-one).
 9. Write output/candidate_pairs.tsv (exactly the pairs the final stage-2 models scored: the
    candidates that passed the stage-1 filter p1 >= P1_MIN in at least one cascade) and
    output/matching_results.tsv (one row per test S1, empty when no match).
All randomness is seeded (42); no external data, APIs or network access are used.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import model
from blocking import block
from data_io import load_ground_truth, write_id_lists
from decide import expected_f_decision
from experiment import FEATURE_NAMES, SHIFT, true_pair_keys
from featurize_all import featurize_all
from prepare import CLEAN_VERSION, prepare
from siblings import SIB_FEATURES, sibling_features
from twostage import STAGE2_FEATURES, stage2_features
from hidden_world import HiddenWorldX, hidden_s1_set
from union import UNION_FEATURES, X_K, build_union, ensure_extra_features, load_union

# ---- settings chosen on the validation split (see Documentation_template.md) ----
K = 30                       # blocking candidates per S1
K_BLOCK = 50                 # candidates kept by blocking (cached; K <= K_BLOCK)
MAX_DF = 1000                # blocking ignores tokens found in more pool records than this
TOKEN_TYPES = set("abcdgknq")
X_TYPES = set("wx")          # combined-token pass: number x name key, street word x name key
N_FOLD = 400_000             # train S1 entities per cross-fitting fold
STAGE0_ROUNDS = 800
STAGE1_ROUNDS = 1500
STAGE2_ROUNDS = 5000
STAGE2_LEAVES = 127
# one model cascade per entry: (share of train S1s hidden while training stages 1-2, seed of the
# hidden set, cache tag); the final score is the average of the cascades
CASCADES = ((0.0, None, "x"), (0.17, 11, "h"))
P1_MIN = 1e-3                # stage 2 is trained on / applied to pairs with p1 >= P1_MIN
ALPHA, GAMMA = 0.9, 1.5      # expected-F0.5 decision parameters (tuned on validation, round 7 ensemble)
SEED = 42
PRED_CHUNK = 2_000_000


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


def get_pairs(clean, work, split):
    path = os.path.join(work, f"{split}_pairs_{CLEAN_VERSION}{''.join(sorted(TOKEN_TYPES))}.parquet")
    if not os.path.exists(path):
        q_rows = np.flatnonzero(clean.src.values == 1)
        block(clean, q_rows, k=K_BLOCK, max_df=MAX_DF, types=TOKEN_TYPES, log=log).to_parquet(path, index=False)
    return pd.read_parquet(path, filters=[("brank", "<", K)])


def get_xpairs(data_dir, work, split):
    """Combined-token blocking pass (house number x name key, street word x name key)."""
    path = os.path.join(work, f"{split}_pairs_{CLEAN_VERSION}{''.join(sorted(X_TYPES))}.parquet")
    if not os.path.exists(path):
        clean = prepare(data_dir, split, work)
        q_rows = np.flatnonzero(clean.src.values == 1)
        block(clean, q_rows, k=X_K, max_df=MAX_DF, types=X_TYPES, log=log).to_parquet(path, index=False)
    return pd.read_parquet(path)


def get_features(data_dir, work, split):
    """Returns (X memmap, q, c, y) for every blocked candidate pair of the split."""
    fdir = os.path.join(work, f"featall_{split}_K{K}")
    if not os.path.exists(os.path.join(fdir, "all_X.npy")):
        clean = prepare(data_dir, split, work)
        pairs = get_pairs(clean, work, split)
        log(f"{split}: {len(pairs):,} candidate pairs for {int((clean.src.values == 1).sum()):,} S1s")
        y = None
        if split == "train":
            idx = pd.Index(clean.entity_id.to_numpy(dtype=object))
            y = np.isin(pairs.q.values.astype(np.int64) * SHIFT + pairs.c.values,
                        true_pair_keys(idx, load_ground_truth(data_dir, work)))
            del idx
        featurize_all(clean, pairs, fdir, y, log)
        del clean, pairs
    X = np.load(os.path.join(fdir, "all_X.npy"), mmap_mode="r")
    qcy = np.load(os.path.join(fdir, "all_qcy.npy"))
    return X, qcy[:, 0], qcy[:, 1], qcy[:, 2].astype(bool)


def predict_rows(booster, X, rows):
    out = np.empty(len(rows), np.float32)
    for s in range(0, len(rows), PRED_CHUNK):
        out[s:s + PRED_CHUNK] = model.predict(booster, X[rows[s:s + PRED_CHUNK]])
    return out


class Stack:
    """Row-indexable [base features | extra arrays] without materialising everything."""
    def __init__(self, X, *extra):
        self.X, self.extra = X, extra

    def __getitem__(self, rows):
        return np.hstack([np.asarray(self.X[rows])] + [e[rows] for e in self.extra])


class SubStack:
    """Like Stack, but only for the pairs kidx: row r is pair kidx[r]; extra arrays are
    already restricted to kidx."""
    def __init__(self, X, kidx, *extra):
        self.X, self.kidx, self.extra = X, kidx, extra

    def __getitem__(self, rows):
        return np.hstack([np.asarray(self.X[self.kidx[rows]])] + [np.asarray(e[rows]) for e in self.extra])


def cross_fit(name, work, Xtr, qtr, ytr, Xte, n_te, folds, names, rounds):
    """Two fold models -> out-of-fold scores on train, averaged scores on test (cached)."""
    ptr_path, pte_path = os.path.join(work, f"{name}_p_train.npy"), os.path.join(work, f"{name}_p_test.npy")
    if os.path.exists(ptr_path) and os.path.exists(pte_path):
        return np.load(ptr_path), np.load(pte_path)
    split_es = lambda qs: (qs[len(qs) // 10:], qs[: len(qs) // 10])
    ptr = np.zeros(len(qtr), np.float32)
    ntr = np.zeros(len(qtr), np.int8)
    pte = np.zeros(n_te, np.float32)
    for k in ("A", "B"):
        mpath = os.path.join(work, f"{name}_{k}.txt")
        if os.path.exists(mpath):
            import lightgbm as lgb
            b = lgb.Booster(model_file=mpath)
        else:
            tr, es = split_es(folds[k])
            b = model.train_rows(Xtr, ytr, np.flatnonzero(np.isin(qtr, tr)), np.flatnonzero(np.isin(qtr, es)),
                                 names, rounds=rounds, params=model.PARAMS_FAST)
            b.save_model(mpath)
        target = np.flatnonzero(~np.isin(qtr, folds[k]))
        ptr[target] += predict_rows(b, Xtr, target)
        ntr[target] += 1
        pte += predict_rows(b, Xte, np.arange(n_te)) / 2
        log(f"{name} model {k}: {b.num_trees()} trees; scored train + test")
    ptr /= np.maximum(ntr, 1)
    np.save(ptr_path, ptr)
    np.save(pte_path, pte)
    return ptr, pte


def train_and_score(data_dir, work, hide_share=0.0, hide_seed=None, tag="x"):
    """Returns (q, c, p2, scored) for every test candidate pair: scored = indices of the pairs
    that passed the stage-1 filter and were scored by stage 2 (p2 = 0 elsewhere)."""
    Xtr0, qtr0, ctr0, ytr0 = get_features(data_dir, work, "train")
    Xte0, qte0, cte0, _ = get_features(data_dir, work, "test")
    log(f"blocked pairs: train {len(qtr0):,}, test {len(qte0):,}")
    s1 = np.random.default_rng(SEED).permutation(np.unique(qtr0))
    folds = {"A": s1[:N_FOLD], "B": s1[N_FOLD:2 * N_FOLD]}

    # stage 0 -> seeds for the expansion
    p0tr, p0te = cross_fit("stage0", work, Xtr0, qtr0, ytr0, Xte0, len(qte0), folds, FEATURE_NAMES, STAGE0_ROUNDS)

    # candidates = blocked ∪ two-hop expansion ∪ combined-token pass, + union features
    udir = {s: os.path.join(work, f"union2_{s}") for s in ("train", "test")}
    for split, (X0, q0, c0, p0) in (("train", (Xtr0, qtr0, ctr0, p0tr)), ("test", (Xte0, qte0, cte0, p0te))):
        if not os.path.exists(os.path.join(udir[split], "qcy.npy")):
            xpairs = get_xpairs(data_dir, work, split)
            clean = prepare(data_dir, split, work)
            tk = None
            if split == "train":
                tk = true_pair_keys(pd.Index(clean.entity_id.to_numpy(dtype=object)), load_ground_truth(data_dir, work))
            build_union(clean, X0, q0, c0, p0, K, udir[split], xpairs, true_keys=tk, log=log)
            del clean, tk, xpairs
        ensure_extra_features(prepare(data_dir, split, work), udir[split], log)
    Xtr, qtr, ctr, ytr = load_union(Xtr0, udir["train"])
    Xte, qte, cte, _ = load_union(Xte0, udir["test"])
    log(f"candidate pairs: train {len(qtr):,}, test {len(qte):,}")

    # train stages 1-2 in the "hidden world" (hidden_world.py): a share of train S1s is left
    # out, so their S2/S3 records are ownerless, as ~40% of test records are
    if hide_share > 0:
        hidden = hidden_s1_set(np.unique(qtr), hide_share, hide_seed)
        Xtr = HiddenWorldX(Xtr, udir["train"], prepare(data_dir, "train", work), qtr, ctr, hidden)
        qtr, ctr, ytr = qtr[Xtr.rows], ctr[Xtr.rows], ytr[Xtr.rows]
        s1 = np.random.default_rng(SEED).permutation(np.unique(qtr))
        folds = {"A": s1[:N_FOLD], "B": s1[N_FOLD:2 * N_FOLD]}
        log(f"hidden world: {len(hidden):,} train S1s hidden; {len(qtr):,} train pairs remain")

    # stage 1 on the full candidate set
    p1tr, p1te = cross_fit(f"stage1{tag}", work, Xtr, qtr, ytr, Xte, len(qte), folds, UNION_FEATURES, STAGE1_ROUNDS)

    # stage 2 works only on pairs with p1 >= P1_MIN (99.98% of true pairs, ~13% of rows), so it
    # can learn from every training S1; the remaining pairs keep score 0 (never matched).
    # Competition and sibling features are computed on the kept pairs: dropped pairs sit at the
    # bottom of every ranking, so the features are (up to < P1_MIN) the same, at a fraction of the RAM.
    kept, S2, sib = {}, {}, {}
    for split, (q, c, p) in (("train", (qtr, ctr, p1tr)), ("test", (qte, cte, p1te))):
        kidx = np.flatnonzero(p >= P1_MIN)
        kept[split] = kidx
        S2[split] = stage2_features(q[kidx], c[kidx], p[kidx])
        path = os.path.join(work, f"sib{tag}_{split}.npy")
        if not os.path.exists(path):
            np.save(path, sibling_features(prepare(data_dir, split, work), q[kidx], c[kidx], p[kidx]))
        sib[split] = np.load(path)
        log(f"{split}: stage-2 pairs {len(kidx):,} of {len(q):,}; competition + sibling features ready")

    names = UNION_FEATURES + STAGE2_FEATURES + SIB_FEATURES
    mpath = os.path.join(work, f"stage2{tag}.txt")
    if os.path.exists(mpath):
        import lightgbm as lgb
        b2 = lgb.Booster(model_file=mpath)
    else:
        kidx = kept["train"]
        XS = SubStack(Xtr, kidx, S2["train"], sib["train"])
        qk = qtr[kidx]
        s1 = np.random.default_rng(SEED).permutation(np.unique(qtr))
        es = s1[: len(s1) // 20]
        r_es = np.flatnonzero(np.isin(qk, es))
        r_tr = np.flatnonzero(~np.isin(qk, es))
        log(f"stage-2 training rows: {len(r_tr):,} (+{len(r_es):,} early-stopping)")
        b2 = model.train_rows(XS, ytr[kidx], r_tr, r_es, names, rounds=STAGE2_ROUNDS,
                              params=dict(model.PARAMS, num_leaves=STAGE2_LEAVES))
        b2.save_model(mpath)
        del XS, qk
    log(f"stage-2 model: {b2.num_trees()} trees")
    kidx = kept["test"]
    p2 = np.zeros(len(qte), np.float32)
    p2[kidx] = predict_rows(b2, SubStack(Xte, kidx, S2["test"], sib["test"]), np.arange(len(kidx)))
    np.save(os.path.join(work, f"stage2{tag}_p_test.npy"), p2)
    log(f"stage-2 scored {len(kidx):,} test pairs")
    return qte, cte, p2, kidx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--work-dir", default="work")
    a = ap.parse_args()
    os.makedirs(a.work_dir, exist_ok=True)

    p, scored = None, None
    for share, seed, tag in CASCADES:
        q, c, ph, kidx = train_and_score(a.data_dir, a.work_dir, share, seed, tag)
        p = ph / len(CASCADES) if p is None else p + ph / len(CASCADES)
        if scored is None:
            scored = np.zeros(len(q), bool)
        scored[kidx] = True
        log(f"cascade {tag} (hide share {share}) done")
    keep = expected_f_decision(q, p, ALPHA, GAMMA)
    # one-to-one: a S2/S3 record belongs to at most one S1 -> keep it only for its best S1
    cmax = np.zeros(int(c.max()) + 1, np.float32)
    np.maximum.at(cmax, c, p)
    keep &= p >= cmax[c]

    clean = prepare(a.data_dir, "test", a.work_dir)
    ids = clean.entity_id.to_numpy(dtype=object)
    s1_ids = ids[clean.src.values == 1]
    # candidate_pairs.tsv = the pairs the final (stage-2) models scored, best first per S1;
    # every kept match has p > 0 and is therefore among them
    assert not (keep & ~scored).any()
    r = np.flatnonzero(scored)
    r = r[np.lexsort((-p[r], q[r]))]
    cand, match = {}, {}
    for qi, ci, k in zip(ids[q[r]], ids[c[r]], keep[r]):
        cand.setdefault(qi, []).append(ci)
        if k:
            match.setdefault(qi, []).append(ci)
    write_id_lists(os.path.join(a.out_dir, "candidate_pairs.tsv"), s1_ids, cand, "candidate_entity_ids")
    write_id_lists(os.path.join(a.out_dir, "matching_results.tsv"), s1_ids, match, "matched_entity_ids")
    log(f"wrote {len(s1_ids):,} rows; {len(r):,} candidate pairs scored by the final models "
        f"({len(r) / len(s1_ids):.2f} per S1; {len(q):,} before the stage-1 filter); {int(keep.sum()):,} matches; "
        f"{len(s1_ids) - len(match):,} S1s with no match")
    country = clean.country.to_numpy(dtype=object)[clean.src.values == 1]
    got = pd.Series([s in match for s in s1_ids])
    log("share of S1s with >=1 match by country: " + str(got.groupby(country).mean().round(3).to_dict()))


if __name__ == "__main__":
    main()
