# Business Entity Resolution: reproducible pipeline

This pipeline regenerates `output/matching_results.tsv` and `output/candidate_pairs.tsv` from the challenge dataset. It uses only the provided files: no internet, no APIs, and no external data. The only model is LightGBM (MIT license), a gradient-boosted tree model far below the 8B-parameter limit.

## 1. Environment

Python 3.10 (tested on Windows 11, 16 cores, 23 GB RAM).

```bash
cd code/business_entity_resolution
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Data layout

The script expects the challenge folder layout:

```
dataset/
  train/train_source1.tsv  train_source2.tsv  train_source3.tsv  train_ground_truth.tsv
  test/test_source1.tsv    test_source2.tsv   test_source3.tsv
```

## 3. Run everything (single entry point)

From `code/business_entity_resolution/`:

```bash
python src/run_pipeline.py --data-dir ../../dataset --out-dir ../../output --work-dir ./work
```

What it does:

| Step | Module | Description |
|---|---|---|
| data | `data_io.py` | Reads the TSVs (tab-separated, no quoting, strings only) and caches them as Parquet in `work/`. |
| cleaning | `normalize.py`, `translit.py`, `prepare.py` | Lowercases text, strips accents, expands abbreviations and removes noise. Transliterates Indic scripts using `unicodedata` names, and builds phonetic keys. |
| blocking | `blocking.py` | Uses rare-token TF-IDF cosine similarity within each country label and keeps the top 30 S2/S3 records per S1. |
| features | `features.py`, `featurize_all.py` | Computes string and number similarity, blocking-rank and reverse-rank features, and name rarity, for all blocked pairs. |
| stage 0 | `model.py` | Two cross-fitted LightGBM models give every blocked pair a first score. |
| more candidates | `expand.py`, `blocking.py`, `union.py` | Two-hop expansion (records sharing an exact name, phonetic or address key with an S1's confident candidates) plus a combined-token blocking pass (house number x name, street word x name; top 10 per S1). |
| decoy features | `extra_features.py` | Legal-form conflict (SARL vs SAS, LLC vs Inc), words on one side only, house-number gap, for every candidate pair. |
| stage 1 | `model.py` | Two cross-fitted LightGBM models on the full candidate set. |
| stage 2 | `twostage.py`, `siblings.py` | Competition and sibling-agreement features on pairs with stage-1 score >= 0.001, then a second LightGBM trained on all training S1s. |
| learned filter | `run_pipeline.py` | Only pairs with stage-1 score >= 0.001 go to stage 2 (6 per S1 on test, from ~39); `candidate_pairs.tsv` is exactly this set. |
| hidden-world cascade | `hidden_world.py` | Stages 1-2 are trained a second time with 17% of train S1s left out (their records become ownerless, as on test); the two cascades' test probabilities are averaged. |
| decision | `decide.py` | Picks the expected-F0.5-optimal match list per S1, then one-to-one assignment. |
| output | `run_pipeline.py` | Writes both TSVs, with exactly one row per test S1 entity. |

Validate the output (stdlib only):

```bash
cd ../..    # the folder that contains dataset/ and output/
python utils/validate_submission.py --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv --test-dir dataset/test
```

## 4. Runtime and resources

A full run from scratch takes about 6 hours (the hidden-world cascade adds ~80 min) on a 16-core laptop (cleaning ~4 min, blocking ~25 min + combined-token pass ~13 min, features ~65 min, stage 0 ~16 min, expansion + combined-token pairs + decoy features ~30 min, stage 1 ~45 min, stage 2 + decision ~30 min). It ran on a machine with 23 GB of RAM and needs about 50 GB of free disk for `work/`. Every step caches its result in `work/`, so an interrupted run resumes where it stopped. All random choices use seed 42, and LightGBM runs with `deterministic=True`.

## 5. Validation experiments (optional)

`union2_experiment.py`, `union3_experiment.py` and `ens_eval.py` reproduce the final validation numbers (macro F0.5 0.9816; 0.9806 in the hidden world). `split.py`, `metrics.py`, `experiment.py`, `stage2_experiment.py`, `sib_experiment.py`, `expand_eval.py` and `union_experiment.py` reproduce the earlier rounds in the documentation. They hold out 20% of train S1 entities and score them with the exact macro F0.5 formula (`python src/test_metrics.py` checks the scorer).
