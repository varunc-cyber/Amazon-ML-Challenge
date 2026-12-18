# ML Challenge 2026: Business Entity Resolution Solution

**Team Name:** Vertex Vision  
**Team Members:** _[add team member names]_  
**Submission Date:** 27 September 2026

---

## 1. Executive Summary

1. We generate candidates in three complementary ways, all inside each country label:
   - rare-token TF-IDF cosine similarity;
   - a **two-hop expansion**: a record that shares an exact name, phonetic key or address with an S1's confident candidates is added too;
   - a **combined-token pass**: tokens such as "house number × phonetic name word" are rare even when the number and the word are each common, so they find true matches that plain blocking ranks too low.
2. A cascade of cross-fitted LightGBM models scores every (S1, candidate) pair. Beyond string features it uses:
   - **decoy features**: legal-form conflicts (SARL vs SAS, LLC vs Inc), extra name words and house-number gaps, which reveal look-alike businesses;
   - **competition features**: every S2/S3 record belongs to at most one S1;
   - **sibling-agreement features**: how similar a candidate is to the S1's other confident matches.
3. Each S1's match list maximises its expected F0.5.
4. A learned filter (the stage-1 model) keeps only candidates with probability ≥ 0.001 for the final model: **6.0 candidates per S1** on test (from 38.8), with no measurable loss of true matches on validation.
5. The test file lacks the S1 record of many businesses whose S2/S3 records are present (about 40% of test records are claimed by no S1, against 29% in train). We therefore train a second cascade in a **"hidden world"** where 17% of train S1s are left out, and average the two cascades.

A transliteration of all Indic scripts built only on Python's `unicodedata` character names lets names like "सिस्टम्स" and "Systems" meet, with no external model or data.

Validation macro F0.5 is **0.9816** on the held-out S1 entities (0.9806 in the test-like hidden world); the baseline scored 0.9472. Our leaderboard submissions scored 0.949 (validation 0.9627), 0.954 (validation 0.9674), 0.970 (validation 0.9817) and **0.971** (final design, validation 0.9816 / 0.9806 hidden world).

---

## 2. Methodology

### 2.1 Problem Analysis

We explored the full training set: 2,206,821 S1 records, 5,034,616 S2 records, 5,285,603 S3 records and the ground truth. Key findings:

- **Singletons:** 5.6% of S1 entities have no match, at the same rate in the US and India. Each one is worth a full 1.0 if we predict an empty list.
- **Match counts:** non-singletons have 1–11 matches (mean 3.7), coming from both S2 and S3.
- **One owner per record:** no S2/S3 record is matched to more than one S1. About 26% of S2/S3 records match nothing and act as distractors.
- **Country:** true pairs always shared the same country label in a 300,000-entity sample, so candidates are searched only within the same label. The label is treated as an open string, so the unseen `France` simply forms its own block.
- **No shortcuts:** file order and ID numbers carry no information. A true S1's matches lie a median of about 834,000 rows apart in the S2 file, and the rank correlation between S1 and S2 IDs is about 0.
- **Name noise:**
  - typos ("Bragnk", "Priveti")
  - accents ("Páinting")
  - junk prefixes and suffixes ("***", "#", "M/s", "(ID: 69194)", "formerly:")
  - repeated or reordered words
  - legal-suffix variants (Pvt/Private, Ltd/[LIMITED], L.L.C.)
  - glued names ("#akhileshbank")
- **Indic scripts:** 5–10% of S2/S3 names are fully written in Devanagari, Tamil, Gujarati, Telugu, Gurmukhi and other Indic scripts ("குஜராத் இன்ஃப்ரா எல்எல்பி" = "Gujarat Infra LLP"). S1 names are always Latin. Some Latin names are phonetic respellings ("Apeks Haspitaliti Prevet Limited").
- **Address noise:**
  - reordered components
  - `NULL` filler
  - St/Street/"Saint" swaps
  - state names written in full, abbreviated, or in native script (MP / Madhya Pradesh / मध्य प्रदेश)
  - number ranges ("46391-46393")
  - digits split or dropped by noise ("416" / "4 16", "1660" / "166")
  - noisy ordinals ("55rd")
  - about 3% empty addresses
- **Siblings resemble each other:** a business's own S2/S3 records often resemble each other more than they resemble the S1 record. For example, an Indic-script record with an empty address may share its exact name with another record of the same business. Of the true pairs our blocking missed, 64% were very similar to a sibling that blocking did find.
- **Blocking misses are often "easy" pairs.** Many true pairs still missing after expansion share the house number and a (misspelled) name word with the S1, e.g. "Vision Care, 1400 Ameron Drive" vs "Vision Care, 1400 Amerno Drive". The number alone is found in thousands of records and is dropped by the rare-token rule, so the pair ranked below the top 30.
- **Look-alike businesses (decoys):** many non-matching candidates repeat the S1's name with a *different legal form* ("Petit Maison SARL" vs "Petit Maison SAS"), an *extra word* ("X Holding", "X Groupe") or a *neighbouring house number* (35 vs 38 on the same street). On uncertain validation pairs (0.05 < p < 0.95), pairs whose legal forms conflict are true matches only 0.2% (India) / 1.3% (US) of the time, against 30–58% for other pairs.
- **Absent S1 records on test:** test has 5.5–5.8 S2/S3 records per S1, train 4.7. Only 57–61% of test S2/S3 records are claimed by any S1 (stage-1 score ≥ 0.5), against 71% in train, in all three countries. So many test records belong to a business whose S1 record is not in the file. Such a record has no S1 of its own competing for it, which the training data never shows: on validation, hiding 25% of S1s doubles the loss from false merges (0.0022 → 0.0048).
- **France** (test only) uses French street vocabulary ("R." = rue, "bd", "allée") and legal forms (SARL, SAS, SASU, SCI, EURL, SNC). Its look-alikes are denser: on test, French S1s have 0.86 uncertain candidates (0.1 < p1 < 0.9) each, against 0.53 (India) and 0.47 (US).

### 2.2 Solution Strategy

**Approach Type:** Blocking + two-hop expansion + combined-token blocking + cascaded cross-fitted gradient-boosted classifiers + expected-F0.5 decision rule.

**Core Innovation:**

1. Rule-free transliteration of every Indic script from Unicode character names, plus a phonetic consonant skeleton shared by Latin and romanised text.
2. Two-hop candidate expansion from confident candidates, which recovers true matches that look nothing like the S1 record but look like its other records.
3. Combined-token blocking (house number × phonetic name word, street word × phonetic name word), which recovers true matches whose individual tokens are too common for rare-token blocking.
4. Decoy features that expose look-alike businesses: legal-form conflict, words present on only one side, house-number gap.
5. Competition features on out-of-fold model scores: how strongly this S1 is preferred for the candidate over every other S1 that also retrieved it.
6. Sibling-agreement features: the candidate compared with the S1's other confident matches.
7. A per-entity decision that picks the top-j candidates maximising the expected value of the F0.5 formula itself.
8. Hidden-world training: a second model cascade trained with 17% of train S1s left out (their S2/S3 records stay as ownerless look-alikes, as on test), averaged with the normal cascade.

Validation protocol: we hold out 20% of train S1 entities (441,365), stratified by country and match count and split by entity, never by pair. S2/S3 are not split, so held-out entities compete against the full pool, exactly as at test time. Our `macro_f05` scorer implements the problem statement's formula (including the singleton rule) and is unit-tested against the README example (0.714). Decision parameters are tuned on one half of the validation entities and reported on the other half.

---

## 3. Candidate Generation (Blocking)

**Cleaning** (`normalize.py`, `translit.py`):
- NFKD normalisation and accent removal with `unicodedata` (we deliberately avoid the GPL `unidecode`)
- lowercase; `&` → "and"; M/s, ID tags and URLs removed; spaced initials joined ("l l c" → "llc")
- ordinals normalised ("55th"/"55rd"/"fifteenth" → "55"/"15"); leading zeros removed from numbers
- one mixed English / French / Indian abbreviation table applied to every record, so no rule depends on the country
- repeated words deduplicated
- legal and stop words removed to form a "core" name; phonetic keys also catch misspellings like "prevet"
- Indic words romanised

**Step 1: rare-token TF-IDF blocking** (`blocking.py`). Each record becomes a bag of prefixed tokens:
- core name words
- the glued core name ("akhileshbank")
- phonetic keys of name words (these meet transliterated names)
- character 4-grams of the glued name (these survive typos)
- address words
- adjacent address word pairs ("309_main")
- numbers
- glued digit strings ("4 16" == "416")

Tokens are hashed (2^24 buckets) and weighted by IDF. Tokens found in more than 1,000 pool records are dropped. Every S1 is compared by cosine similarity only with S2/S3 records of the same country label, and keeps its top K = 30, using a chunked sparse matrix product, so we never build all pairs.

**Step 2: two-hop expansion** (`expand.py`, `union.py`):
1. A first cross-fitted model ("stage 0") scores the blocked pairs.
2. For each S1, its top-5 candidates with probability ≥ 0.5 become seeds.
3. Every other pool record that shares an exact key with a seed becomes a new candidate. The keys are: same country + same sorted core-name tokens; same country + same phonetic key; or same country + the same full address (only long addresses).
4. Key groups larger than 30 records are skipped (generic names, big buildings). Each S1 gets at most 20 new candidates, preferring records linked by more seeds or keys.

**Step 3: combined-token pass** (`blocking.py`, token types `x` and `w`). The same blocking engine is run a second time with only two kinds of combined tokens:
- `x`: each of the first three house numbers × each phonetic name word ("x:1400_vsn" for "Vision … 1400 …")
- `w`: each address word of 4+ letters × each phonetic name word ("w:ameron_vsn")

A house number or a street word is common, and so is a name word, but the pair is rare, so it survives the 1,000-record limit. Phonetic keys tolerate typos in the name. Each S1 keeps its top 10. Pairs already found by steps 1–2 keep their features and gain the pass's score and rank as features.

**Step 4: learned filter** (stage 1 of the matching cascade, `run_pipeline.py`). Steps 1–3 give 38.8 candidates per S1 on test. A LightGBM model on the pair features (stage 1, section 4) scores all of them, and only pairs with probability ≥ 0.001 in at least one of the two cascades go on to the final model. Measured on validation (normal cascade):

| Stage-1 threshold | Candidates per S1 | Pair recall | Ceiling F0.5 |
|---|---|---|---|
| none (steps 1–3 only) | 39.4 | 0.9767 | 0.9921 |
| 0.0001 | 6.7 | 0.9767 | 0.9921 |
| **0.001 (chosen)** | **5.3** | **0.9766** | **0.9921** |
| 0.003 | 4.8 | 0.9763 | 0.9920 |
| 0.01 | 4.2 | 0.9752 | 0.9916 |

`candidate_pairs.tsv` is exactly the set of pairs the final (stage-2) models score, as the problem statement asks for when a pipeline has several filtering stages. Every predicted match is in it.

**Scaling.** No step compares all pairs:
- blocking is a sparse product restricted to shared rare tokens, per country label, in chunks of S1 records;
- the expansion is a hash join on exact keys, with groups capped at 30 records;
- the combined-token pass is the same sparse product;
- the stage-1 filter is linear in the number of candidates.

The work grows roughly linearly with the number of records (about 40 candidates per S1 before the filter, 6 after).

**Candidate pairs generated:**
- Test, steps 1–3: 51,961,658 blocked + 6,247,993 expansion + 9,059,578 combined-token pairs = 67,269,229 pairs for 1,732,544 S1 records (US 663,106, India 809,986, France 259,452).
- Test, after the learned filter (= `candidate_pairs.tsv`): **10,414,594 pairs, 6.01 per S1**. The reduction ratio against all S1 × (S2 ∪ S3) pairs is about 0.9999994.
- Train: 66,150,973 blocked + 7,613,010 expansion + 13,318,786 combined-token pairs = 87,082,769.

**How we ensured true matches were not lost:** we measured every change on validation S1s, tracking pair recall and the ceiling F0.5 (a perfect model on the candidates). We kept only changes that raised the ceiling at an acceptable cost:

| Candidate-generation variant | Extra pairs per S1 | Pair recall | Ceiling F0.5 |
|---|---|---|---|
| Name words + address words/pairs + numbers, K = 30 (5% sample) | | — | 0.9750 |
| + transliteration and ordinal cleaning (5% sample) | | — | 0.9768 |
| + phonetic keys, glued digits, name 4-grams, K = 30 (full validation) | | 0.9447 | 0.9801 |
| + two-hop expansion | +3.4 | 0.9558 | 0.9829 |
| + combined-token pass, top 5 | +1.4 | 0.9719 | 0.9909 |
| **+ combined-token pass, top 10 (chosen)** | **+6.0** | **0.9767** | **0.9921** |
| + combined-token pass, top 20 | +15.8 | 0.9783 | 0.9926 |
| Rejected: K = 50 instead of 30 (on top of expansion) | +19.8 | 0.9631 | 0.9858 |

The combined-token pass recovers about half of the true pairs that the rest of the pipeline missed. That is 3 times the ceiling gain of K = 50, with less than a third of the pairs.

---

## 4. Matching Model

**Pair features (58):**

- **Name** (on the cleaned core name):
  - rapidfuzz `ratio`, `token_sort_ratio`, `token_set_ratio` and `partial_ratio`
  - Jaro–Winkler similarity
  - full-name ratio and glued-name ratio
  - token Jaccard; first-token equality
  - lengths
  - "candidate name was Indic script" flag
- **Phonetic** (transliteration-aware): ratio, token-set ratio and Jaccard of the phonetic keys.
- **Address:**
  - ratio, token-set ratio, partial ratio and token Jaccard
  - "empty address" flag and length
- **Numbers:**
  - Jaccard; shared count; share of each side's numbers found on the other side
  - first-number equality; glued-digit equality
  - fuzzy number similarity, including the ratio of the first numbers and a prefix/suffix test (1660 vs 166)
- **Blocking and competition** (recomputed on the full candidate set):
  - blocking cosine; rank; score relative to the S1's best; number of candidates
  - reverse rank among all S1s that retrieved the candidate
  - score relative to the candidate's best S1; how many S1s retrieved it
  - margin over the runner-up S1
- **Name rarity:** how many S1 records, and how many S2/S3 records, in the same country share the exact core name.
- **Candidate origin:** candidate source (S2/S3); "added by expansion" flag and number of expansion links; "found only by the combined-token pass" flag; the combined-token cosine and rank of the pair.
- **Decoy features** (`extra_features.py`, 9):
  - whether each side has a legal-form word; legal forms equal; legal forms **conflict** (both present, nothing shared)
  - core-name words on one side only (each direction), and the same on phonetic keys
  - log of the gap between the first house numbers

Country is deliberately **not** a feature, and every word list is applied to every record. The model therefore behaves identically for a label it has never seen.

**Stage-2 competition features (10), on the stage-1 probability p1:**
- p1 itself
- its rank within the S1, its ratio to the S1's best p1, the S1's best and runner-up p1, and the number of the S1's candidates with p1 > 0.5
- its rank among all S1s competing for the candidate, the best p1 any **other** S1 gives it, the margin over that, and how many S1s give it p1 > 0.5

**Stage-2 sibling-agreement features (8):** siblings are the S1's other candidates with p1 ≥ 0.5 (up to 5). The features are:
- how many siblings there are
- the best name, phonetic-key and address similarity to any sibling
- the name similarity weighted by the sibling's p1
- whether the candidate has exactly a sibling's address or first number
- the best sibling p1

A record with an empty address but the same (maybe Indic-script) name as a confident sibling becomes an easy yes. A same-address record whose name matches no sibling becomes an easy no.

**Model type:** LightGBM binary classifiers (MIT license), cascaded and cross-fitted.
- **Stages 0 and 1:** each fold model is trained on a disjoint set of 400,000 train S1 entities. Train pairs are always scored by the model of the other fold (out-of-fold); test pairs get the average of both.
- **Stage 2:** trained only on pairs with p1 ≥ 0.001. These keep 99.98% of true pairs but only about 13% of rows, so stage 2 can learn from **every** training S1 (11.1 million rows) instead of 400,000 S1s. Pairs below 0.001 get score 0 and are never matched.

| Stage | Input features | Settings | Trees |
|---|---|---|---|
| Stage 0 (seeds for expansion) | 44 pair features on blocked pairs | learning rate 0.1, 127 leaves | 797 / 792 |
| Stage 1 | 58 pair features on the full candidate set | learning rate 0.1, up to 1,500 trees, early stopping | 1,035 / 966 |
| Stage 2 | 58 + 10 competition + 8 sibling features | learning rate 0.05, 127 leaves, up to 3,000 (normal) / 5,000 (hidden world) trees, early stopping | 2,993 / 2,537 |

**Two cascades, averaged** (`hidden_world.py`): stages 1 and 2 are trained twice.
- **Normal cascade:** as described above.
- **Hidden-world cascade:** 17% of train S1 entities (375,159) are left out before stage 1. Their candidate pairs are dropped, their S2/S3 records stay in the pool without an owner, and every feature that depends on the set of S1s is recomputed without them: reverse-rank group features, S1 name-rarity counts, competition features. 17% brings train to the test's share of claimed records (71% × 0.83 ≈ 59%). Stage 1 has 1,096 / 1,110 trees and stage 2 has 2,537 trees.
- The final probability of a test pair is the average of both cascades' stage-2 probabilities. Test is scored in the normal way: all test S1s are present.

Early stopping always uses a held-out slice of train entities, never the validation set. All models use seed 42 and `deterministic=True`. Each model has at most a few thousand trees with at most 127 leaves, a few million split and leaf values in total, far below the 8B-parameter limit.

**Threshold selection method:** we optimise F0.5 directly per S1, instead of a single global threshold. With the S1's candidates sorted by p, keeping the top j gives expected F ≈ 1.25·Σᵢ≤ⱼ pᵢ / (j + 0.25·α·Σ p). Keeping nothing gives expected F ≈ γ·Π(1 − pᵢ), the probability of being a singleton. We pick the best j (0 allowed). Then each S2/S3 record is kept only for the S1 that gives it the highest probability (one-to-one). For the averaged model, every α in {0.8, 0.9, 1.0, 1.1} and γ in {1, 1.5, 2} scores within 0.0001 on validation in both worlds; we use α = 0.9 and γ = 1.5 (0.9816 normal, 0.9806 hidden world).

---

## 5. Results & Error Analysis

All scores are **validation** estimates on 441,365 held-out train S1 entities (US and India). Test labels are not available.

| Step | Ceiling | Macro F0.5 |
|---|---|---|
| Baseline: simple cleaning, rare-token blocking, 34 features, single LightGBM, threshold 0.65 | 0.9753 | 0.9472 |
| + transliteration, ordinals, phonetic / glued-digit / 4-gram blocking tokens, phonetic, fuzzy-number and rarity features | 0.9801 | 0.9606 |
| + two-stage model with competition features on out-of-fold scores | 0.9801 | 0.9623 |
| + expected-F0.5 per-entity decision (**leaderboard: 0.949**) | 0.9801 | 0.9627 |
| + sibling-agreement features | 0.9801 | 0.9648 |
| + two-hop candidate expansion, stage 1 retrained with more trees, decision re-tuned (**leaderboard: 0.954**) | 0.9829 | 0.9674 |
| + combined-token blocking pass and decoy features (stage 1 alone, threshold) | 0.9921 | 0.9771 |
| + stage 2 as before (400,000 S1s), expected-F0.5 decision | 0.9921 | 0.9810 |
| + stage 2 trained on all training S1s (**leaderboard: 0.970**) | 0.9921 | 0.9817 |
| + hidden-world cascade averaged with the normal cascade (**final; leaderboard: 0.971**) | **0.9921** | **0.9816** (hidden world: **0.9806**) |

Stage-2 variants compared on the same candidates (validation, decision tuned on one half):

| Stage-2 variant | Trees | Report half | All validation |
|---|---|---|---|
| 400,000 training S1s, 127 leaves | 716 | 0.9810 | 0.9810 |
| **All training S1s, 127 leaves (chosen)** | 2,180 | 0.9816 | **0.9817** |
| All training S1s, 255 leaves | 1,131 | 0.9818 | 0.9817 |

The 255-leaf model is no better overall, so we kept the smaller one.

Hidden-world check (validation, the 366,338 validation S1s that are not hidden, decision tuned per row):

| Model | Normal world | Hidden world (17% of S1s absent, test-like) |
|---|---|---|
| Normal cascade (round 5) | **0.9816** | 0.9800 |
| Hidden-world cascade | 0.9813 | 0.9805 |
| **Average of both (final)** | **0.9816** | **0.9806** |

The average keeps the normal-world score and is the best in the test-like setting. A third cascade (25% of S1s hidden, another random set) raised the hidden-world score only to 0.9808 (normal world unchanged, 0.9816), so we did not add it. (The final pipeline's stage 2 also trains on the validation entities and therefore grew to 2,993 trees.)

- **F_0.5 Score (macro):** **0.9816** (validation, final averaged model; 0.9806 in the hidden world). The normal cascade alone: 0.9817 (US 0.9847, India 0.9772).
- **Precision and recall** (normal cascade, validation): micro precision **0.9971**, micro recall **0.9547** (earlier design: 0.9937 / 0.9119). S1s with a perfect score: 85.6% (earlier: 75.1%).
- **Hold-one-country-out check** (a stand-in for unseen France). We trained equal-sized single-stage models on US-only, India-only and mixed pairs and scored each on both countries' validation entities (`src/country_holdout.py`):

  | Trained on → | India | US |
  |---|---|---|
  | India only | 0.9527 | 0.9499 |
  | US only | 0.8750 | 0.9662 |
  | Mixed (same size) | 0.9499 | 0.9655 |

  What the check shows:
  - A model trained only on India transfers to the US with a small loss (−0.016).
  - A model trained only on the US loses much more on India (−0.075), because it never sees Indic scripts or transliteration respellings.
  - So the loss comes from noise types missing from training, not from country-specific rules: the pipeline has none, and country is not a feature.
  - France is written in Latin script, closer to the easy direction. Its dense look-alike records are what the decoy and sibling features target: in the final run, 23% of French S1 rows changed against the previous submission, compared with 13% (India) and 10% (US).
- **Where the loss still comes from** (final design, validation; total loss 0.0183):
  - 0.0054: true matches that no candidate step retrieves
  - 0.0056: partial recall on true matches that are candidates (typically empty address + noisy name, e.g. "1 800 Flowers, Llc" with no address)
  - 0.0039: S1s with matches for which nothing was predicted
  - 0.0021: false merges on non-singletons
  - 0.0012: singletons given a match
- **Common false positives (wrong merges):**
  1. Same address, near-identical name ("Trillion Medical" vs "Trillion Media", both at the same Mumbai address).
  2. Same name, house number off by one or two ("17035 61st Street" vs "17037 61nd Street").
  3. Same name, candidate with an empty address, when the S1 has other records.
- **Common false negatives (missed matches):**
  1. The candidate has an empty address and a noisy name.
  2. Records with a completely different "doing business as" name ("Tavoecto", "Calodrex") that match only on address.
  3. Street numbers corrupted by noise.

---

## 6. Conclusion

A transliteration-aware blocking stage, two complementary ways of recovering missed candidates (two-hop expansion and combined-token blocking), decoy features, and a cross-fitted LightGBM cascade raised validation macro F0.5 from 0.9472 to 0.9817. The cascade explicitly models the competition between S1 records and the agreement between sibling records. The biggest lessons:

1. Candidate recall bounds everything. The combined-token pass alone raised the ceiling from 0.983 to 0.992, more than any model change.
2. Look at the negatives: legal-form conflicts and extra name words separate look-alike businesses almost perfectly, and cleaning had been throwing that signal away.
3. The structure of the data is the strongest signal: one owner per record, and siblings that resemble each other. Competition and sibling features dominate.
4. Optimising the metric's own formula per entity is cheap and principled.

The whole pipeline uses only the provided data, the Python standard library and permissively licensed packages. It treats country as an open label, so France is handled by exactly the same code path.

---

## Appendix

### A. Code Artefacts

The code lives in `code/business_entity_resolution/`. Run everything with:

```bash
cd code/business_entity_resolution
pip install -r requirements.txt
python src/run_pipeline.py --data-dir ../../dataset --out-dir ../../output --work-dir ./work
```

| File | Role |
|---|---|
| `src/run_pipeline.py` | **Single entry point:** data → cleaning → blocking → features → stage 0 → expansion + combined-token pass → stage 1 → stage 2 → decision → both TSVs |
| `src/data_io.py` | TSV reading (tab, no quoting, strings), Parquet cache, output writer |
| `src/normalize.py`, `src/translit.py`, `src/prepare.py` | Cleaning, Indic transliteration, phonetic keys, parallel preparation |
| `src/blocking.py` | Hashed rare-token TF-IDF blocking within each country label, including the combined-token types |
| `src/expand.py`, `src/union.py` | Two-hop candidate expansion; the full candidate set and its features |
| `src/features.py`, `src/featurize_all.py`, `src/extra_features.py` | Pair, competition, rarity and decoy features, streamed to disk |
| `src/twostage.py`, `src/siblings.py` | Stage-2 competition features and sibling-agreement features |
| `src/model.py`, `src/decide.py` | LightGBM training and prediction; expected-F0.5 decision |
| `src/split.py`, `src/metrics.py`, `src/test_metrics.py` | Validation split, exact macro-F0.5 scorer and its tests |
| `src/hidden_world.py` | Hidden-world training: hides a share of train S1s and recomputes the S1-dependent features |
| `src/union2_experiment.py`, `src/union3_experiment.py`, `src/ens_eval.py` | Reproduce the final validation numbers: normal cascade and stage-2 variants; hidden-world cascade; average of both in both worlds |
| `src/sim_drop.py`, `src/robust_decision.py`, `src/self_estimate.py`, `src/kept_profile.py`, `src/inspect_final.py` | Analyses of the leaderboard gap: hidden-S1 simulation, decision robustness, model-estimated F per country, risk profile of kept pairs, inspection of final test decisions |
| `src/recall_check.py`, `src/extra_block_eval.py`, `src/legal_check.py`, `src/country_profile.py`, `src/inspect_country.py`, `src/loss_breakdown2.py`, `src/compare_outputs.py` | Analyses behind this document: candidate recall, combined-token pass, legal-form conflicts, per-country score profiles, loss breakdown, output comparison |
| `src/union_experiment.py` (with `src/union_v1.py`), `src/sib_experiment.py`, `src/stage2_experiment.py`, `src/experiment.py`, `src/expand_eval.py`, `src/tune_decision.py`, `src/evaluate_report.py`, `src/loss_breakdown.py`, `src/country_holdout.py`, `src/errors.py`, `src/phase3_block.py`, `src/explore.py` | Scripts that reproduce the earlier validation rounds |

**Licenses:**
- LightGBM 4.7.0 (MIT), which is the only model
- RapidFuzz 3.14.5 (MIT)
- pyarrow 25.0.1 (Apache-2.0)
- pandas 2.3.3, numpy 2.2.6, scipy 1.15.3 and scikit-learn 1.7.2 (BSD-3-Clause)

We use no pretrained models, no external data, no APIs and no network access.

**Runtime:** about 6 hours from scratch on a 16-core laptop with 23 GB RAM:
- cleaning: about 4 min
- blocking: about 25 min, plus about 13 min for the combined-token pass
- features for all blocked pairs: about 65 min
- stage 0: about 16 min
- expansion, combined-token pairs and decoy features: about 30 min
- stage 1: about 45 min
- competition and sibling features, stage 2, decision and writing: about 30 min
- the hidden-world cascade (stage 1, stage 2, test scoring): about 80 min

It ran on a 23 GB RAM machine (peak memory was not measured precisely; stage 2 is restricted to pairs with p1 ≥ 0.001 partly to stay within it) and needs about 50 GB of free disk for the work directory. Every step caches its result, so an interrupted run resumes.

### B. Additional Results

**Final test run statistics** (no labels, so these are descriptive only):

| | First (leaderboard 0.949) | Second (leaderboard 0.954) | Third (leaderboard 0.970) | **Final (leaderboard 0.971)** |
|---|---|---|---|---|
| Candidate pairs (= `candidate_pairs.tsv`) | 51,961,658 | 58,209,651 | 67,269,229 | **10,414,594 (6.0 per S1)** |
| Predicted matches | 5,526,690 | 5,646,122 | 5,789,761 | **5,769,518** |
| S1s predicted as singletons | 107,108 (6.2%) | 107,105 (6.2%) | 99,442 (5.7%) | **101,270 (5.8%)** |
| Share of S1s with at least one match (France / India / US) | 0.939 / 0.935 / 0.942 | 0.939 / 0.935 / 0.942 | 0.947 / 0.941 / 0.943 | **0.945 / 0.940 / 0.942** |
| Official validator (`--check-ids`) | PASS | PASS | PASS | **PASS** |

The final submission differs from the third in 32,374 S1 rows (1.9%): 26,919 matches removed and 6,676 added, mostly look-alikes that the hidden-world cascade no longer accepts. France changed most (3.5% of rows, against 1.8% India and 1.3% US).

The third submission compared with the second:
- 233,784 S1 rows (13.5%) changed: France 23.2%, India 13.4%, US 9.8%.
- 215,380 matches were added, mostly recall recovered by the combined-token pass.
- 71,741 matches were removed, mostly look-alikes caught by the decoy features.
- The share of S1s left empty fell from 6.2% to 5.7%, close to the 5.6% singleton rate seen in training.
