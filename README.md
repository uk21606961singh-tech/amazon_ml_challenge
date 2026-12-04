# Amazon ML Challenge – Entity Resolution (v2)

Match business records from **Source 1** (2.2M rows) to their duplicates in **Source 2** (5.0M) and
**Source 3** (5.3M) using name, address and country. The data is noisy: abbreviations, legal-form
variants, missing fields, and Devanagari text in a few percent of Source 2/3 rows.

Stack: Python · Polars · RapidFuzz · XGBoost · scikit-learn · Google Colab

## Pipeline

```
raw TSVs ─► 1_preprocessing ─► 2_pair_creation ───────────────► 3_model_training ─► matching_results.tsv
            clean + transliterate  multi-pass blocking            stage 1 XGBoost (group CV)
            token statistics       blocking report                stage 2 collective re-scoring
                                   ~40 pair features              end-to-end threshold
```

| Notebook | Output (in `WORK_DIR`) |
|---|---|
| `1_preprocessing.ipynb` | `{split}_s{1,2,3}_clean.parquet`, `{split}_tok_freq.parquet` |
| `2_pair_creation.ipynb` | `{split}_features.parquet`, `train_meta.json` (+ blocking report in the cell output) |
| `3_model_training.ipynb` | `xgb_stage1.json`, `xgb_stage2.json`, `meta.json`; for `test`: `matching_results.tsv` |

## How to run

1. Put the competition TSVs in one Drive folder and set `DATA_DIR` (the config cell at the top of each notebook; keep it identical in all three).
2. **Smoke test:** `SPLIT = "train"`, `SAMPLE_FRAC = 0.05`. Run notebooks 1 → 2 → 3 and read the **blocking report** in notebook 2 first.
3. **Full run:** `SAMPLE_FRAC = None` on a High-RAM runtime (set `DEVICE = "cuda"` in notebook 3 for GPU XGBoost).
4. **Submission:** set `SPLIT = "test"` and run 1 → 2 → 3 again. Notebook 3 loads the saved models and writes `matching_results.tsv`.

Assumed file names: `{split}_source{1,2,3}.tsv`, `train_ground_truth.tsv` (columns `source1_entity_id`, `matched_entity_ids`). Adjust `read_source` / the ground-truth cell if yours differ.

## How to read the metrics

Notebook 3 prints two scores for each stage:

* **classifier-only** – quality *inside* the candidate pairs that blocking produced;
* **end-to-end** – quality against *all* true pairs. A true pair that blocking never generated can only be a false negative, so end-to-end recall can never exceed the blocking report's `pair_completeness`.

Report the end-to-end number. Set `BETA = 0.5` if the competition metric favours precision.

## v1 baseline and what changed

| | v1 | v2 |
|---|---|---|
| Blocking | one conjunctive key + density filter; 7,087 of 7,638,365 true pairs (≈0.09%) survived | union of 4 passes, capped by pairs-per-key, measured by `pair_completeness` |
| Devanagari | vowel signs deleted before transliteration; vowels doubled | transliterated first, schwa-aware; phonetic keys |
| Names / addresses | legal forms half-expanded; ambiguous state-code expansion | legal forms removed; unambiguous abbreviations; city/state tail, house no., postal code extracted |
| Features | 3 (JW name, JW address, country flag) | ~40, missing-aware, + rank/gap features inside each Source-1 group |
| Validation | random 80/20 pair split | `GroupKFold` by Source-1 id, early stopping on PR-AUC |
| Threshold | tuned and reported on the same validation set | out-of-fold, end-to-end F-beta |
| Model | single XGBoost | stage 1 + optional stage 2 (kept only if it improves end-to-end OOF score) |
| Outputs | pickle | XGBoost JSON + `meta.json` |

v2 results: _paste the notebook 2 blocking report and notebook 3 end-to-end lines here after a run._

## Known limitations / next steps

* Embedding retrieval (multilingual encoder + FAISS) as a fifth blocking pass for cross-script names.
* Mining token substitutions from the training positives (e.g. `nai ↔ new`, `dilli ↔ delhi`) into a synonym table.
* Dedupe Source 2 / 3 internally and propagate matches through those clusters.
* A cross-encoder re-ranker for the hardest pairs; LightGBM / CatBoost comparison; Optuna tuning.
* IDF statistics are recomputed per split; persist the training statistics if train and test sizes differ a lot.

## Contributors

_List teammates and your own contribution here._
