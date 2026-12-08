# Non-drug reference condition: feasibility

**Numbers to quote come from `registry/numbers.json`, section `nondrug_reference`.** Values below are rounded copies.

## Command

```bash
.venv/Scripts/python.exe src/analysis/revision/nondrug_reference.py
```

Runs in about 5 minutes (it reads 202,031 rows from the 21 GB embedding memmap). Nothing is refitted.

## Inputs

- `data/processed/classified_sentences.parquet` (only the columns exp_id, sentence_id, drug_key, is_interoceptive, exclude_nondrug and exclude_few_sentences are read; no text)
- `data/processed/embeddings/qwen3-embedding-4b/embeddings.npy` (rows follow the order of classified_sentences.parquet)
- `results/topic_analysis/pos-repr/topic_model/` and `.../llm_reduced/topic_model/` (saved BERTopic models)
- `results/topic_analysis/pos-repr/sentences_with_topics.parquet`, `.../llm_reduced/sentences_with_topics.parquet` and `.../llm_reduced/topic_summary.csv` (only topic ids and domains are read)

## Verdict: HDBSCAN/UMAP transform is not possible with the saved artefacts

Neither saved model can assign the non-drug sentences to topics the way the mainline sentences were assigned.

- `topic_analysis.py` saved the model with `model.save(..., serialization="safetensors", save_ctfidf=True)`. In BERTopic 0.17.4 this format stores only `config.json`, `topics.json`, `topic_embeddings.safetensors`, `ctfidf.safetensors` and `ctfidf_config.json`. The fitted sub-models are dropped.
- After loading, both models (224 raw and 169 reduced) have `umap_model = BaseDimensionalityReduction`, which passes data through unchanged, and `hdbscan_model = BaseCluster`, which is empty. Neither has a fitted UMAP reducer (2,560 to 10 dimensions, n_neighbors 15, cosine), an HDBSCAN clusterer, or HDBSCAN `prediction_data`.
- Neither `results/` nor `data/` holds a pickle of the full model, the UMAP reducer or the HDBSCAN clusterer. The only pickles are the classifiers and the pilot archive. `embeddings_2d.npy` is the separate 2-D UMAP used for plotting, not the 10-D reduction used for clustering.
- Falling back to the raw model and mapping raw topics to reduced topics does not help, because the raw model has the same gap. (The mapping itself is clean: each raw topic maps to exactly one reduced topic. Raw topic 80, the nitrous/balloon topic, becomes reduced topic 75, which `topic_summary.csv` labels non_interoceptive. That is the mainline's manual reassignment.)

**Missing:** the fitted UMAP object and the fitted HDBSCAN object (with `prediction_data=True`) from the 2026-02-01 `pos-repr` run. Getting them back means refitting UMAP and HDBSCAN. UMAP with `random_state=42` is deterministic only on the same hardware and library versions, so a refit is not guaranteed to reproduce the 224 topics. The brief rules out refitting, so **no topic assignment, domain profile, deviation table or heatmap was produced for the non-drug reports.**

## What the saved models can do, and what that would cost

Calling `transform` on these models does not fail. BERTopic falls back to a different rule: each sentence gets the topic whose embedding has the highest cosine similarity to it, and the outlier centroid (-1) counts as one of the candidates. To see how far that rule is from the mainline, the script applied it to the 202,031 mainline sentences and compared the result with their real HDBSCAN topics. Nothing was refitted (`feasibility.json`, `centroid_rule_vs_hdbscan_class_profiles.csv`):

| Diagnostic (mainline sentences) | Value |
|---|---|
| Outlier rate, HDBSCAN (mainline) | 46.0% |
| Outlier rate, centroid rule | 1.0% |
| HDBSCAN outliers that stay outliers under the centroid rule | 1.9% |
| Same raw topic, among sentences HDBSCAN assigned | 83.5% |
| Same domain, among sentences HDBSCAN assigned | 89.5% |
| Class-mean domain shares, centroid vs HDBSCAN: mean / max absolute difference | 1.6 / 6.2 pp |
| Class-minus-pooled deviations, correlation between rules (80 cells) | r = 0.92 |
| Sign agreement of class-minus-pooled deviations, all 80 cells | 91.2% |
| Sign agreement, cells with HDBSCAN deviation of at least 1 pp (47 cells) | 100% |

The centroid rule pushes almost every HDBSCAN outlier into a topic. That changes what the denominator means (sentences with topic != -1), so a non-drug profile built with the centroid rule cannot be compared with the mainline HDBSCAN class profiles directly. A consistent alternative would apply the centroid rule to both groups: drug classes and non-drug reports. The class-minus-pooled pattern holds up under that rule (r = 0.92, every deviation of 1 pp or more keeps its sign), so the comparison would be valid, but it would be a different assignment rule from the one in the paper. Whether to do this is an analysis decision, not one for this script.

## Results that need no topics

### Interoceptive sentence rate (`interoceptive_rate_nondrug_vs_classes.csv`)

These use analysis-ready rows only (reports with at least 5 sentences, the same exclusion as the mainline). The pooled rate is interoceptive sentences divided by all sentences, which is the numbers.json definition. The mean report rate is the average of per-report rates, with a normal 95% CI.

| Group | Reports | Pooled rate % | Mean report rate % [95% CI] |
|---|---|---|---|
| Stimulant | 3,061 | 11.40 | 12.20 [11.82, 12.58] |
| Empathogen | 1,958 | 9.96 | 10.77 [10.30, 11.23] |
| Psychedelic | 13,764 | 8.06 | 9.31 [9.16, 9.45] |
| Dissociative | 4,206 | 8.78 | 9.81 [9.54, 10.08] |
| Cannabinoid | 3,010 | 9.69 | 11.24 [10.87, 11.62] |
| Deliriant | 1,797 | 12.15 | 13.92 [13.41, 14.43] |
| Depressant | 3,230 | 10.70 | 11.75 [11.38, 12.12] |
| Opioid | 2,416 | 14.75 | 15.77 [15.27, 16.26] |
| **Non-drug** | **624** | **9.40** | **10.32 [9.50, 11.13]** |

Non-drug reports have a lower interoceptive rate than 6 of the eight classes. Psychedelic (8.06%) and Dissociative (8.78%) are lower than the non-drug 9.40%.

### Non-drug counts by key (`nondrug_counts_by_key.csv`)

There are 627 non-drug reports. 624 have at least 5 sentences, giving 32,808 sentences, 3,083 of them interoceptive, and 498 reports with at least one interoceptive sentence. Those 498 reports set the upper limit on n for any domain profile. The largest keys are dreams (251 reports, 812 interoceptive sentences), meditation (85 reports with at least 5 sentences, 510), animals (57, 378), drug_testing (40, 49) and breathing (36, 272). Three keys in `NONDRUG_KEYS` have no reports in the corpus: yoga, breathwork_pranayama and fever.

## Caveats (for any later non-drug profile)

- **Small n.** At most 498 reports and about 3,100 interoceptive sentences, against more than 200,000 in the mainline. Dreams and meditation make up more than half. Most other keys have fewer than 60 reports.
- **"Non-drug" is not one condition.** Dream reports describe a sleeping body as remembered afterwards. Meditation and breathing reports describe deliberate attention to the body. These are different genres, and each would bias domain shares in its own direction (meditation and breathing towards respiratory). A pooled non-drug profile mixes them.
- **Some keys are not drug-free.** Going by Erowid's category names, `animals`, `drug_testing`, `devices` and `guiding` may describe drug use: substances given to animals, test kits, devices, trip-sitting. Erowid's key names alone cannot settle this. A clean reference should probably be limited to dreams, meditation, breathing, obe, fasting, floatation_tank, sleep_deprivation and endogenous. That is an analysis decision.
- **Outlier rate.** The mainline outlier rate is 46%. Under the only available transform (the centroid rule), the outlier rate would be about 1% for any sentence set. So a non-drug outlier rate cannot be compared with the mainline's 46%.

## Files

- `feasibility.json`: model inspection, pickle search, centroid-rule diagnostic, verdict
- `centroid_rule_vs_hdbscan_class_profiles.csv`: eight classes by ten domains, class-mean share under each rule, with deviations from the pooled mean
- `interoceptive_rate_nondrug_vs_classes.csv`
- `nondrug_counts_by_key.csv`

No output contains sentence text, titles or any quoted content.
