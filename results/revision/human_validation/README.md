# Human validation of the LLM labels and the classifier

Toolkit for a blind human rating of 1,350 sentences. Scripts live in `src/analysis/revision/human_validation/`. Everything runs locally with no API calls. This folder holds no Erowid text: sentences, rater notes and the disagreement list stay in `data/processed/human_validation/` (gitignored).

Counts below come from `sample_cells.csv`, which `make_sample.py` writes.

## Sampling design

- **Frame.** The 20,000 sentences labelled by gpt-4.1-mini with the labelling prompt (`data/processed/llm_labels.parquet`), restricted to analysis-ready sentences (not `exclude_nondrug`, not `exclude_few_sentences`). All 20,000 are analysis-ready, so the restriction removes nothing.
- **Strata.** 9 drug-class labels (the 8 analysed classes plus Other) x 3 classifier-score strata: high (score >= 0.75, the production threshold), mid (0.30 <= score < 0.75), low (score < 0.30). The score is `interoceptive_prob` from `classified_sentences.parquet`, joined on the labels file's `idx` (row index into the corpus; the join is checked by sentence identity).
- **Drug class (at sampling).** Assigned from `drug_key` with the then-canonical `map_drug_class` in `pipeline_config.py`, i.e. the taxonomy in force when the sample was drawn. The `drug_class` column stored in `llm_labels.parquet` lists amanita as Psychedelic: its 165 amanita sentences are Psychedelic there and were Deliriant here. See "Strata and the final taxonomy" below for how the analysis handles the later taxonomy change.
- **Size.** 50 sentences per cell, 1,350 in total, seed 42.
- **Split preference.** Within each cell, sentences from the classifier's held-out split come first. The training split fills a cell only when the held-out pool has fewer than 50.
- **Split reproduction.** No split indices are saved on disk. The split is reproduced from `src/pipeline/classify.py`: `train_test_split(test_size=0.2, random_state=42, stratify=label)` over the label rows in file order. Check: held-out metrics recomputed from the stored scores match the published values exactly (n = 4,000; accuracy 0.942, precision 0.730, recall 0.696, F1 0.712 at 0.75).
- **Weights.** Each sentence carries `weight` = analysis-ready corpus sentences in its class x stratum cell / sentences sampled in that cell. Weighted metrics therefore estimate corpus-prevalence values. `merge_ratings.py` recomputes weights over the items actually analysed (items rated U or left blank are dropped from their cell) and over held-out items only for the held-out variants.
- **Rater order.** All 1,350 shuffled with seed 42; `item_id` 1..1,350 is the rater order. The rater tool shows only `item_id` (admin view) and the sentence. Drug class, score, LLM label and split are never written into it.

## Strata and the final taxonomy

The sample was drawn on 2026-10-08, before the final drug-class taxonomy. Its strata therefore use the old classes, and raters had already rated it, so it was **not redrawn**. `make_sample.py` now refuses to overwrite `sample.parquet` without `--force`.

`merge_ratings.py` handles the change as a domain estimate within the original design:

- **Design unchanged.** The sampling cell (`cell` = stored `drug_class` | `score_stratum`, the class as it was at sampling, kept as `staged_drug_class`) still defines the design weights and the strata of the bootstrap.
- **Reporting class changed.** Per-class groups use the current report-level class (`pipeline_config.apply_report_classes`, joined on `exp_id`). Weights are computed over all analysed items of a cell and are not rescaled when items change group, so each item keeps its design weight.
- **Excluded items.** Items from reports whose class is now "Excluded" are dropped from every group, "Overall" included. **20 of 1,350 items** are dropped (all from the old Other cells: the Pharmaceuticals and Inhalants vaults), and 66 items changed class (16 Psychedelic to Dissociative, salvia; 30 Empathogen to Stimulant, cathinones; 15 Stimulant to Other, caffeine and tobacco; 5 Other to Stimulant, Opioid or Psychedelic). `tables/class_regrouping.csv` gives the full staged-by-current cross-tab.
- **Consequence.** Per-class cells are no longer balanced (from 118 rated items for Empathogen to 165 for Stimulant, U treated as missing), and the Dissociative, Stimulant and Empathogen groups mix items from several sampling cells. Weighted stage-2 estimates remain design-consistent, but CIs for the reshaped groups rest on fewer or mixed cells.

## Cell counts achieved

All 27 cells reached 50; there is **no shortfall**. 198 of the 1,350 sentences (14.7%) come from the training split. Every one is in a high-score cell or a sparse mid-score cell, where the held-out pool is small:

| Class | High: held-out / train | Mid: held-out / train | Low: held-out / train |
|---|---|---|---|
| Psychedelic | 50 / 0 | 50 / 0 | 50 / 0 |
| Dissociative | 18 / 32 | 50 / 0 | 50 / 0 |
| Empathogen | 27 / 23 | 49 / 1 | 50 / 0 |
| Stimulant | 27 / 23 | 50 / 0 | 50 / 0 |
| Cannabinoid | 33 / 17 | 50 / 0 | 50 / 0 |
| Opioid | 17 / 33 | 50 / 0 | 50 / 0 |
| Depressant | 22 / 28 | 50 / 0 | 50 / 0 |
| Deliriant | 20 / 30 | 39 / 11 | 50 / 0 |
| Other | 50 / 0 | 50 / 0 | 50 / 0 |

Consequence: the held-out-only classifier metrics rest on 1,152 items, with high-score cells as thin as 17 (Opioid). Per-class held-out CIs will be wide. `sample_cells.csv` gives the pool sizes, corpus counts, weights and LLM-positive counts per cell. The LLM labelled 0 or 1 sentence positive in each low-score cell, and 3 to 10 in each mid-score cell.

## How to run

From the repo root:

```bash
# 1. sample (writes data/processed/human_validation/sample.{parquet,csv} and sample_cells.csv here)
.venv/Scripts/python.exe src/analysis/revision/human_validation/make_sample.py
# 2. rater tool (writes data/processed/human_validation/rater_tool.html)
.venv/Scripts/python.exe src/analysis/revision/human_validation/build_rater_tool.py
# 3. raters rate in the browser and export ratings_<INITIALS>.csv into data/processed/human_validation/
# 4. agreement + adjudication list
.venv/Scripts/python.exe src/analysis/revision/human_validation/merge_ratings.py
# 5. adjudicator fills analysis/adjudicated_template.csv (using analysis/disagreements.csv),
#    saves it as data/processed/human_validation/adjudicated.csv, then rerun step 4
```

Step 4 writes text-free tables to `tables/` here (and to the data folder):

| Table | Content |
|---|---|
| `class_regrouping.csv` | items per staged class (rows) by current class (columns), including "Excluded" |
| `decision_counts.csv` | per rater: number of 1 / 0 / U / missing decisions, body-boundary flags |
| `human_human_agreement.csv` | per rater pair, overall and per class: n, percent agreement, Cohen's kappa; U treated as missing and, separately, as 0 |
| `human_vs_llm.csv` | adjudicated human label vs gpt-4.1-mini label: kappa and agreement, raw and prevalence-weighted, 95% bootstrap CIs |
| `human_vs_classifier.csv` | human label vs classifier at 0.75: precision, recall, F1, accuracy; raw and weighted; all items and held-out only; 95% bootstrap CIs |
| `body_boundary_rate.csv` | flag rate per class (any rater; adjudicated once available), raw and weighted |
| `body_boundary_overlap.csv` | classifier-positive and LLM-positive rates among flagged and unflagged sentences |

Bootstraps use 2,000 replicates (`--n-boot`), seed 42, resampling items within their sampling cell. Kappa is reported as missing where only one category occurs.

## Summary tables (`validation_summary.py`)

After stage 2, one command adds the summaries the paper quotes:

```bash
.venv/Scripts/python.exe src/analysis/revision/human_validation/validation_summary.py
```

It reads `data/processed/human_validation/analysis/merged_ratings.csv`, `adjudicated.csv`, `error_typology_codes.csv` (here) and the reduced topic model (`results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet`, joined on `exp_id` + `sentence_id`), and writes text-free tables to `tables/`. It uses merge_ratings' population (Excluded-report and U items dropped), its design weights (rebuilt and checked against `human_vs_classifier.csv`) and its `boot_ci` (within-cell bootstrap applied to each reporting subset, 2,000 replicates, seed 42).

| Table | Content |
|---|---|
| `validation_design.csv` | sample, exclusion, disagreement and adjudication counts |
| `precision_by_topic_status.csv` | precision of classifier-positive items by topic status: interoceptive topic (one of the ten domains), non-interoceptive topic, outlier (topic -1), not topic-eligible (no topic row); raw and weighted with bootstrap CIs, plus a Clopper-Pearson interval |
| `precision_topic_status_test.csv` | two-sided Fisher exact test, interoceptive topic vs non-interoceptive topic plus outlier (unweighted counts) |
| `precision_by_domain.csv` | the same precision per domain for interoceptive-topic items; `small_n` marks fewer than 20 items, `boot_ci_degenerate` marks subsets where no cell varies in the human label |
| `error_typology_summary.csv` | classifier-positive, human-negative items by error category, overall and by topic status |
| `human_prevalence.csv` | design-weighted share of human-, classifier- and LLM-positive sentences |

Caveats. Per-domain cells hold few items and many cells hold one item or one label, so the within-cell bootstrap understates uncertainty there; quote n and the exact interval. The classifier's weighted rate has no bootstrap spread because the score strata fix it. The error typology is a first-pass coding by an AI assistant. `compute_manuscript_numbers.py` reads these tables into the `human_validation` section of `registry/numbers.json`.

## Testing

`merge_ratings.py` was tested on two synthetic rater files made from the LLM labels with random flips, U decisions and flags (seed 42), plus a synthetic adjudication. All stages ran. The synthetic files and every output from that run were deleted. No real ratings exist yet. The rater tool was checked with `node --check` on its script and with a headless Chrome run that exercised login, the 1/0/U/B/N/left-arrow keys, resume after reload, CSV round-trip and the admin view.
