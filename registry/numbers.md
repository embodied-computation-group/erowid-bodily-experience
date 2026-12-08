# Manuscript numbers

Every value below is computed from data or parsed from a committed results file by `src/analysis/compute_manuscript_numbers.py`. Nothing here is typed by hand. Regenerate with:

```bash
.venv/Scripts/python.exe src/analysis/compute_manuscript_numbers.py
.venv/Scripts/python.exe src/analysis/compute_manuscript_numbers.py --check   # diff against numbers.json
```

## Provenance

| Field | Value |
|---|---|
| `git_head` | 65fc0a66b990866e1c34c3366a37ad955bfd969f |
| `git_dirty` | True |
| `timestamp_utc` | 2026-12-03T16:17:26+00:00 |
| `script` | src/analysis/compute_manuscript_numbers.py |
| `python_version` | 3.10.11 |
| `platform` | Windows-10-10.0.26300-SP0 |

## Corpus

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_reports` | 40,409 | Number of Erowid experience reports in the corpus. | data/reports.parquet (row count) |
| `n_sentences` | 2,099,215 | Number of sentences after NLTK punkt tokenization of all reports. | data/processed/classified_sentences.parquet (row count) |
| `mean_sentences_per_report` | 51.95 | Mean sentences per report. | computed: n_sentences / n_reports |
| `n_words_whitespace` | 37,508,495 | Total corpus length in whitespace-delimited word tokens. | computed from data/reports.parquet: text.str.split().str.len().sum() |
| `mean_words_whitespace_per_report` | 928.22 | Mean whitespace-delimited words per report. | computed from data/reports.parquet |
| `median_words_whitespace_per_report` | 686 | Median whitespace-delimited words per report. | computed from data/reports.parquet |
| `n_distinct_drug_keys` | 672 | Number of distinct Erowid drug_key values (the substance vocabulary used by every mainline analysis). | computed from data/reports.parquet (drug_key) |
| `n_distinct_substance_strings` | 10,419 | Number of distinct free-text substance strings (not used for analysis; reported only to show the two vocabularies differ). | computed from data/reports.parquet (substance) |
| `gender_counts` | see table below | Report counts by author-declared gender, whole corpus. | computed from data/reports.parquet (gender) |
| `pct_male` | 78.95 | Percentage of all reports whose author declared Male. | computed from data/reports.parquet (gender) |
| `pct_female` | 14.77 | Percentage of all reports whose author declared Female. | computed from data/reports.parquet (gender) |
| `pct_gender_not_specified` | 6.28 | Percentage of all reports with gender Not Specified or missing. | computed from data/reports.parquet (gender) |
| `n_polydrug_reports` | 15,696 | Reports whose dosing table lists more than one substance. | computed from data/reports.parquet (is_polydrug) |
| `pct_polydrug` | 38.84 | Percentage of reports that are polydrug. | computed from data/reports.parquet (is_polydrug) |
| `mean_dose_substances_per_report` | 1.62 | Mean number of unique dosed substances per report, whole corpus. | computed from data/reports.parquet (n_dose_substances_unique) |
| `n_drug_class_map_entries` | 140 | Size of the canonical drug_key -> drug-class lookup table. | len(DRUG_CLASS_MAP) in src/pipeline/pipeline_config.py |
| `n_drug_classes_analysed` | 8 | Number of pharmacological drug classes entering class-level analyses. | len(DRUG_CLASS_ORDER) in src/core/style.py |
| `n_drug_class_labels_including_other` | 9 | Number of drug-class labels including the 'Other' residual. | len(DRUG_CLASS_ORDER_ALL) in src/core/style.py |
| `publication_date_range` | see table below | First and last parseable publication date over all reports. | computed from data/reports.parquet (published) |

**Notes**

- `n_words_whitespace` — This is the corpus-description figure (37,508,495). Quote this one, named as whitespace-delimited words.
- `n_drug_classes_analysed` — Eight analysed classes; 'Other' is an unanalysed residual, so the taxonomy carries nine labels. Never say '9 drug classes'.

### `corpus.gender_counts`

| Item | Value |
|---|---|
| Male | 31,901 |
| Female | 5,969 |
| Not Specified | 2,537 |
| Missing | 2 |

### `corpus.publication_date_range`

| Item | Value |
|---|---|
| first | 1995-06-13 |
| last | 2026-01-23 |
| n_reports_with_date | 40,407 |

## Labeling

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_labelled` | 20,000 | Sentences in the stratified sample sent to the labeling LLM. | data/processed/llm_labels.parquet (row count) |
| `n_labelled_valid` | 20,000 | Labelled sentences with a usable binary label (the classifier's training pool). | computed from data/processed/llm_labels.parquet (label in {0,1}) |
| `n_labelled_interoceptive` | 2,056 | Labelled sentences the LLM marked interoceptive. | computed from data/processed/llm_labels.parquet |
| `pct_labelled_interoceptive` | 10.28 | Percentage of the labelled sample marked interoceptive by the LLM. | computed from data/processed/llm_labels.parquet |
| `labeling_model` | gpt-4.1-mini | LLM that produced the training labels. | LABELING_MODEL in src/pipeline/pipeline_config.py |

## Exclusion filters

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_nondrug_keys` | 16 | Number of drug_key values treated as non-drug experience categories. | len(NONDRUG_KEYS) in src/pipeline/pipeline_config.py |
| `n_sentences_excluded_nondrug` | 32,816 | Sentences in reports whose drug_key is one of the 16 NONDRUG_KEYS (meditation, dreams, yoga, ...). | computed from data/processed/classified_sentences.parquet (exclude_nondrug) |
| `pct_sentences_excluded_nondrug` | 1.56 | Non-drug sentences as a percentage of all 2.1M sentences. | computed from data/processed/classified_sentences.parquet |
| `n_reports_excluded_nondrug` | 627 | Reports whose drug_key is a non-drug experience category. | computed from data/processed/classified_sentences.parquet (exclude_nondrug) |
| `n_sentences_excluded_few_sentences` | 1,099 | Sentences belonging to reports with fewer than 5 sentences. | computed from data/processed/classified_sentences.parquet (exclude_few_sentences) |
| `n_reports_fewer_than_min_sentences` | 351 | Reports with fewer than 5 sentences. | computed from data/processed/classified_sentences.parquet (exclude_few_sentences) |
| `min_sentences_per_report` | 5 | Minimum sentences for a report to be analysis-ready. | MIN_SENTENCES_PER_REPORT in src/pipeline/pipeline_config.py |
| `n_sentences_excluded_either_flag` | 33,907 | Sentences carrying either exclusion flag (the two overlap slightly). | computed from data/processed/classified_sentences.parquet |
| `n_sentences_both_flags` | 8 | Sentences carrying both exclusion flags (the overlap). | computed from data/processed/classified_sentences.parquet |
| `n_reports_analysis_ready` | 39,434 | Reports remaining after the non-drug and short-report exclusions: the analysis population quoted in the data-source statement. | computed from data/processed/classified_sentences.parquet (neither exclusion flag) |
| `flags_recomputed_match_stored` | True | True if the stored exclusion flags still match the definitions in pipeline_config.py. | computed: is_nondrug() and the <MIN_SENTENCES rule re-applied and compared to the stored columns |

**Notes**

- `n_sentences_excluded_nondrug` — This matches 32,816 (corpus_description.md).
- `n_sentences_excluded_few_sentences` — 1,099. This is a sentence count, not a report count; the report count is the next key.

## Classification

| Key | Value | Definition | Source |
|---|---|---|---|
| `threshold` | 0.75 | Probability at or above which a sentence counts as interoceptive. | CLASSIFICATION_THRESHOLD in src/pipeline/pipeline_config.py |
| `n_interoceptive_sentences` | 205,278 | Sentences classified interoceptive at threshold 0.75, before exclusions. | computed from data/processed/classified_sentences.parquet (is_interoceptive) |
| `pct_interoceptive_sentences` | 9.78 | Interoceptive sentences as a percentage of all sentences, before exclusions. | computed from data/processed/classified_sentences.parquet |
| `n_analysis_ready_sentences` | 2,065,308 | Sentences surviving both exclusion filters. | computed from data/processed/classified_sentences.parquet |
| `n_analysis_ready_interoceptive` | 202,031 | Interoceptive sentences surviving both exclusion filters; the input to every downstream analysis. | computed from data/processed/classified_sentences.parquet |
| `pct_analysis_ready_interoceptive` | 9.78 | Interoceptive share of analysis-ready sentences. | computed from data/processed/classified_sentences.parquet |
| `n_interoceptive_lost_to_exclusions` | 3,247 | Interoceptive sentences removed by the two exclusion filters (205,278 minus 202,031). | computed from data/processed/classified_sentences.parquet |
| `n_interoceptive_lost_nondrug` | 3,084 | Interoceptive sentences removed because the report is a non-drug category. | computed from data/processed/classified_sentences.parquet |
| `n_interoceptive_lost_few_sentences` | 164 | Interoceptive sentences removed because the report has fewer than 5 sentences. | computed from data/processed/classified_sentences.parquet |
| `n_reports_with_any_interoceptive_preexclusion` | 35,145 | Reports with at least one interoceptive sentence, before exclusions. | computed from data/processed/classified_sentences.parquet |
| `n_reports_with_any_interoceptive` | 34,520 | Reports with at least one analysis-ready interoceptive sentence. | computed from data/processed/classified_sentences.parquet |
| `prob_mean` | 0.2661 | Mean classifier probability across all sentences. | computed from data/processed/classified_sentences.parquet (interoceptive_prob) |
| `prob_median` | 0.1508 | Median classifier probability across all sentences. | computed from data/processed/classified_sentences.parquet (interoceptive_prob) |
| `split_reproduced_exactly` | True | True when the held-out set used here is byte-identical to the one classify.py evaluated (same seed, same row order, same saved model). | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `eval_method` | held-out test set (80/20 stratified, random_state=42) | How the classifier metrics below were obtained. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `n_test` | 4,000 | Held-out sentences. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `n_test_interoceptive` | 411 | Held-out sentences labelled interoceptive. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `n_features` | 2,560 | Embedding dimensionality entering the logistic regression. | embeddings.npy shape |
| `accuracy_at_050` | 0.899 | Held-out accuracy for the interoceptive class at threshold 0.50. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `precision_at_050` | 0.5049 | Held-out precision for the interoceptive class at threshold 0.50. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `recall_at_050` | 0.8832 | Held-out recall for the interoceptive class at threshold 0.50. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `f1_at_050` | 0.6425 | Held-out f1 for the interoceptive class at threshold 0.50. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `n_predicted_positive_at_050` | 719 | Held-out n predicted positive for the interoceptive class at threshold 0.50. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `tp_at_050` | 363 | Held-out tp for the interoceptive class at threshold 0.50. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `fp_at_050` | 356 | Held-out fp for the interoceptive class at threshold 0.50. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `fn_at_050` | 48 | Held-out fn for the interoceptive class at threshold 0.50. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `tn_at_050` | 3,233 | Held-out tn for the interoceptive class at threshold 0.50. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `accuracy_at_075` | 0.9423 | Held-out accuracy for the interoceptive class at threshold 0.75. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `precision_at_075` | 0.7296 | Held-out precision for the interoceptive class at threshold 0.75. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `recall_at_075` | 0.6959 | Held-out recall for the interoceptive class at threshold 0.75. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `f1_at_075` | 0.7123 | Held-out f1 for the interoceptive class at threshold 0.75. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `n_predicted_positive_at_075` | 392 | Held-out n predicted positive for the interoceptive class at threshold 0.75. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `tp_at_075` | 286 | Held-out tp for the interoceptive class at threshold 0.75. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `fp_at_075` | 106 | Held-out fp for the interoceptive class at threshold 0.75. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `fn_at_075` | 125 | Held-out fn for the interoceptive class at threshold 0.75. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |
| `tn_at_075` | 3,483 | Held-out tn for the interoceptive class at threshold 0.75. | computed: saved classifier scored on classify.py's held-out split (train_test_split test_size=0.2, random_state=42, stratify=y over llm_labels.parquet row order) |

**Notes**

- `n_interoceptive_lost_to_exclusions` — Demonstrated from classified_sentences.parquet, not inferred: the gap splits into the two counts below, which sum to one more than the gap because one interoceptive sentence carries both flags (labeling_exclusions.n_sentences_both_flags).
- `n_reports_with_any_interoceptive` — 34,520. This is the classifier prevalence figure.
- `split_reproduced_exactly` — Reproduced, so no cross-validation fallback was needed.
- `accuracy_at_050` — This is the 89.9% figure. It is the DEFAULT-threshold accuracy and must never be paired with the 0.75 precision/recall/F1.
- `accuracy_at_075` — Accuracy at the production threshold. Quote this alongside precision/recall/F1 at 0.75, or drop accuracy entirely.

## Topics

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_sentences_in_topic_model` | 202,031 | Analysis-ready interoceptive sentences that entered BERTopic. | results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet (row count) |
| `n_topics_raw` | 224 | Topics discovered by BERTopic before LLM-guided reduction. | results/topic_analysis/pos-repr/llm_reduced/reduction_config.json (topics_before) |
| `n_topics_reduced` | 169 | Topics remaining after LLM-guided within-domain merging. | results/topic_analysis/pos-repr/llm_reduced/reduction_config.json (topics_after) |
| `n_topics_interoceptive` | 95 | Reduced topics assigned to one of the 10 interoceptive body-system domains. | computed from results/topic_analysis/pos-repr/llm_reduced/topic_summary.csv (domain column) |
| `n_topics_non_interoceptive` | 74 | Reduced topics labelled non-interoceptive (drug identity, route, timing, clinical context). | computed from results/topic_analysis/pos-repr/llm_reduced/topic_summary.csv (domain column) |
| `n_sentences_in_interoceptive_topics` | 73,977 | Sentences assigned to the 95 interoceptive topics, across all class labels. | computed from results/topic_analysis/pos-repr/llm_reduced/topic_summary.csv (sum of count) |
| `n_sentences_in_non_interoceptive_topics` | 35,140 | Sentences assigned to non-interoceptive topics; retained in group-comparison denominators. | computed from results/topic_analysis/pos-repr/llm_reduced/topic_summary.csv (sum of count) |
| `sentences_per_domain` | see table below | Sentence counts per interoceptive domain, across all class labels. | computed from results/topic_analysis/pos-repr/llm_reduced/topic_summary.csv |
| `topics_per_domain` | see table below | Reduced topic counts per interoceptive domain. | computed from results/topic_analysis/pos-repr/llm_reduced/topic_summary.csv |
| `n_domains` | 10 | Distinct interoceptive domains actually carrying at least one topic. | computed from results/topic_analysis/pos-repr/llm_reduced/topic_summary.csv |
| `n_outlier_sentences` | 92,914 | Interoceptive sentences HDBSCAN left unassigned (BERTopic topic -1). | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet (topic == -1) |
| `pct_outlier_sentences` | 45.99 | Outlier share of the interoceptive sentences entering the topic model. | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet |
| `n_non_outlier_sentences` | 109,117 | Classifier-positive sentences with any topic assignment, including non-interoceptive topics; the denominator of group-comparison shares. | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet |
| `n_reports_with_non_outlier_sentence` | 29,727 | Reports with at least one topic assignment, including non-interoceptive topics, before the drug-class exclusions (topic-model population). | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet |
| `topic_reduction_model` | gpt-4.1-mini | LLM that assigned topics to domains and proposed merges. | results/topic_analysis/pos-repr/llm_reduced/reduction_config.json |
| `n_topics_in_domains_premerge` | 150 | Raw topics assigned to the ten bodily domains before within-domain merging (after the one manual reassignment to non-interoceptive). | results/topic_analysis/pos-repr/llm_reduced/reduction_config.json (domain_counts, excluding non_interoceptive) |
| `n_merge_groups` | 24 | Within-domain merge groups proposed by the LLM and applied. | results/topic_analysis/pos-repr/llm_reduced/reduction_config.json (total_merge_groups) |
| `n_topics_removed_by_merging` | 55 | Reduction in topic count from merging. | computed: results/topic_analysis/pos-repr/llm_reduced/reduction_config.json topics_before - topics_after |
| `pct_topic_model_sentences_in_interoceptive_topics` | 36.62 | Percentage of the sentences entering topic modelling that end in an interoceptive topic. | computed: n_sentences_in_interoceptive_topics / n_sentences_in_topic_model |

**Notes**

- `pct_outlier_sentences` — Belongs in the limitations paragraph.
- `n_reports_with_non_outlier_sentence` — The class, domain and difficulty figures use this population minus the 'Excluded' reports (drug_class.reports_per_class_topic_population, nine labels summed).

### `topics.sentences_per_domain`

| Item | Value |
|---|---|
| cardiac | 8,068 |
| fatigue | 5,777 |
| gastrointestinal | 10,859 |
| hunger_thirst | 5,024 |
| pain | 11,813 |
| respiratory | 7,492 |
| somatosensory | 10,777 |
| thermoregulatory | 5,805 |
| urogenital | 4,549 |
| vestibular | 3,813 |

### `topics.topics_per_domain`

| Item | Value |
|---|---|
| cardiac | 3 |
| fatigue | 6 |
| gastrointestinal | 14 |
| hunger_thirst | 2 |
| pain | 19 |
| respiratory | 9 |
| somatosensory | 22 |
| thermoregulatory | 11 |
| urogenital | 2 |
| vestibular | 7 |

## Drug class

| Key | Value | Definition | Source |
|---|---|---|---|
| `reports_excluded_from_class_analyses` | see table below | Reports whose class is 'Excluded' (Pharmaceuticals and Inhalants vaults; harmala/B. caapi reports without a qualifying psychedelic co-substance; manual exclusions), per population; they enter no class analysis and no pooled reference computed inside one. | computed from data/processed/report_classes.parquet (drug_class == 'Excluded') joined to populations (a), (b), (c) |
| `harmala_rule_counts` | see table below | Harmala_Alkaloids and Banisteriopsis_caapi reports kept as Psychedelic (qualifying co-substance in the dose chart or title) vs excluded, whole corpus. | computed from data/processed/report_classes.parquet (class_rule) |
| `reports_per_class_all_corpus` | see table below | (a) Every report in the corpus, mapped to its drug class by primary drug_key. | computed from data/reports.parquet with the report-level class table (data/processed/report_classes.parquet) |
| `reports_per_class_any_interoceptive` | see table below | (b) Reports with at least one analysis-ready interoceptive sentence, by drug class. | computed from data/processed/classified_sentences.parquet |
| `reports_per_class_topic_population` | see table below | (c) Reports with at least one non-outlier interoceptive sentence, by drug class; the population every topic-track and domain-track figure is actually built from. | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet (topic != -1) |
| `pct_interoceptive_sentences_per_class` | see table below | Interoceptive share of each class's analysis-ready sentences. | computed from data/processed/classified_sentences.parquet (analysis-ready rows) |
| `n_sentences_per_class` | see table below | Analysis-ready sentences per drug class. | computed from data/processed/classified_sentences.parquet (analysis-ready rows) |
| `n_interoceptive_sentences_per_class` | see table below | Analysis-ready interoceptive sentences per drug class. | computed from data/processed/classified_sentences.parquet (analysis-ready rows) |
| `eight_class_report_sums` | see table below | Eight-class totals for populations (a), (b) and (c), for cross-checking any figure subtitle. | computed: sums of the three populations over DRUG_CLASS_ORDER |
| `topic_doc_2_4_population_match` | reports_per_class_topic_population | Which of the three computed populations the per-class Ns in results/intero_comparison/figures/stats/drug_class_stats.csv reproduce. | computed: per-class n_class in results/intero_comparison/figures/stats/drug_class_stats.csv compared against populations (a), (b) and (c) |
| `share_interoceptive_sentences_per_class` | see table below | Interoceptive share of each class's analysis-ready sentences, to 6 decimals (pct_interoceptive_sentences_per_class is rounded to 2 decimals of a percentage, which can be ambiguous at one decimal). | computed: n_interoceptive_sentences_per_class / n_sentences_per_class |

**Notes**

- `harmala_rule_counts` — Report 67347 (B. caapi, kept by the title rule) is excluded by hand and counted under manual_excluded, not here.
- `reports_per_class_all_corpus` — Eight-class sum 33,679 (the remainder is 'Other').
- `reports_per_class_any_interoceptive` — Eight-class sum 29,352.
- `reports_per_class_topic_population` — Eight-class sum 25,424. THIS is the panel denominator to quote.
- `topic_doc_2_4_population_match` — The drug-class statistics table uses population (c), reports with at least one non-outlier interoceptive sentence.

### `drug_class.reports_excluded_from_class_analyses`

| Item | Value |
|---|---|
| all_corpus | 923 |
| any_interoceptive | 796 |
| topic_population | 687 |
| all_corpus_by_rule | excluded_key: 796, harmala_excluded: 126, manual_excluded: 1 |

### `drug_class.harmala_rule_counts`

| Item | Value |
|---|---|
| kept | 316 |
| excluded | 126 |
| kept_by_key | Harmala_Alkaloids: 240, Banisteriopsis_caapi: 76 |
| excluded_by_key | Harmala_Alkaloids: 120, Banisteriopsis_caapi: 6 |

### `drug_class.reports_per_class_all_corpus`

| Item | Value |
|---|---|
| Psychedelic | 13,818 |
| Dissociative | 4,234 |
| Empathogen | 1,977 |
| Stimulant | 3,097 |
| Cannabinoid | 3,026 |
| Opioid | 2,437 |
| Depressant | 3,271 |
| Deliriant | 1,819 |
| Other | 5,807 |

### `drug_class.reports_per_class_any_interoceptive`

| Item | Value |
|---|---|
| Psychedelic | 12,322 |
| Dissociative | 3,688 |
| Empathogen | 1,628 |
| Stimulant | 2,634 |
| Cannabinoid | 2,616 |
| Opioid | 2,162 |
| Depressant | 2,648 |
| Deliriant | 1,654 |
| Other | 4,372 |

### `drug_class.reports_per_class_topic_population`

| Item | Value |
|---|---|
| Psychedelic | 10,796 |
| Dissociative | 3,173 |
| Empathogen | 1,409 |
| Stimulant | 2,295 |
| Cannabinoid | 2,245 |
| Opioid | 1,854 |
| Depressant | 2,158 |
| Deliriant | 1,494 |
| Other | 3,616 |

### `drug_class.pct_interoceptive_sentences_per_class`

| Item | Value |
|---|---|
| Psychedelic | 8.06 |
| Dissociative | 8.78 |
| Empathogen | 9.96 |
| Stimulant | 11.4 |
| Cannabinoid | 9.69 |
| Opioid | 14.75 |
| Depressant | 10.7 |
| Deliriant | 12.15 |
| Other | 13.86 |

### `drug_class.n_sentences_per_class`

| Item | Value |
|---|---|
| Psychedelic | 947,545 |
| Dissociative | 221,901 |
| Empathogen | 98,132 |
| Stimulant | 138,192 |
| Cannabinoid | 160,119 |
| Opioid | 90,636 |
| Depressant | 113,470 |
| Deliriant | 90,077 |
| Other | 175,661 |

### `drug_class.n_interoceptive_sentences_per_class`

| Item | Value |
|---|---|
| Psychedelic | 76,378 |
| Dissociative | 19,487 |
| Empathogen | 9,778 |
| Stimulant | 15,755 |
| Cannabinoid | 15,518 |
| Opioid | 13,373 |
| Depressant | 12,146 |
| Deliriant | 10,940 |
| Other | 24,355 |

### `drug_class.eight_class_report_sums`

| Item | Value |
|---|---|
| a | 33,679 |
| b | 29,352 |
| c | 25,424 |

### `drug_class.share_interoceptive_sentences_per_class`

| Item | Value |
|---|---|
| Psychedelic | 0.080606 |
| Dissociative | 0.087818 |
| Empathogen | 0.099641 |
| Stimulant | 0.114008 |
| Cannabinoid | 0.096915 |
| Opioid | 0.147546 |
| Depressant | 0.107042 |
| Deliriant | 0.121452 |
| Other | 0.138648 |

## Difficulty

| Key | Value | Definition | Source |
|---|---|---|---|
| `rule_mainline` | difficult-dominant | Over the reports with at least one non-outlier interoceptive sentence, a report is Difficult if its Erowid categories intersect {Difficult Experiences, Bad Trips, Train Wrecks & Trip Disasters, Health Problems, Overdose}; else Positive if they intersect {Glowing Experiences, Mystical Experiences, Health Benefits}; else excluded — i.e. ties break toward Difficult (src/visualization/intero_comparison_figures.py::_assign_difficulty with DIFFICULTY_CATS from src/core/style.py). | src/core/style.py::DIFFICULTY_CATS + src/visualization/intero_comparison_figures.py::_assign_difficulty |
| `n_per_group_mainline` | see table below | Report counts per difficulty group under the mainline difficult-dominant rule. | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet (categories, topic != -1) |
| `n_per_group_ties_to_positive` | see table below | Alternative rule: same tag sets, but reports carrying both category types are counted as Positive (ties toward Glowing). | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet |
| `n_per_group_mixed_excluded` | see table below | Alternative rule: same tag sets, but reports carrying both category types are dropped entirely. | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet |
| `n_reports_both_categories` | 755 | Reports carrying at least one difficult tag and at least one positive tag; the reports the tie-break rule decides. | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet |
| `n_total_classified` | 13,123 | Reports entering the difficulty contrast under the mainline rule. | computed: sum of the mainline groups |
| `difficulty_tag_sets` | see table below | The Erowid category tags defining each difficulty group. | src/core/style.py::DIFFICULTY_CATS |
| `n_reports_population` | 29,040 | Reports with at least one non-outlier sentence inside the taxonomy (eight classes plus Other): the population the difficulty and social-setting rules are applied to. | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet (topic != -1, Excluded reports removed) |

**Notes**

- `rule_mainline` — This is the definition to state in Methods.
- `n_per_group_mainline` — Reproduces n_difficult / n_positive in difficulty_stats.csv (Excluded reports removed from both, as in the class figures).
- `n_reports_both_categories` — The tie-break moves this many reports between groups, which is why the rule has to be stated.

### `difficulty.n_per_group_mainline`

| Item | Value |
|---|---|
| Difficult | 7,863 |
| Positive | 5,260 |

### `difficulty.n_per_group_ties_to_positive`

| Item | Value |
|---|---|
| Difficult | 7,108 |
| Positive | 6,015 |

### `difficulty.n_per_group_mixed_excluded`

| Item | Value |
|---|---|
| Difficult | 7,108 |
| Positive | 5,260 |

### `difficulty.difficulty_tag_sets`

| Item | Value |
|---|---|
| Difficult | Bad Trips; Difficult Experiences; Health Problems; Overdose; Train Wrecks & Trip Disasters |
| Positive | Glowing Experiences; Health Benefits; Mystical Experiences |

## Social setting

| Key | Value | Definition | Source |
|---|---|---|---|
| `rule_mainline` | first match in SOCIAL_CATS declaration order | Over the reports with at least one non-outlier interoceptive sentence, the first matching SOCIAL_CATS group in declaration order (Alone, then Small Group (2-9), then Large/Public) wins; reports matching none are excluded (src/visualization/intero_comparison_figures.py::_assign_social). | src/core/style.py::SOCIAL_CATS + src/visualization/intero_comparison_figures.py::_assign_social |
| `n_per_group` | see table below | Report counts per social-setting group under the mainline rule. | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet (categories, topic != -1) |
| `n_unassigned` | 8,506 | Reports in the topic population with no social-setting tag; excluded from the contrast. | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet |
| `n_total_classified` | 20,534 | Reports entering the social-setting comparison. | computed: sum of the three groups |
| `social_tag_sets` | see table below | The Erowid category tags defining each social-setting group. | src/core/style.py::SOCIAL_CATS |
| `n_reports_population` | 29,040 | Reports with at least one non-outlier sentence inside the taxonomy (eight classes plus Other): the population the difficulty and social-setting rules are applied to. | computed from results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet (topic != -1, Excluded reports removed) |

**Notes**

- `n_per_group` — Reproduces the group Ns in social_setting_stats.csv (Excluded reports removed).

### `social.n_per_group`

| Item | Value |
|---|---|
| Alone | 9,059 |
| Small Group | 9,800 |
| Large/Public | 1,675 |

### `social.social_tag_sets`

| Item | Value |
|---|---|
| Alone | Alone |
| Small Group | Small Group (2-9) |
| Large/Public | Club / Bar; Festival / Lg. Crowd; Group Ceremony; Large Group (10+); Large Party; Rave / Dance Event |

## Decoding

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_reports` | 21,039 | Reports entering the drug-class decoding analysis after its own filters. | results/decoding/config.json (n_reports) |
| `n_classes` | 13 | Drug classes in the decoding taxonomy (psychedelics split by named substance and chemotype; Other dropped). | results/decoding/config.json (class_order) |
| `n_test` | 4,208 | Reports in the held-out decoding test set. | results/decoding/metrics/classification_report_best.csv |
| `best_feature_set` | InteroProb+Topic (105d) | Feature set of the best decoding model. | results/decoding/config.json (best_feature_set) |
| `best_model` | Logistic Regression | Estimator of the best decoding model. | results/decoding/config.json (best_model) |
| `macro_f1_test` | 0.2323 | Held-out macro-F1 of the best decoding model. | results/decoding/metrics/test_results.csv |
| `accuracy_test` | 0.2365 | Held-out accuracy of the best decoding model. | results/decoding/metrics/test_results.csv |
| `balanced_accuracy_test` | 0.2687 | Held-out balanced accuracy of the best decoding model. | results/decoding/metrics/test_results.csv |
| `macro_f1_cv_mean` | 0.2338 | Cross-validated macro-F1 (mean over 5 folds) for the best model. | results/decoding/metrics/cv_results.csv |
| `macro_f1_cv_sd` | 0.0078 | Cross-validated macro-F1 standard deviation over 5 folds. | results/decoding/metrics/cv_results.csv |
| `chance_macro_f1` | 0.0766 | Stratified-chance baseline macro-F1. | results/decoding/metrics/cv_results.csv |
| `chance_accuracy` | 0.087 | Stratified-chance baseline accuracy. | results/decoding/metrics/cv_results.csv |
| `ratio_to_chance` | 3.03 | Fold improvement of the best model's macro-F1 over stratified chance. | computed: results/decoding/metrics/test_results.csv test_f1_macro / results/decoding/metrics/cv_results.csv stratified-chance f1 |
| `ratio_to_chance_cv` | 3.05 | Fold improvement of the best model's cross-validated macro-F1 (mean over 5 folds) over the stratified-chance baseline macro-F1. This is the ratio the manuscript quotes. | computed: results/decoding/metrics/cv_results.csv cv_f1_macro_mean (best model) / results/decoding/metrics/cv_results.csv stratified-chance cv_f1_macro_mean |
| `best_class` | see table below | Most decodable drug class and its held-out F1. | results/decoding/metrics/classification_report_best.csv |
| `worst_class` | see table below | Least decodable drug class and its held-out F1. | results/decoding/metrics/classification_report_best.csv |
| `f1_per_class` | see table below | Held-out F1 per drug class for the best decoding model. | results/decoding/metrics/classification_report_best.csv |
| `macro_f1_by_feature_set` | see table below | Held-out macro-F1 for each feature set: domain-only (10d), topic-only (95d), domain+topic (105d), interoceptive-probability-only (10d) and interoceptive-probability+topic (105d). | results/decoding/metrics/test_results.csv |

**Notes**

- `macro_f1_by_feature_set` — The domain-vs-topic contrast (0.113 vs 0.200) is the within-domain-granularity claim.

### `decoding.best_class`

| Item | Value |
|---|---|
| class | Stimulant |
| f1 | 0.3255 |

### `decoding.worst_class`

| Item | Value |
|---|---|
| class | Tryptamine |
| f1 | 0.0732 |

### `decoding.f1_per_class`

| Item | Value |
|---|---|
| Cannabinoid | 0.1898 |
| DMT | 0.2355 |
| Deliriant | 0.2685 |
| Depressant | 0.2198 |
| Dissociative | 0.2861 |
| Empathogen | 0.2243 |
| LSD | 0.2386 |
| Lysergamide | 0.2346 |
| Opioid | 0.3238 |
| Phenethylamine | 0.1695 |
| Psilocybin | 0.2309 |
| Stimulant | 0.3255 |
| Tryptamine | 0.0732 |

### `decoding.macro_f1_by_feature_set`

| Item | Value |
|---|---|
| Domain (10d) | 0.1302 |
| Topic (95d) | 0.2043 |
| Domain+Topic (105d) | 0.2043 |
| InteroProb (10d) | 0.1204 |
| InteroProb+Topic (105d) | 0.2323 |

## Robustness (API vs local pipeline)

| Key | Value | Definition | Source |
|---|---|---|---|
| `label_agreement_n` | 19,266 | Sentences on which the two labeling LLMs agree, of the 20K sample. | results/pipeline_comparison/comparison_summary.txt (parsed) |
| `label_agreement_pct` | 96.3 | Percentage label agreement between gpt-4.1-mini and Qwen3.5-27B on the 20K stratified sample. | results/pipeline_comparison/comparison_summary.txt (parsed) |
| `label_agreement_total` | 20,000 | Sentences compared at the labeling stage. | results/pipeline_comparison/comparison_summary.txt (parsed) |
| `label_kappa` | 0.802 | Cohen's kappa for the two labeling LLMs on the 20K sample. | results/pipeline_comparison/comparison_summary.txt (parsed) |
| `corpus_agreement_n` | 2,026,733 | Sentences on which the two full pipelines agree at threshold 0.75. | results/pipeline_comparison/comparison_summary.txt (parsed) |
| `corpus_agreement_pct` | 96.5 | Percentage classification agreement between the two pipelines over all 2.1M sentences. | results/pipeline_comparison/comparison_summary.txt (parsed) |
| `corpus_agreement_total` | 2,099,215 | Sentences compared at the classification stage. | results/pipeline_comparison/comparison_summary.txt (parsed) |
| `corpus_kappa` | 0.809 | Cohen's kappa between the two pipelines over all sentences. | results/pipeline_comparison/comparison_summary.txt (parsed) |
| `probability_correlation_r` | 0.9381 | Pearson correlation of the two pipelines' interoceptive probabilities. | results/pipeline_comparison/comparison_summary.txt (parsed) |
| `local_pipeline_interoceptive_n` | 217,406 | Interoceptive sentences found by the fully local pipeline (Qwen3.5-27B labels + Qwen3-Embedding-8B). | results/pipeline_comparison/comparison_summary.txt (parsed) |
| `local_pipeline_interoceptive_pct` | 10.4 | Interoceptive rate of the local pipeline. | results/pipeline_comparison/comparison_summary.txt (parsed) |
| `drug_class_rank_correlation_rho` | 0.976 | Spearman correlation of the eight drug classes' interoceptive rates between the two pipelines. | results/pipeline_comparison/comparison_summary.txt (parsed) |
| `summary_file_reference_models` | GPT-4.1-mini + Qwen3-Embedding-4B; Qwen3.5-27B  + Qwen3-Embedding-8B | Model pair named in the header of the committed comparison summary. | results/pipeline_comparison/comparison_summary.txt (parsed) |

**Notes**

- `summary_file_reference_models` — The header on disk must read Qwen3-Embedding-4B for the reference pipeline. Check this value before quoting; regenerate the .txt if it is stale.

## Key effect sizes

| Key | Value | Definition | Source |
|---|---|---|---|
| `stimulant_cardiac_d` | see table below | Cohen's d for the heart-rate topic (T0, cardiac domain) in stimulant reports vs all other classes. | results/intero_comparison/figures/stats/drug_class_stats.csv |
| `opioid_pain_d` | see table below | Cohen's d for the pain topic (T5) in opioid reports vs all other classes. | results/intero_comparison/figures/stats/drug_class_stats.csv |
| `deliriant_urogenital_d` | see table below | Cohen's d for the bathroom/urination topic (T4, urogenital domain) in deliriant reports vs all other classes. | results/intero_comparison/figures/stats/drug_class_stats.csv |
| `psychedelic_nausea_d` | see table below | Cohen's d for the nausea topic (T1, gastrointestinal domain) in psychedelic reports vs all other classes. | results/intero_comparison/figures/stats/drug_class_stats.csv |
| `heart_rate_difficult_vs_positive` | see table below | Heart-rate topic (T0) proportion in difficult vs positive reports, with Cohen's d. | results/intero_comparison/figures/stats/difficulty_stats.csv |
| `topic_effect_mean_shares` | see table below | Mean topic share in the class and in the other classes, to 6 decimals, for the four topic effects above (their *_pct fields are rounded to 2 decimals of a percentage). | results/intero_comparison/figures/stats/drug_class_stats.csv |

**Notes**

- `heart_rate_difficult_vs_positive` — This is the effect to quote.

### `effect_sizes.stimulant_cardiac_d`

| Item | Value |
|---|---|
| cohens_d | 0.4051 |
| ci | 0.3623; 0.4479 |
| mean_class_pct | 12.13 |
| mean_rest_pct | 5.22 |
| n_class | 2,295 |
| n_rest | 26,745 |
| p_fdr | 2.166e-39 |
| topic_label | T0: heart, rate, heart rate |

### `effect_sizes.opioid_pain_d`

| Item | Value |
|---|---|
| cohens_d | 0.317 |
| ci | 0.2699; 0.3641 |
| mean_class_pct | 5.15 |
| mean_rest_pct | 1.91 |
| n_class | 1,854 |
| n_rest | 27,186 |
| p_fdr | 1.64942e-16 |
| topic_label | T5: pain, hurt, painful |

### `effect_sizes.deliriant_urogenital_d`

| Item | Value |
|---|---|
| cohens_d | 0.2629 |
| ci | 0.2108; 0.315 |
| mean_class_pct | 5.38 |
| mean_rest_pct | 2.46 |
| n_class | 1,494 |
| n_rest | 27,546 |
| p_fdr | 6.45815e-12 |
| topic_label | T4: bathroom, pee, urinate |

### `effect_sizes.psychedelic_nausea_d`

| Item | Value |
|---|---|
| cohens_d | 0.244 |
| ci | 0.2201; 0.2678 |
| mean_class_pct | 4.92 |
| mean_rest_pct | 2.03 |
| n_class | 10,796 |
| n_rest | 18,244 |
| p_fdr | 1.4863e-69 |
| topic_label | T1: nausea, nauseous, nausea nausea |

### `effect_sizes.heart_rate_difficult_vs_positive`

| Item | Value |
|---|---|
| mean_difficult_pct | 9.48 |
| mean_positive_pct | 4.09 |
| cohens_d | 0.2818 |
| ci | 0.2467; 0.3169 |
| n_difficult | 7,863 |
| n_positive | 5,260 |
| p_fdr | 1.41307e-63 |

### `effect_sizes.topic_effect_mean_shares`

| Item | Value |
|---|---|
| stimulant_cardiac_d | mean_class_share: 0.1213, mean_rest_share: 0.052164 |
| opioid_pain_d | mean_class_share: 0.051495, mean_rest_share: 0.019106 |
| deliriant_urogenital_d | mean_class_share: 0.053791, mean_rest_share: 0.024584 |
| psychedelic_nausea_d | mean_class_share: 0.049204, mean_rest_share: 0.020283 |

## Cardiac subcoding and appraisal (Fig. 5)

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_sentences_coded` | 8,068 | Cardiac-topic sentences sent for subcoding (gpt-4.1-mini, temperature 0, one sentence of context either side). | recomputed by src/visualization/manuscript/fig5_cardiac.py::load_codes from results/revision/cardiac_subcoding/cardiac_codes.parquet; printed in figures/fig5_cardiac_legend.md (legend (excl.n_requests)) |
| `n_parse_failures` | 8 | Subcoding requests that returned an invalid value and were dropped. | recomputed by src/visualization/manuscript/fig5_cardiac.py::load_codes from results/revision/cardiac_subcoding/cardiac_codes.parquet; printed in figures/fig5_cardiac_legend.md (legend (excl.n_parse_fail)) |
| `n_excluded_class` | 153 | Successfully coded sentences dropped because their report's class is 'Excluded' (report_classes.parquet). | recomputed by src/visualization/manuscript/fig5_cardiac.py::load_codes from results/revision/cardiac_subcoding/cardiac_codes.parquet; printed in figures/fig5_cardiac_legend.md (legend (excl.n_excluded_class)) |
| `n_coded_in_taxonomy` | 7,907 | Successfully coded sentences from reports inside the drug-class taxonomy; the denominator of not_cardiac_share. | recomputed by src/visualization/manuscript/fig5_cardiac.py::load_codes from results/revision/cardiac_subcoding/cardiac_codes.parquet; printed in figures/fig5_cardiac_legend.md (legend (excl.n_ok_after_class_exclusion)) |
| `n_not_cardiac` | 573 | Sentences the model coded not cardiac (metaphor, 'heart' as emotion, another person's heart); excluded from all Fig. 5 shares. | recomputed by src/visualization/manuscript/fig5_cardiac.py::load_codes from results/revision/cardiac_subcoding/cardiac_codes.parquet; printed in figures/fig5_cardiac_legend.md (legend (excl.n_not_cardiac)) |
| `not_cardiac_share` | 0.07247 | Share of coded in-taxonomy sentences coded not cardiac. | computed: n_not_cardiac / n_coded_in_taxonomy |
| `n_cardiac_sentences` | 7,334 | Cardiac sentences analysed in Fig. 5b-d (all classes including Other). | figures/fig5_cardiac_composition.csv (sum of total); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `n_cardiac_reports` | 4,320 | Distinct reports contributing the analysed cardiac sentences. | recomputed by src/visualization/manuscript/fig5_cardiac.py::load_codes from results/revision/cardiac_subcoding/cardiac_codes.parquet; printed in figures/fig5_cardiac_legend.md (legend (excl.n_reports)) |
| `direction_share` | see table below | Share of the analysed cardiac sentences per coded direction. | figures/fig5_cardiac_composition.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `appraisal_share` | see table below | Share of the analysed cardiac sentences per coded appraisal. | figures/fig5_cardiac_composition.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `threatening_share_pooled` | 0.40674 | Share of all analysed cardiac sentences (eight classes plus Other) appraised threatening; the dashed reference line in Fig. 5c. | figures/fig5_cardiac_class_shares.csv (All classes); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `threatening_share_pooled_ci` | 0.39555; 0.41802 | Wilson 95% CI of threatening_share_pooled. | figures/fig5_cardiac_class_shares.csv (All classes); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `n_cardiac_by_class` | see table below | Analysed cardiac sentences per drug class (Fig. 5c row labels; Other not drawn). | figures/fig5_cardiac_class_shares.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `threatening_share_by_class` | see table below | Per class, share of its cardiac sentences appraised threatening (Fig. 5c filled markers). | figures/fig5_cardiac_class_shares.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `threatening_share_ci_by_class` | see table below | Wilson 95% CI of threatening_share_by_class. | figures/fig5_cardiac_class_shares.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `increased_share_pooled` | 0.59667 | Share of all analysed cardiac sentences coded increased rate. | figures/fig5_cardiac_class_shares.csv (All classes); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `increased_share_by_class` | see table below | Per class, share of its cardiac sentences coded increased rate (Fig. 5c hollow markers). | figures/fig5_cardiac_class_shares.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `positive_vs_difficult_pooled` | see table below | Threatening share in Positive- vs Difficult-tagged reports pooled over all classes including Other (difficult-dominant rule), Wilson CIs, two-sided Fisher's exact test; sentences treated as independent. | figures/fig5_cardiac_difficulty.csv (All classes); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `n_untagged_cardiac_sentences` | 2,981 | Cardiac sentences from reports with neither difficulty tag type; in Fig. 5b-c only. | figures/fig5_cardiac_difficulty.csv (All classes, n_untagged); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `n_positive_by_class` | see table below | Cardiac sentences from Positive-tagged reports per class (Fig. 5d P counts). | figures/fig5_cardiac_difficulty.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `n_difficult_by_class` | see table below | Cardiac sentences from Difficult-tagged reports per class (Fig. 5d D counts). | figures/fig5_cardiac_difficulty.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `threatening_share_positive_by_class` | see table below | Per class, threatening share among cardiac sentences from Positive-tagged reports. | figures/fig5_cardiac_difficulty.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `threatening_share_difficult_by_class` | see table below | Per class, threatening share among cardiac sentences from Difficult-tagged reports. | figures/fig5_cardiac_difficulty.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `positive_vs_difficult_p_by_class` | see table below | Raw two-sided Fisher's exact p, Difficult vs Positive, per class; null where a group has fewer than style.MIN_N sentences (not tested). | figures/fig5_cardiac_difficulty.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `positive_vs_difficult_q_by_class` | see table below | BH-FDR q over the eight analysed classes that clear MIN_N; null = not tested. Other is outside the family (raw p only). | figures/fig5_cardiac_difficulty.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `positive_vs_difficult_classes_tested` | Stimulant; Empathogen; Psychedelic; Dissociative; Cannabinoid | Analysed classes with at least MIN_N cardiac sentences in both groups. | figures/fig5_cardiac_difficulty.csv (in_fdr_family); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `positive_vs_difficult_classes_fdr_significant` | Stimulant; Empathogen; Psychedelic; Dissociative; Cannabinoid | Tested classes whose Positive-vs-Difficult difference survives q < 0.05. | figures/fig5_cardiac_difficulty.csv (q < 0.05); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `appraisal_logit_or_vs_psychedelic` | see table below | Odds ratio of threatening (vs other appraisals) for each class relative to Psychedelic, adjusted for direction; logistic regression, cluster-robust SEs by report. | figures/fig5_cardiac_appraisal_model.csv (model main, term drug_class); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `appraisal_logit_or_ci_vs_psychedelic` | see table below | 95% CI (cluster-robust) of appraisal_logit_or_vs_psychedelic. | figures/fig5_cardiac_appraisal_model.csv (model main, term drug_class); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `appraisal_logit_p_vs_psychedelic` | see table below | Wald p of each class coefficient in the adjusted appraisal logit. | figures/fig5_cardiac_appraisal_model.csv (model main, term drug_class); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `appraisal_logit_or_vs_increased` | see table below | Odds ratio of threatening for each direction relative to increased, adjusted for class. | figures/fig5_cardiac_appraisal_model.csv (model main, term direction); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `appraisal_logit_or_ci_vs_increased` | see table below | 95% CI (cluster-robust) of appraisal_logit_or_vs_increased. | figures/fig5_cardiac_appraisal_model.csv (model main, term direction); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `appraisal_logit_n` | see table below | Sentences and report clusters in the adjusted appraisal logit. | figures/fig5_cardiac_appraisal_model.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `appraisal_logit_block_class` | see table below | Cluster-robust Wald block test of all class terms in the main model. | figures/fig5_cardiac_appraisal_model.csv (block: drug_class); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `appraisal_logit_block_direction` | see table below | Cluster-robust Wald block test of all direction terms in the main model. | figures/fig5_cardiac_appraisal_model.csv (block: direction); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `appraisal_logit_block_interaction` | see table below | Cluster-robust Wald block test of the class-by-direction interaction terms in the interaction model. | figures/fig5_cardiac_appraisal_model.csv (block: drug_class:direction); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `increased_only_threatening_share_pooled` | 0.40996 | Threatening share among increased-rate cardiac sentences, all classes. | figures/fig5_cardiac_increased_only.csv (All classes); recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |
| `increased_only_threatening_share_by_class` | see table below | Per class, threatening share among increased-rate cardiac sentences only. | figures/fig5_cardiac_increased_only.csv; recomputed by src/visualization/manuscript/fig5_cardiac.py functions and checked equal |

**Notes**

- `positive_vs_difficult_q_by_class` — Tests treat sentences as independent; several sentences can come from one report (Fig. 5 legend).

### `cardiac.direction_share`

| Item | Value |
|---|---|
| increased | 0.59667 |
| unspecified | 0.27216 |
| decreased | 0.08399 |
| irregular | 0.04718 |

### `cardiac.appraisal_share`

| Item | Value |
|---|---|
| threatening | 0.40674 |
| neutral | 0.53422 |
| positive | 0.05904 |

### `cardiac.n_cardiac_by_class`

| Item | Value |
|---|---|
| Stimulant | 1,343 |
| Empathogen | 305 |
| Psychedelic | 2,086 |
| Dissociative | 456 |
| Cannabinoid | 1,193 |
| Deliriant | 329 |
| Depressant | 277 |
| Opioid | 214 |
| Other | 1,131 |

### `cardiac.threatening_share_by_class`

| Item | Value |
|---|---|
| Stimulant | 0.36039 |
| Empathogen | 0.40984 |
| Psychedelic | 0.40268 |
| Dissociative | 0.37939 |
| Cannabinoid | 0.53311 |
| Deliriant | 0.4772 |
| Depressant | 0.44765 |
| Opioid | 0.40187 |
| Other | 0.31653 |

### `cardiac.threatening_share_ci_by_class`

| Item | Value |
|---|---|
| Stimulant | 0.33514; 0.38643 |
| Empathogen | 0.3561; 0.46582 |
| Psychedelic | 0.38184; 0.42389 |
| Dissociative | 0.33603; 0.42476 |
| Cannabinoid | 0.50474; 0.56127 |
| Deliriant | 0.42381; 0.53113 |
| Depressant | 0.39021; 0.50653 |
| Opioid | 0.33847; 0.46873 |
| Other | 0.29009; 0.34422 |

### `cardiac.increased_share_by_class`

| Item | Value |
|---|---|
| Stimulant | 0.65525 |
| Empathogen | 0.60328 |
| Psychedelic | 0.56616 |
| Dissociative | 0.58991 |
| Cannabinoid | 0.67142 |
| Deliriant | 0.54711 |
| Depressant | 0.50903 |
| Opioid | 0.42056 |
| Other | 0.57471 |

### `cardiac.positive_vs_difficult_pooled`

| Item | Value |
|---|---|
| share_positive | 0.2204 |
| share_difficult | 0.56786 |
| ci_positive | 0.19295; 0.25054 |
| ci_difficult | 0.55152; 0.58405 |
| n_positive | 794 |
| n_difficult | 3,559 |
| fisher_odds_ratio | 4.648 |
| p | 3.078e-73 |

### `cardiac.n_positive_by_class`

| Item | Value |
|---|---|
| Stimulant | 98 |
| Empathogen | 75 |
| Psychedelic | 355 |
| Dissociative | 57 |
| Cannabinoid | 44 |
| Deliriant | 13 |
| Depressant | 26 |
| Opioid | 26 |
| Other | 100 |

### `cardiac.n_difficult_by_class`

| Item | Value |
|---|---|
| Stimulant | 475 |
| Empathogen | 122 |
| Psychedelic | 948 |
| Dissociative | 212 |
| Cannabinoid | 927 |
| Deliriant | 208 |
| Depressant | 117 |
| Opioid | 92 |
| Other | 458 |

### `cardiac.threatening_share_positive_by_class`

| Item | Value |
|---|---|
| Stimulant | 0.15306 |
| Empathogen | 0.17333 |
| Psychedelic | 0.23944 |
| Dissociative | 0.29825 |
| Cannabinoid | 0.31818 |
| Deliriant | 0.30769 |
| Depressant | 0.23077 |
| Opioid | 0.19231 |
| Other | 0.16 |

### `cardiac.threatening_share_difficult_by_class`

| Item | Value |
|---|---|
| Stimulant | 0.59579 |
| Empathogen | 0.66393 |
| Psychedelic | 0.57489 |
| Dissociative | 0.52358 |
| Cannabinoid | 0.57929 |
| Deliriant | 0.55288 |
| Depressant | 0.55556 |
| Opioid | 0.59783 |
| Other | 0.5 |

### `cardiac.positive_vs_difficult_p_by_class`

| Item | Value |
|---|---|
| Stimulant | 2.157e-16 |
| Empathogen | 1.238e-11 |
| Psychedelic | 6.767e-28 |
| Dissociative | 0.002756 |
| Cannabinoid | 0.0008865 |
| Deliriant | _not computed_ |
| Depressant | _not computed_ |
| Opioid | _not computed_ |
| Other | 1.731e-10 |

### `cardiac.positive_vs_difficult_q_by_class`

| Item | Value |
|---|---|
| Stimulant | 5.393e-16 |
| Empathogen | 2.063e-11 |
| Psychedelic | 3.384e-27 |
| Dissociative | 0.002756 |
| Cannabinoid | 0.001108 |
| Deliriant | _not computed_ |
| Depressant | _not computed_ |
| Opioid | _not computed_ |

### `cardiac.appraisal_logit_or_vs_psychedelic`

| Item | Value |
|---|---|
| Stimulant | 0.8312 |
| Empathogen | 0.9997 |
| Dissociative | 0.9158 |
| Cannabinoid | 1.6885 |
| Deliriant | 1.3389 |
| Depressant | 1.2306 |
| Opioid | 1.0656 |
| Other | 0.6835 |

### `cardiac.appraisal_logit_or_ci_vs_psychedelic`

| Item | Value |
|---|---|
| Stimulant | 0.6955; 0.9935 |
| Empathogen | 0.7401; 1.3504 |
| Dissociative | 0.7168; 1.1699 |
| Cannabinoid | 1.4313; 1.9918 |
| Deliriant | 1.0054; 1.783 |
| Depressant | 0.9253; 1.6367 |
| Opioid | 0.7433; 1.5275 |
| Other | 0.5669; 0.8241 |

### `cardiac.appraisal_logit_p_vs_psychedelic`

| Item | Value |
|---|---|
| Stimulant | 0.04218 |
| Empathogen | 0.9987 |
| Dissociative | 0.4814 |
| Cannabinoid | 5.168e-10 |
| Deliriant | 0.04585 |
| Depressant | 0.1538 |
| Opioid | 0.7296 |
| Other | 6.673e-05 |

### `cardiac.appraisal_logit_or_vs_increased`

| Item | Value |
|---|---|
| unspecified | 1.1066 |
| decreased | 0.513 |
| irregular | 1.4154 |

### `cardiac.appraisal_logit_or_ci_vs_increased`

| Item | Value |
|---|---|
| unspecified | 0.9837; 1.2449 |
| decreased | 0.4163; 0.6322 |
| irregular | 1.1248; 1.7811 |

### `cardiac.appraisal_logit_n`

| Item | Value |
|---|---|
| n_sentences | 7,334 |
| n_report_clusters | 4,320 |

### `cardiac.appraisal_logit_block_class`

| Item | Value |
|---|---|
| chi2 | 107.35 |
| df | 8 |
| p | 1.333e-19 |

### `cardiac.appraisal_logit_block_direction`

| Item | Value |
|---|---|
| chi2 | 59.0516 |
| df | 3 |
| p | 9.372e-13 |

### `cardiac.appraisal_logit_block_interaction`

| Item | Value |
|---|---|
| chi2 | 70.4247 |
| df | 24 |
| p | 1.885e-06 |

### `cardiac.increased_only_threatening_share_by_class`

| Item | Value |
|---|---|
| Stimulant | 0.32955 |
| Empathogen | 0.39674 |
| Psychedelic | 0.42083 |
| Dissociative | 0.41264 |
| Cannabinoid | 0.56055 |
| Deliriant | 0.40556 |
| Depressant | 0.44681 |
| Opioid | 0.35556 |
| Other | 0.31692 |

## Four-level cardiac appraisal sensitivity

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_requests` | 8,068 | Cardiac-topic sentences sent in the four-level rerun (same sentences, context, model and settings as Fig. 5). | results/revision/cardiac_appraisal4/summary.json (sizes) |
| `n_ok_four_level` | 8,064 | Four-level requests that parsed with valid values. | results/revision/cardiac_appraisal4/summary.json (sizes) |
| `n_parse_failures_four_level` | 4 | Four-level requests with an invalid value. | computed: results/revision/cardiac_appraisal4/summary.json (sizes) n_requests - n_ok_four_level |
| `n_common_sentences` | 7,265 | Common set: sentences parsed ok and coded cardiac in both runs, from reports inside the drug-class taxonomy. All sensitivity values below use this set, so its three_level values differ slightly from the Fig. 5 ones. | results/revision/cardiac_appraisal4/summary.json (sizes) |
| `n_common_reports` | 4,280 | Reports contributing the common set. | results/revision/cardiac_appraisal4/summary.json (sizes) |
| `neutral_recoded_unpleasant` | see table below | Three-level neutral sentences coded unpleasant in the four-level run (count and share of three-level neutral). | results/revision/cardiac_appraisal4/appraisal_crosstab.csv |
| `threatening_recoded_unpleasant` | see table below | Three-level threatening sentences coded unpleasant in the four-level run. | results/revision/cardiac_appraisal4/appraisal_crosstab.csv |
| `threatening_kept_threatening` | see table below | Three-level threatening sentences still coded threatening in the four-level run. | results/revision/cardiac_appraisal4/appraisal_crosstab.csv |
| `pooled_threatening_share` | see table below | Pooled threatening share (all classes including Other) under each threat definition. | results/revision/cardiac_appraisal4/threat_shares.csv (All classes) |
| `pooled_threatening_share_ci` | see table below | Wilson 95% CI of pooled_threatening_share. | results/revision/cardiac_appraisal4/threat_shares.csv (All classes) |
| `threatening_share_by_class_three_level` | see table below | Per-class threatening share on the common set, three-level definition. | results/revision/cardiac_appraisal4/threat_shares.csv |
| `threatening_share_by_class_four_level_strict` | see table below | Per-class threatening share on the common set, four-level strict. | results/revision/cardiac_appraisal4/threat_shares.csv |
| `threatening_share_by_class_four_level_negative` | see table below | Per-class threatening-or-unpleasant share on the common set. | results/revision/cardiac_appraisal4/threat_shares.csv |
| `pooled_positive_to_difficult` | see table below | Pooled threatening share [Positive-tagged, Difficult-tagged reports] under each definition. | results/revision/cardiac_appraisal4/difficulty_contrast.csv (All classes) |
| `pooled_positive_to_difficult_p` | see table below | Two-sided Fisher's exact p for the pooled Positive vs Difficult contrast. | results/revision/cardiac_appraisal4/difficulty_contrast.csv (All classes) |
| `n_classes_tested` | see table below | Classes with at least MIN_N sentences in both groups, per definition. | results/revision/cardiac_appraisal4/difficulty_contrast.csv (in_fdr_family) |
| `classes_fdr_significant` | see table below | Tested classes whose Positive-vs-Difficult difference survives BH-FDR q < 0.05, per definition. | results/revision/cardiac_appraisal4/difficulty_contrast.csv (q < 0.05) |
| `dissociative_positive_vs_difficult_q` | see table below | BH-FDR q of the dissociative Positive-vs-Difficult contrast per definition. | results/revision/cardiac_appraisal4/difficulty_contrast.csv |
| `cannabinoid_or_vs_psychedelic` | see table below | Adjusted odds ratio (class + direction, cluster-robust by report), Cannabinoid vs Psychedelic, per definition. | results/revision/cardiac_appraisal4/adjusted_model.csv |
| `cannabinoid_or_ci_vs_psychedelic` | see table below | 95% CI of cannabinoid_or_vs_psychedelic. | results/revision/cardiac_appraisal4/adjusted_model.csv |
| `or_vs_psychedelic_three_level` | see table below | Adjusted odds ratio vs Psychedelic per class, common set, three-level. | results/revision/cardiac_appraisal4/adjusted_model.csv |
| `or_vs_psychedelic_four_level_strict` | see table below | Adjusted odds ratio vs Psychedelic per class, four-level strict. | results/revision/cardiac_appraisal4/adjusted_model.csv |
| `or_vs_psychedelic_four_level_negative` | see table below | Adjusted odds ratio vs Psychedelic per class, threatening or unpleasant. | results/revision/cardiac_appraisal4/adjusted_model.csv |

**Notes**

- `pooled_threatening_share` — Definitions on the common set: three_level = primary-run appraisal threatening; four_level_strict = four-level appraisal threatening; four_level_negative = four-level threatening or unpleasant.

### `cardiac_appraisal4.neutral_recoded_unpleasant`

| Item | Value |
|---|---|
| n | 488 |
| share_of_three_level | 0.12574 |

### `cardiac_appraisal4.threatening_recoded_unpleasant`

| Item | Value |
|---|---|
| n | 641 |
| share_of_three_level | 0.21685 |

### `cardiac_appraisal4.threatening_kept_threatening`

| Item | Value |
|---|---|
| n | 2,275 |
| share_of_three_level | 0.76962 |

### `cardiac_appraisal4.pooled_threatening_share`

| Item | Value |
|---|---|
| three_level | 0.40688 |
| four_level_strict | 0.32457 |
| four_level_negative | 0.48025 |

### `cardiac_appraisal4.pooled_threatening_share_ci`

| Item | Value |
|---|---|
| three_level | 0.39564; 0.41822 |
| four_level_strict | 0.3139; 0.33543 |
| four_level_negative | 0.46877; 0.49174 |

### `cardiac_appraisal4.threatening_share_by_class_three_level`

| Item | Value |
|---|---|
| Stimulant | 0.35955 |
| Empathogen | 0.40667 |
| Psychedelic | 0.40261 |
| Dissociative | 0.38137 |
| Cannabinoid | 0.53547 |
| Deliriant | 0.47866 |
| Depressant | 0.44853 |
| Opioid | 0.40476 |
| Other | 0.31452 |

### `cardiac_appraisal4.threatening_share_by_class_four_level_strict`

| Item | Value |
|---|---|
| Stimulant | 0.27491 |
| Empathogen | 0.30667 |
| Psychedelic | 0.32963 |
| Dissociative | 0.3082 |
| Cannabinoid | 0.43919 |
| Deliriant | 0.39024 |
| Depressant | 0.36397 |
| Opioid | 0.32381 |
| Other | 0.23566 |

### `cardiac_appraisal4.threatening_share_by_class_four_level_negative`

| Item | Value |
|---|---|
| Stimulant | 0.42472 |
| Empathogen | 0.48333 |
| Psychedelic | 0.47753 |
| Dissociative | 0.43237 |
| Cannabinoid | 0.61233 |
| Deliriant | 0.55793 |
| Depressant | 0.53309 |
| Opioid | 0.48095 |
| Other | 0.39427 |

### `cardiac_appraisal4.pooled_positive_to_difficult`

| Item | Value |
|---|---|
| three_level | 0.22279; 0.56811 |
| four_level_strict | 0.17926; 0.46417 |
| four_level_negative | 0.27529; 0.64401 |

### `cardiac_appraisal4.pooled_positive_to_difficult_p`

| Item | Value |
|---|---|
| three_level | 3.989e-71 |
| four_level_strict | 1.475e-52 |
| four_level_negative | 2.053e-79 |

### `cardiac_appraisal4.n_classes_tested`

| Item | Value |
|---|---|
| three_level | 5 |
| four_level_strict | 5 |
| four_level_negative | 5 |

### `cardiac_appraisal4.classes_fdr_significant`

| Item | Value |
|---|---|
| three_level | Stimulant; Empathogen; Psychedelic; Dissociative; Cannabinoid |
| four_level_strict | Stimulant; Empathogen; Psychedelic; Cannabinoid |
| four_level_negative | Stimulant; Empathogen; Psychedelic; Dissociative; Cannabinoid |

### `cardiac_appraisal4.dissociative_positive_vs_difficult_q`

| Item | Value |
|---|---|
| three_level | 0.002654 |
| four_level_strict | 0.06883 |
| four_level_negative | 0.004183 |

### `cardiac_appraisal4.cannabinoid_or_vs_psychedelic`

| Item | Value |
|---|---|
| three_level | 1.7064 |
| four_level_strict | 1.5848 |
| four_level_negative | 1.7267 |

### `cardiac_appraisal4.cannabinoid_or_ci_vs_psychedelic`

| Item | Value |
|---|---|
| three_level | 1.4456; 2.0144 |
| four_level_strict | 1.3341; 1.8826 |
| four_level_negative | 1.4575; 2.0456 |

### `cardiac_appraisal4.or_vs_psychedelic_three_level`

| Item | Value |
|---|---|
| Cannabinoid | 1.7064 |
| Deliriant | 1.3466 |
| Depressant | 1.2375 |
| Dissociative | 0.9246 |
| Empathogen | 0.9873 |
| Opioid | 1.0812 |
| Other | 0.6773 |
| Stimulant | 0.8289 |

### `cardiac_appraisal4.or_vs_psychedelic_four_level_strict`

| Item | Value |
|---|---|
| Cannabinoid | 1.5848 |
| Deliriant | 1.2844 |
| Depressant | 1.1687 |
| Dissociative | 0.91 |
| Empathogen | 0.8839 |
| Opioid | 0.9933 |
| Other | 0.6216 |
| Stimulant | 0.7652 |

### `cardiac_appraisal4.or_vs_psychedelic_four_level_negative`

| Item | Value |
|---|---|
| Cannabinoid | 1.7267 |
| Deliriant | 1.3596 |
| Depressant | 1.2827 |
| Dissociative | 0.8427 |
| Empathogen | 0.9888 |
| Opioid | 1.0895 |
| Other | 0.7059 |
| Stimulant | 0.8023 |

## Experiential dimension ratings (exploratory, LLM-only)

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_reports_staged` | 29,727 | Topic-population reports staged for rating (each rated masked and unmasked). | results/revision/dimension_ratings/coverage.csv |
| `n_reports_returned` | see table below | Reports returned by the Batch run, per version. | results/revision/dimension_ratings/coverage.csv |
| `n_reports_parse_ok` | see table below | Reports whose seven ratings parsed with valid values, per version. | results/revision/dimension_ratings/coverage.csv |
| `n_responses_total` | 59,454 | Rating responses across both versions. | results/revision/dimension_ratings/parse_qc_by_shard.csv (sum of requests_parsed) |
| `parse_success_share` | 1 | Share of all rating responses that parsed with valid values. | computed: results/revision/dimension_ratings/parse_qc_by_shard.csv sum(ok) / sum(requests_parsed) |
| `n_parse_failures_by_type` | see table below | Rating responses per failure type (and responses whose finish reason was not 'stop'), both versions. | results/revision/dimension_ratings/parse_qc_by_shard.csv |
| `n_reports_excluded_class` | 687 | Staged reports dropped from every analysis because their current class is 'Excluded'. | results/revision/dimension_ratings/summary.json |
| `n_reports_analysed` | 29,040 | Reports with valid masked and unmasked ratings inside the taxonomy; the analysis population. | results/revision/dimension_ratings/summary.json (paired_reports) |
| `max_input_tokens` | 6,000 | Per-report input budget; longer reports were cut to the first 6,000 tokens (head truncation). | data/processed/paid_run_staging/dimensions/stats.json (max_tokens_per_text; gitignored, written by src/analysis/revision/paid_runs/stage_dimensions.py) |
| `n_reports_truncated_staged` | see table below | Staged reports whose text exceeded the token budget and was truncated, per version (of n_reports_staged). | data/processed/paid_run_staging/dimensions/stats.json (truncation_stats; gitignored, written by src/analysis/revision/paid_runs/stage_dimensions.py) |
| `n_reports_truncated_analysed` | see table below | Truncated reports within the analysed population, per version. | computed: data/processed/paid_run_staging/dimensions/manifest.parquet (tokens_*_untruncated > max_tokens_per_text), Excluded reports dropped |
| `known_groups_n_tag` | see table below | Analysed reports carrying each Erowid validity tag. | results/revision/dimension_ratings/known_groups_d.csv |
| `known_groups_d_masked` | see table below | Cohen's d (pooled SD), reports with the tag vs all others, masked ratings, keyed 'tag \| dimension'. | results/revision/dimension_ratings/known_groups_d.csv |
| `known_groups_d_ci_masked` | see table below | Stratified bootstrap 95% CI (2,000 resamples) of known_groups_d_masked. | results/revision/dimension_ratings/known_groups_d.csv |
| `known_groups_d_unmasked` | see table below | As known_groups_d_masked, unmasked ratings. | results/revision/dimension_ratings/known_groups_d.csv |
| `anxiety_paranoia_r_masked` | 0.9056 | Pearson r between anxiety and paranoia/loss-of-control ratings, masked, analysed reports. | results/revision/dimension_ratings/summary.json |
| `anxiety_paranoia_correlations` | see table below | Anxiety x paranoia correlations: masked Spearman, unmasked, and the 2,000-report pilot. | results/revision/dimension_ratings/summary.json |
| `pilot_rerun_n_reports` | 1,960 | Pilot reports (inside the taxonomy) rated twice with byte-identical requests. | results/revision/dimension_ratings/pilot_rerun_agreement.csv |
| `pilot_rerun_requests_identical` | see table below | Pilot requests whose hashed body (messages, model, temperature, max_tokens, response_format) is identical in the full run. | results/revision/dimension_ratings/summary.json |
| `pilot_rerun_identical_share` | 0.53112 | Share of pilot reports given the same seven masked ratings in the pilot and the full run (temperature 0, identical requests): the rater-noise floor. | results/revision/dimension_ratings/summary.json |
| `pilot_rerun_exact_agreement_by_dimension` | see table below | Per dimension, share of pilot reports with the same rating on rerun. | results/revision/dimension_ratings/pilot_rerun_agreement.csv |
| `pilot_rerun_qwk_by_dimension` | see table below | Per dimension, quadratic-weighted kappa between pilot and rerun ratings. | results/revision/dimension_ratings/pilot_rerun_agreement.csv |
| `masked_unmasked_all_seven_identical_share` | 0.24938 | Share of analysed reports with all seven ratings identical masked vs unmasked. | results/revision/dimension_ratings/summary.json |
| `masked_minus_unmasked_mean_diff` | see table below | Pooled mean of masked minus unmasked rating per dimension. | results/revision/dimension_ratings/masked_vs_unmasked_shift.csv (group All) |
| `masked_minus_unmasked_d_z` | see table below | Paired effect size d_z (mean difference / SD of differences) per dimension. | results/revision/dimension_ratings/masked_vs_unmasked_shift.csv (group All) |
| `domain_dimension_n_reports` | see table below | Reports in the domain x dimension correlations, per denominator. | results/revision/dimension_ratings/domain_x_dimension_spearman.csv |
| `n_reports_zero_intero_domain_sentences` | 5,024 | Analysed reports with no topic sentence in any interoceptive domain; excluded under the primary denominator. | results/revision/dimension_ratings/summary.json |
| `anxiety_rho_adj_cardiac` | see table below | Adjusted Spearman rho (rank residuals on class dummies and log sentence count) between cardiac domain share and masked anxiety rating, per denominator. | results/revision/dimension_ratings/domain_x_dimension_spearman.csv (masked, anxiety, cardiac) |
| `anxiety_rho_raw_cardiac` | see table below | Unadjusted Spearman rho, cardiac domain share x masked anxiety. | results/revision/dimension_ratings/domain_x_dimension_spearman.csv (masked, anxiety, cardiac) |
| `anxiety_rho_adj_top_two_domains_primary` | see table below | Domains with the highest and second-highest adjusted rho with masked anxiety, primary denominator. | results/revision/dimension_ratings/domain_x_dimension_spearman.csv (masked, anxiety, intero_sentences) |
| `anxiety_rho_adj_top_two_domains_mainline` | see table below | As above, mainline denominator. | results/revision/dimension_ratings/domain_x_dimension_spearman.csv (masked, anxiety, all_topic_sentences) |
| `anxiety_rho_adj_by_domain_primary` | see table below | Adjusted rho of each domain share with masked anxiety, primary denominator. | results/revision/dimension_ratings/domain_x_dimension_spearman.csv (masked, anxiety, intero_sentences) |
| `cardiac_beyond_anxiety_n` | see table below | Reports in the Difficult (1) vs Positive (0) logistic models, per denominator (untagged reports dropped). | results/revision/dimension_ratings/cardiac_beyond_anxiety_fit.csv |
| `cardiac_beyond_anxiety_cardiac_or_per_sd` | see table below | Odds ratio per SD of cardiac domain share for Difficult vs Positive, keyed 'denominator \| model' (m1 cardiac; m2 + anxiety; m3 + class FE; m4 cardiac + anxiety + paranoia; m5 + class FE). HC1 SEs. | results/revision/dimension_ratings/cardiac_beyond_anxiety_logit.csv |
| `cardiac_beyond_anxiety_cardiac_or_ci` | see table below | 95% CI of cardiac_beyond_anxiety_cardiac_or_per_sd. | results/revision/dimension_ratings/cardiac_beyond_anxiety_logit.csv |
| `cardiac_beyond_anxiety_cardiac_p` | see table below | Wald p of the cardiac term in each model. | results/revision/dimension_ratings/cardiac_beyond_anxiety_logit.csv |
| `cardiac_beyond_anxiety_anxiety_or_per_sd` | see table below | Odds ratio per SD of masked anxiety rating in models m2 to m5. | results/revision/dimension_ratings/cardiac_beyond_anxiety_logit.csv |
| `cardiac_beyond_anxiety_pseudo_r2` | see table below | McFadden pseudo-R2 per model. | results/revision/dimension_ratings/cardiac_beyond_anxiety_fit.csv |

**Notes**

- `domain_dimension_n_reports` — Denominators: intero_sentences (primary) = share of the report's interoceptive-domain topic sentences, n excludes reports with none; all_topic_sentences (mainline, the Fig. 4 denominator) = share of all topic-assigned sentences.
- `anxiety_rho_adj_cardiac` — Denominators: intero_sentences (primary) = share of the report's interoceptive-domain topic sentences, n excludes reports with none; all_topic_sentences (mainline, the Fig. 4 denominator) = share of all topic-assigned sentences.
- `cardiac_beyond_anxiety_cardiac_or_per_sd` — Denominators: intero_sentences (primary) = share of the report's interoceptive-domain topic sentences, n excludes reports with none; all_topic_sentences (mainline, the Fig. 4 denominator) = share of all topic-assigned sentences.
- `cardiac_beyond_anxiety_anxiety_or_per_sd` — Bad Trips is a Difficult tag, so the anxiety term is partly built in (README caveat); the quantity of interest is the cardiac term.

### `dimension_ratings.n_reports_returned`

| Item | Value |
|---|---|
| masked | 29,727 |
| unmasked | 29,727 |

### `dimension_ratings.n_reports_parse_ok`

| Item | Value |
|---|---|
| masked | 29,727 |
| unmasked | 29,727 |

### `dimension_ratings.n_parse_failures_by_type`

| Item | Value |
|---|---|
| api_error | 0 |
| invalid_json | 0 |
| missing_key | 0 |
| extra_key | 0 |
| bad_value_out_of_range | 0 |
| finish_reason_not_stop | 0 |

### `dimension_ratings.n_reports_truncated_staged`

| Item | Value |
|---|---|
| masked | 170 |
| unmasked | 227 |

### `dimension_ratings.n_reports_truncated_analysed`

| Item | Value |
|---|---|
| masked | 169 |
| unmasked | 226 |

### `dimension_ratings.known_groups_n_tag`

| Item | Value |
|---|---|
| Bad Trips | 1,470 |
| Mystical Experiences | 1,467 |
| Entities / Beings | 2,017 |

### `dimension_ratings.known_groups_d_masked`

| Item | Value |
|---|---|
| Bad Trips \| euphoria | -1.0318 |
| Bad Trips \| ego_dissolution_pleasant | -0.2788 |
| Bad Trips \| perceptual_alteration | 0.3832 |
| Bad Trips \| sedation | -0.0845 |
| Bad Trips \| anxiety | 1.5831 |
| Bad Trips \| paranoia_loss_of_control | 1.6494 |
| Bad Trips \| valence | -1.5796 |
| Mystical Experiences \| euphoria | 0.5758 |
| Mystical Experiences \| ego_dissolution_pleasant | 1.5556 |
| Mystical Experiences \| perceptual_alteration | 0.7335 |
| Mystical Experiences \| sedation | -0.3806 |
| Mystical Experiences \| anxiety | 0.0993 |
| Mystical Experiences \| paranoia_loss_of_control | 0.0688 |
| Mystical Experiences \| valence | 0.4848 |
| Entities / Beings \| euphoria | 0.1209 |
| Entities / Beings \| ego_dissolution_pleasant | 1.1376 |
| Entities / Beings \| perceptual_alteration | 0.9415 |
| Entities / Beings \| sedation | -0.3297 |
| Entities / Beings \| anxiety | 0.3157 |
| Entities / Beings \| paranoia_loss_of_control | 0.3812 |
| Entities / Beings \| valence | 0.059 |

### `dimension_ratings.known_groups_d_ci_masked`

| Item | Value |
|---|---|
| Bad Trips \| euphoria | -1.0786; -0.9856 |
| Bad Trips \| ego_dissolution_pleasant | -0.3195; -0.2378 |
| Bad Trips \| perceptual_alteration | 0.3419; 0.425 |
| Bad Trips \| sedation | -0.1319; -0.0375 |
| Bad Trips \| anxiety | 1.5517; 1.6154 |
| Bad Trips \| paranoia_loss_of_control | 1.6153; 1.6861 |
| Bad Trips \| valence | -1.6185; -1.5426 |
| Mystical Experiences \| euphoria | 0.538; 0.6134 |
| Mystical Experiences \| ego_dissolution_pleasant | 1.5175; 1.5958 |
| Mystical Experiences \| perceptual_alteration | 0.7028; 0.7657 |
| Mystical Experiences \| sedation | -0.4195; -0.3432 |
| Mystical Experiences \| anxiety | 0.0506; 0.1444 |
| Mystical Experiences \| paranoia_loss_of_control | 0.02; 0.1165 |
| Mystical Experiences \| valence | 0.4444; 0.5257 |
| Entities / Beings \| euphoria | 0.076; 0.161 |
| Entities / Beings \| ego_dissolution_pleasant | 1.0923; 1.1793 |
| Entities / Beings \| perceptual_alteration | 0.9164; 0.965 |
| Entities / Beings \| sedation | -0.3669; -0.2915 |
| Entities / Beings \| anxiety | 0.2724; 0.358 |
| Entities / Beings \| paranoia_loss_of_control | 0.3382; 0.4262 |
| Entities / Beings \| valence | 0.0133; 0.1015 |

### `dimension_ratings.known_groups_d_unmasked`

| Item | Value |
|---|---|
| Bad Trips \| euphoria | -1.0729 |
| Bad Trips \| ego_dissolution_pleasant | -0.268 |
| Bad Trips \| perceptual_alteration | 0.3764 |
| Bad Trips \| sedation | -0.0896 |
| Bad Trips \| anxiety | 1.5457 |
| Bad Trips \| paranoia_loss_of_control | 1.6536 |
| Bad Trips \| valence | -1.571 |
| Mystical Experiences \| euphoria | 0.588 |
| Mystical Experiences \| ego_dissolution_pleasant | 1.5469 |
| Mystical Experiences \| perceptual_alteration | 0.7224 |
| Mystical Experiences \| sedation | -0.3953 |
| Mystical Experiences \| anxiety | 0.0736 |
| Mystical Experiences \| paranoia_loss_of_control | 0.072 |
| Mystical Experiences \| valence | 0.4965 |
| Entities / Beings \| euphoria | 0.1231 |
| Entities / Beings \| ego_dissolution_pleasant | 1.1395 |
| Entities / Beings \| perceptual_alteration | 0.9298 |
| Entities / Beings \| sedation | -0.3316 |
| Entities / Beings \| anxiety | 0.301 |
| Entities / Beings \| paranoia_loss_of_control | 0.3916 |
| Entities / Beings \| valence | 0.0896 |

### `dimension_ratings.anxiety_paranoia_correlations`

| Item | Value |
|---|---|
| masked_spearman | 0.9007 |
| unmasked_pearson | 0.8853 |
| unmasked_spearman | 0.8838 |
| pilot_pearson | 0.9026 |
| pilot_spearman | 0.896 |
| n | 29,040 |
| n_pilot | 2,000 |

### `dimension_ratings.pilot_rerun_requests_identical`

| Item | Value |
|---|---|
| identical | 2,000 |
| pilot_requests | 2,000 |

### `dimension_ratings.pilot_rerun_exact_agreement_by_dimension`

| Item | Value |
|---|---|
| euphoria | 0.90714 |
| ego_dissolution_pleasant | 0.85714 |
| perceptual_alteration | 0.91735 |
| sedation | 0.85357 |
| anxiety | 0.92041 |
| paranoia_loss_of_control | 0.90816 |
| valence | 0.90612 |

### `dimension_ratings.pilot_rerun_qwk_by_dimension`

| Item | Value |
|---|---|
| euphoria | 0.9717 |
| ego_dissolution_pleasant | 0.9577 |
| perceptual_alteration | 0.9795 |
| sedation | 0.9285 |
| anxiety | 0.9783 |
| paranoia_loss_of_control | 0.9746 |
| valence | 0.9744 |

### `dimension_ratings.masked_minus_unmasked_mean_diff`

| Item | Value |
|---|---|
| euphoria | -0.0072 |
| ego_dissolution_pleasant | -0.0214 |
| perceptual_alteration | -0.0325 |
| sedation | -0.1937 |
| anxiety | -0.1465 |
| paranoia_loss_of_control | -0.0311 |
| valence | 0.0578 |

### `dimension_ratings.masked_minus_unmasked_d_z`

| Item | Value |
|---|---|
| euphoria | -0.0153 |
| ego_dissolution_pleasant | -0.0451 |
| perceptual_alteration | -0.0692 |
| sedation | -0.2783 |
| anxiety | -0.269 |
| paranoia_loss_of_control | -0.0665 |
| valence | 0.1251 |

### `dimension_ratings.domain_dimension_n_reports`

| Item | Value |
|---|---|
| intero_sentences | 24,016 |
| all_topic_sentences | 29,040 |

### `dimension_ratings.anxiety_rho_adj_cardiac`

| Item | Value |
|---|---|
| intero_sentences | 0.1481 |
| all_topic_sentences | 0.1439 |

### `dimension_ratings.anxiety_rho_raw_cardiac`

| Item | Value |
|---|---|
| intero_sentences | 0.1605 |
| all_topic_sentences | 0.1679 |

### `dimension_ratings.anxiety_rho_adj_top_two_domains_primary`

| Item | Value |
|---|---|
| top_domain | cardiac |
| top_rho_adj | 0.1481 |
| next_domain | pain |
| next_rho_adj | 0.0609 |

### `dimension_ratings.anxiety_rho_adj_top_two_domains_mainline`

| Item | Value |
|---|---|
| top_domain | cardiac |
| top_rho_adj | 0.1439 |
| next_domain | pain |
| next_rho_adj | 0.0711 |

### `dimension_ratings.anxiety_rho_adj_by_domain_primary`

| Item | Value |
|---|---|
| cardiac | 0.1481 |
| pain | 0.0609 |
| urogenital | 0.0392 |
| thermoregulatory | 0.0254 |
| vestibular | 0.0124 |
| respiratory | 0.0044 |
| gastrointestinal | -0.0046 |
| fatigue | -0.047 |
| hunger_thirst | -0.0567 |
| somatosensory | -0.0624 |

### `dimension_ratings.cardiac_beyond_anxiety_n`

| Item | Value |
|---|---|
| all_topic_sentences | n: 13,123, n_difficult: 7,863, n_positive: 5,260 |
| intero_sentences | n: 11,273, n_difficult: 6,948, n_positive: 4,325 |

### `dimension_ratings.cardiac_beyond_anxiety_cardiac_or_per_sd`

| Item | Value |
|---|---|
| all_topic_sentences \| m1_cardiac | 1.4194 |
| all_topic_sentences \| m2_cardiac_anxiety | 1.1959 |
| all_topic_sentences \| m3_cardiac_anxiety_class | 1.163 |
| all_topic_sentences \| m4_cardiac_anxiety_paranoia | 1.2101 |
| all_topic_sentences \| m5_cardiac_anxiety_paranoia_class | 1.169 |
| intero_sentences \| m1_cardiac | 1.3844 |
| intero_sentences \| m2_cardiac_anxiety | 1.1868 |
| intero_sentences \| m3_cardiac_anxiety_class | 1.1452 |
| intero_sentences \| m4_cardiac_anxiety_paranoia | 1.1961 |
| intero_sentences \| m5_cardiac_anxiety_paranoia_class | 1.1475 |

### `dimension_ratings.cardiac_beyond_anxiety_cardiac_or_ci`

| Item | Value |
|---|---|
| all_topic_sentences \| m1_cardiac | 1.35; 1.4924 |
| all_topic_sentences \| m2_cardiac_anxiety | 1.1298; 1.2658 |
| all_topic_sentences \| m3_cardiac_anxiety_class | 1.0952; 1.235 |
| all_topic_sentences \| m4_cardiac_anxiety_paranoia | 1.1429; 1.2812 |
| all_topic_sentences \| m5_cardiac_anxiety_paranoia_class | 1.1017; 1.2404 |
| intero_sentences \| m1_cardiac | 1.3187; 1.4533 |
| intero_sentences \| m2_cardiac_anxiety | 1.1176; 1.2603 |
| intero_sentences \| m3_cardiac_anxiety_class | 1.0757; 1.2191 |
| intero_sentences \| m4_cardiac_anxiety_paranoia | 1.1264; 1.2702 |
| intero_sentences \| m5_cardiac_anxiety_paranoia_class | 1.0785; 1.2209 |

### `dimension_ratings.cardiac_beyond_anxiety_cardiac_p`

| Item | Value |
|---|---|
| all_topic_sentences \| m1_cardiac | 1.189e-42 |
| all_topic_sentences \| m2_cardiac_anxiety | 6.953e-10 |
| all_topic_sentences \| m3_cardiac_anxiety_class | 8.33e-07 |
| all_topic_sentences \| m4_cardiac_anxiety_paranoia | 5.899e-11 |
| all_topic_sentences \| m5_cardiac_anxiety_paranoia_class | 2.414e-07 |
| intero_sentences \| m1_cardiac | 2.487e-39 |
| intero_sentences \| m2_cardiac_anxiety | 2.291e-08 |
| intero_sentences \| m3_cardiac_anxiety_class | 2.172e-05 |
| intero_sentences \| m4_cardiac_anxiety_paranoia | 5.156e-09 |
| intero_sentences \| m5_cardiac_anxiety_paranoia_class | 1.361e-05 |

### `dimension_ratings.cardiac_beyond_anxiety_anxiety_or_per_sd`

| Item | Value |
|---|---|
| all_topic_sentences \| m2_cardiac_anxiety | 8.1926 |
| all_topic_sentences \| m3_cardiac_anxiety_class | 9.8105 |
| all_topic_sentences \| m4_cardiac_anxiety_paranoia | 3.2418 |
| all_topic_sentences \| m5_cardiac_anxiety_paranoia_class | 3.9159 |
| intero_sentences \| m2_cardiac_anxiety | 7.9526 |
| intero_sentences \| m3_cardiac_anxiety_class | 9.6766 |
| intero_sentences \| m4_cardiac_anxiety_paranoia | 3.1813 |
| intero_sentences \| m5_cardiac_anxiety_paranoia_class | 3.8526 |

### `dimension_ratings.cardiac_beyond_anxiety_pseudo_r2`

| Item | Value |
|---|---|
| all_topic_sentences \| m1_cardiac | 0.0164 |
| all_topic_sentences \| m2_cardiac_anxiety | 0.4379 |
| all_topic_sentences \| m3_cardiac_anxiety_class | 0.4734 |
| all_topic_sentences \| m4_cardiac_anxiety_paranoia | 0.457 |
| all_topic_sentences \| m5_cardiac_anxiety_paranoia_class | 0.4896 |
| intero_sentences \| m1_cardiac | 0.0152 |
| intero_sentences \| m2_cardiac_anxiety | 0.4319 |
| intero_sentences \| m3_cardiac_anxiety_class | 0.4707 |
| intero_sentences \| m4_cardiac_anxiety_paranoia | 0.4509 |
| intero_sentences \| m5_cardiac_anxiety_paranoia_class | 0.4872 |

## Mediation: cardiac -> anxiety -> Difficult (Fig. 4)

| Key | Value | Definition | Source |
|---|---|---|---|
| `n` | 11,953 | Reports in the primary mediation model: eight analysed classes, Difficult or Positive tag (difficult-dominant rule), with dimension ratings; Other dropped. | results/mediation/summary.json (primary.n) |
| `n_difficult` | 7,120 | Difficult reports in the primary mediation model. | results/mediation/summary.json (primary.n_difficult) |
| `n_positive` | 4,833 | Positive reports in the primary mediation model. | results/mediation/summary.json (primary.n_positive) |
| `n_per_class` | see table below | Reports per drug class in the primary mediation model. | results/mediation/summary.json (primary.n_per_class) |
| `n_bootstrap_draws` | 1,000 | Bootstrap draws per model (seed 42). | results/mediation/summary.json (inference.bootstrap_draws) |
| `n_bootstrap_ok_primary` | 1,000 | Successful bootstrap draws in the primary model. | results/mediation/summary.json (primary.n_boot_ok) |
| `primary_a` | see table below | Path a, cardiac -> anxiety (class-adjusted). Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (primary); = results/mediation/model1_primary_anxiety_probit.csv |
| `primary_b` | see table below | Path b, anxiety -> Difficult, given cardiac and class. Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (primary); = results/mediation/model1_primary_anxiety_probit.csv |
| `primary_c_direct` | see table below | Direct effect c', cardiac -> Difficult, given anxiety and class. Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (primary); = results/mediation/model1_primary_anxiety_probit.csv |
| `primary_indirect` | see table below | Indirect effect a*b, cardiac -> anxiety -> Difficult. Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (primary); = results/mediation/model1_primary_anxiety_probit.csv |
| `primary_total` | see table below | Total effect of cardiac on Difficult (c' + a*b). Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (primary); = results/mediation/model1_primary_anxiety_probit.csv |
| `primary_prop_mediated` | see table below | Proportion mediated, a*b / (c' + a*b); bootstrap percentile 95% CI. | results/mediation/summary.json (primary); = results/mediation/model1_primary_anxiety_probit.csv |
| `primary_dcan` | see table below | Cannabinoid dummy -> cardiac (z units, reference Psychedelic). Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (primary); = results/mediation/model1_primary_anxiety_probit.csv |
| `primary_cannabinoid_via_cardiac` | see table below | Cannabinoid effect on Difficult carried by cardiac directly (dCan * c'). Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (primary); = results/mediation/model1_primary_anxiety_probit.csv |
| `primary_cannabinoid_via_cardiac_anxiety` | see table below | Cannabinoid effect on Difficult carried by cardiac then anxiety (dCan * a * b). Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (primary); = results/mediation/model1_primary_anxiety_probit.csv |
| `paranoia_indirect` | see table below | Check 2: indirect effect with paranoia as the single mediator. Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.paranoia_only); = model2_paranoia_probit.csv |
| `paranoia_prop_mediated` | see table below | Check 2: proportion mediated with paranoia as the single mediator. | results/mediation/summary.json (checks.paranoia_only); = model2_paranoia_probit.csv |
| `parallel_indirect` | see table below | Check 3: total indirect effect with anxiety and paranoia as parallel mediators. Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.parallel_anxiety_paranoia); = model3_parallel_probit.csv |
| `parallel_indirect_anxiety` | see table below | Check 3: specific indirect effect via anxiety. | results/mediation/summary.json (checks.parallel_anxiety_paranoia); = model3_parallel_probit.csv |
| `parallel_indirect_paranoia` | see table below | Check 3: specific indirect effect via paranoia. | results/mediation/summary.json (checks.parallel_anxiety_paranoia); = model3_parallel_probit.csv |
| `parallel_prop_mediated` | see table below | Check 3: proportion mediated, both mediators. | results/mediation/summary.json (checks.parallel_anxiety_paranoia); = model3_parallel_probit.csv |
| `lpm_direct` | see table below | Check 4: direct effect c' in the linear probability model (probability units per SD of cardiac). | results/mediation/summary.json (checks.linear_probability); = model4_linear_probability.csv |
| `lpm_indirect` | see table below | Check 4: indirect effect in the linear probability model (probability units per SD of cardiac). | results/mediation/summary.json (checks.linear_probability); = model4_linear_probability.csv |
| `lpm_total` | see table below | Check 4: total effect in the linear probability model (probability units per SD of cardiac). | results/mediation/summary.json (checks.linear_probability); = model4_linear_probability.csv |
| `lpm_prop_mediated` | see table below | Check 4: proportion mediated in the linear probability model. | results/mediation/summary.json (checks.linear_probability); = model4_linear_probability.csv |
| `cannabinoid_only_n` | 1,345 | Check 5: reports in the Cannabinoid-only model. | results/mediation/summary.json (checks.cannabinoid_only); = model5_cannabinoid_only.csv |
| `cannabinoid_only_a` | see table below | Check 5, Cannabinoid only: path a. Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.cannabinoid_only); = model5_cannabinoid_only.csv |
| `cannabinoid_only_b` | see table below | Check 5, Cannabinoid only: path b. Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.cannabinoid_only); = model5_cannabinoid_only.csv |
| `cannabinoid_only_c_direct` | see table below | Check 5, Cannabinoid only: direct effect c'. Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.cannabinoid_only); = model5_cannabinoid_only.csv |
| `cannabinoid_only_indirect` | see table below | Check 5, Cannabinoid only: indirect effect. Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.cannabinoid_only); = model5_cannabinoid_only.csv |
| `cannabinoid_only_total` | see table below | Check 5, Cannabinoid only: total effect. Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.cannabinoid_only); = model5_cannabinoid_only.csv |
| `cannabinoid_only_prop_mediated` | see table below | Check 5, Cannabinoid only: proportion mediated. | results/mediation/summary.json (checks.cannabinoid_only); = model5_cannabinoid_only.csv |
| `groups_n` | see table below | Check 6: reports in the two-group (Cannabinoid vs Stimulant) model. | results/mediation/summary.json (checks.cannabinoid_vs_stimulant) |
| `groups_n_difficult` | see table below | Check 6: Difficult reports per group. | results/mediation/summary.json (checks.cannabinoid_vs_stimulant.groups) |
| `groups_share_difficult` | see table below | Check 6: share of the group's reports that are Difficult. | results/mediation/summary.json (checks.cannabinoid_vs_stimulant.groups) |
| `groups_mean_z` | see table below | Check 6: group means of the z-scored cardiac share and anxiety rating (z on the primary sample). | results/mediation/summary.json (checks.cannabinoid_vs_stimulant.groups) |
| `groups_a` | see table below | Check 6: path a per group and Cannabinoid minus Stimulant difference (bootstrap percentile 95% CIs). Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.cannabinoid_vs_stimulant); = model6_groups_cannabinoid_vs_stimulant.csv |
| `groups_b` | see table below | Check 6: path b per group and Cannabinoid minus Stimulant difference (bootstrap percentile 95% CIs). Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.cannabinoid_vs_stimulant); = model6_groups_cannabinoid_vs_stimulant.csv |
| `groups_c_direct` | see table below | Check 6: direct effect c' per group and Cannabinoid minus Stimulant difference (bootstrap percentile 95% CIs). Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.cannabinoid_vs_stimulant); = model6_groups_cannabinoid_vs_stimulant.csv |
| `groups_indirect` | see table below | Check 6: indirect effect per group and Cannabinoid minus Stimulant difference (bootstrap percentile 95% CIs). Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.cannabinoid_vs_stimulant); = model6_groups_cannabinoid_vs_stimulant.csv |
| `groups_total` | see table below | Check 6: total effect per group and Cannabinoid minus Stimulant difference (bootstrap percentile 95% CIs). Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.cannabinoid_vs_stimulant); = model6_groups_cannabinoid_vs_stimulant.csv |
| `groups_prop_mediated` | see table below | Check 6: proportion mediated per group and Cannabinoid minus Stimulant difference (bootstrap percentile 95% CIs). Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.cannabinoid_vs_stimulant); = model6_groups_cannabinoid_vs_stimulant.csv |
| `groups_equal_paths_test` | see table below | Check 6: scaled chi-square difference test (WLSMV, Satorra 2000) of a, b and c' equal across Cannabinoid and Stimulant. | results/mediation/model6_groups_equal_paths_test.csv |
| `reverse_indirect` | see table below | Check 7: indirect effect of the reverse model anxiety -> cardiac -> Difficult. Probit, latent-response scale (delta parameterization); cardiac and anxiety z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI (1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE. | results/mediation/summary.json (checks.reverse_direction); = model7_direction_forward_vs_reverse.csv (model 7_reverse_anxiety_cardiac_difficult) |
| `reverse_prop_mediated` | see table below | Check 7: proportion mediated in the reverse model. | results/mediation/summary.json (checks.reverse_direction); = model7_direction_forward_vs_reverse.csv (model 7_reverse_anxiety_cardiac_difficult) |

**Notes**

- `reverse_prop_mediated` — Forward and reverse models are both saturated (df = 0); fit cannot choose the direction (summary.json checks.reverse_direction.note).

### `mediation.n_per_class`

| Item | Value |
|---|---|
| Psychedelic | 5,526 |
| Dissociative | 1,390 |
| Empathogen | 785 |
| Stimulant | 761 |
| Cannabinoid | 1,345 |
| Opioid | 638 |
| Depressant | 833 |
| Deliriant | 675 |

### `mediation.primary_a`

| Item | Value |
|---|---|
| est | 0.1513 |
| ci | 0.1348; 0.1677 |
| p | 0 |

### `mediation.primary_b`

| Item | Value |
|---|---|
| est | 0.7963 |
| ci | 0.7859; 0.8074 |
| p | 0 |

### `mediation.primary_c_direct`

| Item | Value |
|---|---|
| est | 0.0767 |
| ci | 0.0559; 0.0972 |
| p | 1.112e-13 |

### `mediation.primary_indirect`

| Item | Value |
|---|---|
| est | 0.1205 |
| ci | 0.1077; 0.133 |
| p | 0 |

### `mediation.primary_total`

| Item | Value |
|---|---|
| est | 0.1972 |
| ci | 0.1709; 0.2241 |
| p | 0 |

### `mediation.primary_prop_mediated`

| Item | Value |
|---|---|
| est | 0.6111 |
| ci | 0.5567; 0.6795 |
| p | 0 |

### `mediation.primary_dcan`

| Item | Value |
|---|---|
| est | 0.4771 |
| ci | 0.402; 0.5573 |
| p | 0 |

### `mediation.primary_cannabinoid_via_cardiac`

| Item | Value |
|---|---|
| est | 0.0941 |
| ci | 0.0745; 0.115 |
| p | 0 |

### `mediation.primary_cannabinoid_via_cardiac_anxiety`

| Item | Value |
|---|---|
| est | 0.0575 |
| ci | 0.0464; 0.0683 |
| p | 0 |

### `mediation.paranoia_indirect`

| Item | Value |
|---|---|
| est | 0.1091 |
| ci | 0.0961; 0.1216 |
| p | 0 |

### `mediation.paranoia_prop_mediated`

| Item | Value |
|---|---|
| est | 0.5532 |
| ci | 0.4961; 0.6138 |
| p | 0 |

### `mediation.parallel_indirect`

| Item | Value |
|---|---|
| est | 0.1203 |
| ci | 0.1069; 0.1332 |
| p | 0 |

### `mediation.parallel_indirect_anxiety`

| Item | Value |
|---|---|
| est | 0.0664 |
| ci | 0.0578; 0.0753 |
| p | 0 |

### `mediation.parallel_indirect_paranoia`

| Item | Value |
|---|---|
| est | 0.0538 |
| ci | 0.0464; 0.0612 |
| p | 0 |

### `mediation.parallel_prop_mediated`

| Item | Value |
|---|---|
| est | 0.6099 |
| ci | 0.5527; 0.6777 |
| p | 0 |

### `mediation.lpm_direct`

| Item | Value |
|---|---|
| est | 0.0118 |
| ci | 0.006; 0.017 |
| p | 1.782e-05 |

### `mediation.lpm_indirect`

| Item | Value |
|---|---|
| est | 0.0533 |
| ci | 0.0474; 0.0591 |
| p | 0 |

### `mediation.lpm_total`

| Item | Value |
|---|---|
| est | 0.0651 |
| ci | 0.0575; 0.0724 |
| p | 0 |

### `mediation.lpm_prop_mediated`

| Item | Value |
|---|---|
| est | 0.8193 |
| ci | 0.7538; 0.8993 |
| p | 0 |

### `mediation.cannabinoid_only_a`

| Item | Value |
|---|---|
| est | 0.2057 |
| ci | 0.178; 0.2348 |
| p | 0 |

### `mediation.cannabinoid_only_b`

| Item | Value |
|---|---|
| est | 0.8537 |
| ci | 0.8204; 0.8916 |
| p | 0 |

### `mediation.cannabinoid_only_c_direct`

| Item | Value |
|---|---|
| est | 0.2043 |
| ci | 0.1234; 0.3321 |
| p | 7.069e-05 |

### `mediation.cannabinoid_only_indirect`

| Item | Value |
|---|---|
| est | 0.1756 |
| ci | 0.1513; 0.2018 |
| p | 0 |

### `mediation.cannabinoid_only_total`

| Item | Value |
|---|---|
| est | 0.38 |
| ci | 0.2904; 0.5195 |
| p | 4.388e-11 |

### `mediation.cannabinoid_only_prop_mediated`

| Item | Value |
|---|---|
| est | 0.4622 |
| ci | 0.3569; 0.5726 |
| p | 0 |

### `mediation.groups_n`

| Item | Value |
|---|---|
| total | 2,106 |
| Cannabinoid | 1,345 |
| Stimulant | 761 |

### `mediation.groups_n_difficult`

| Item | Value |
|---|---|
| Cannabinoid | 961 |
| Stimulant | 462 |

### `mediation.groups_share_difficult`

| Item | Value |
|---|---|
| Cannabinoid | 0.7145 |
| Stimulant | 0.6071 |

### `mediation.groups_mean_z`

| Item | Value |
|---|---|
| Cannabinoid | cardiac: 0.4007, anxiety: 0.323 |
| Stimulant | cardiac: 0.3711, anxiety: -0.1006 |

### `mediation.groups_a`

| Item | Value |
|---|---|
| Cannabinoid | est: 0.2057, ci: 0.1787; 0.2334, p: 0 |
| Stimulant | est: 0.1798, ci: 0.1251; 0.2331, p: 2.392e-10 |
| difference | est: 0.0259, ci: -0.0357; 0.0882, p: 0.4079 |

### `mediation.groups_b`

| Item | Value |
|---|---|
| Cannabinoid | est: 0.8537, ci: 0.8219; 0.8936, p: 0 |
| Stimulant | est: 0.815, ci: 0.7817; 0.8516, p: 0 |
| difference | est: 0.0387, ci: -0.0101; 0.0882, p: 0.1263 |

### `mediation.groups_c_direct`

| Item | Value |
|---|---|
| Cannabinoid | est: 0.2043, ci: 0.126; 0.3342, p: 9.209e-05 |
| Stimulant | est: 0.1004, ci: 0.0425; 0.174, p: 0.002958 |
| difference | est: 0.1039, ci: -0.0088; 0.2446, p: 0.09183 |

### `mediation.groups_indirect`

| Item | Value |
|---|---|
| Cannabinoid | est: 0.1756, ci: 0.151; 0.2014, p: 0 |
| Stimulant | est: 0.1465, ci: 0.0998; 0.1929, p: 9.3e-10 |
| difference | est: 0.0291, ci: -0.0214; 0.0829, p: 0.2732 |

### `mediation.groups_total`

| Item | Value |
|---|---|
| Cannabinoid | est: 0.38, ci: 0.2933; 0.5197, p: 8.252e-11 |
| Stimulant | est: 0.247, ci: 0.1707; 0.3447, p: 6.371e-08 |
| difference | est: 0.133, ci: -0.0065; 0.2943, p: 0.07245 |

### `mediation.groups_prop_mediated`

| Item | Value |
|---|---|
| Cannabinoid | est: 0.4622, ci: 0.3529; 0.5773, p: 0 |
| Stimulant | est: 0.5933, ci: 0.4576; 0.7775, p: 5.669e-13 |
| difference | est: -0.1311, ci: -0.3356; 0.0554, p: 0.1764 |

### `mediation.groups_equal_paths_test`

| Item | Value |
|---|---|
| chi2 | 9.576 |
| df | 3 |
| p | 0.02254 |

### `mediation.reverse_indirect`

| Item | Value |
|---|---|
| est | 0.0118 |
| ci | 0.0083; 0.0157 |
| p | 4.029e-10 |

### `mediation.reverse_prop_mediated`

| Item | Value |
|---|---|
| est | 0.0146 |
| ci | 0.0102; 0.0194 |
| p | 4.064e-10 |

## Class fingerprints (Fig. 3a/b)

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_reports` | 25,424 | Reports in the Fig. 3a/b population (eight classes). Population: reports in the eight analysed classes with at least one non-outlier sentence (drug_class.reports_per_class_topic_population). Domain share = domain sentences / all topic-assigned sentences, including non-interoceptive topics. | computed by src/visualization/manuscript/fig3_fingerprints.py::compute_fingerprints |
| `deviation_pp` | see table below | Fig. 3a/b: class mean domain share minus the pooled eight-class mean, in percentage points. Population: reports in the eight analysed classes with at least one non-outlier sentence (drug_class.reports_per_class_topic_population). Domain share = domain sentences / all topic-assigned sentences, including non-interoceptive topics. | figures/fig3_deviations_pp.csv; recomputed by src/visualization/manuscript/fig3_fingerprints.py::compute_fingerprints and checked equal |
| `cohens_d_class_vs_rest` | see table below | Fig. 3a annotation: Cohen's d (pooled SD) of the class's domain share vs the other seven analysed classes pooled. Population: reports in the eight analysed classes with at least one non-outlier sentence (drug_class.reports_per_class_topic_population). Domain share = domain sentences / all topic-assigned sentences, including non-interoceptive topics. | figures/fig3_cohens_d.csv; recomputed by src/visualization/manuscript/fig3_fingerprints.py::compute_fingerprints and checked equal |
| `max_abs_deviation_pp_by_class` | see table below | Per class, the domain with the largest absolute deviation from the pooled mean and that deviation (pp). | figures/fig3_deviations_pp.csv; recomputed by src/visualization/manuscript/fig3_fingerprints.py::compute_fingerprints and checked equal |
| `d_annotation_threshold` | 0.1 | Fig. 3a cells are annotated where \|class-vs-rest d\| is at least this value. | src/visualization/manuscript/fig3_fingerprints.py::D_THRESHOLD |
| `n_cells_annotated` | 39 | Fig. 3a cells (of 80) with \|d\| at or above the annotation threshold. | figures/fig3_cohens_d.csv; recomputed by src/visualization/manuscript/fig3_fingerprints.py::compute_fingerprints and checked equal |
| `colour_scale_limit_pp` | 7 | Symmetric limit of the Fig. 3a colour scale, in percentage points. | computed as in src/visualization/manuscript/fig3_fingerprints.py::panel_a (ceil of the largest \|deviation\|) |

### `fig3_fingerprints.deviation_pp`

| Item | Value |
|---|---|
| Psychedelic | gastrointestinal: 2.0388, somatosensory: 0.3355, pain: 0.2212, cardiac: -1.0554, respiratory: -0.3813, thermoregulatory: 0.7097, fatigue: -0.4785, vestibular: -0.93, hunger_thirst: 0.0435, urogenital: 0.3932 |
| Dissociative | gastrointestinal: -5.0864, somatosensory: 3.122, pain: -1.7096, cardiac: -1.9389, respiratory: 5.0105, thermoregulatory: 0.0912, fatigue: -2.0919, vestibular: 3.6994, hunger_thirst: -2.6465, urogenital: -0.9035 |
| Empathogen | gastrointestinal: -2.7451, somatosensory: -0.8117, pain: 3.377, cardiac: 0.1576, respiratory: -3.9562, thermoregulatory: 2.8833, fatigue: 2.3208, vestibular: -0.5489, hunger_thirst: 1.5306, urogenital: 0.9576 |
| Stimulant | gastrointestinal: -3.6466, somatosensory: -2.2025, pain: 1.6523, cardiac: 6.9362, respiratory: 2.65, thermoregulatory: -1.2839, fatigue: 2.294, vestibular: -2.3445, hunger_thirst: 2.9531, urogenital: -0.4426 |
| Cannabinoid | gastrointestinal: -1.3531, somatosensory: 0.3295, pain: -0.7383, cardiac: 5.7763, respiratory: 2.8154, thermoregulatory: -0.9557, fatigue: -0.6971, vestibular: 0.8077, hunger_thirst: -0.3534, urogenital: -0.7317 |
| Opioid | gastrointestinal: 2.0513, somatosensory: -0.4365, pain: 0.5654, cardiac: -3.0157, respiratory: -2.4406, thermoregulatory: -0.265, fatigue: -0.2387, vestibular: -1.409, hunger_thirst: -0.3824, urogenital: -0.8955 |
| Depressant | gastrointestinal: -1.8798, somatosensory: -2.3988, pain: 0.0368, cardiac: -1.8607, respiratory: -3.1112, thermoregulatory: -2.0228, fatigue: 1.4393, vestibular: 1.8118, hunger_thirst: 0.5062, urogenital: -0.7665 |
| Deliriant | gastrointestinal: 6.4636, somatosensory: -1.3945, pain: -3.3356, cardiac: -1.3091, respiratory: -4.9338, thermoregulatory: -1.3819, fatigue: 1.4526, vestibular: 0.9003, hunger_thirst: -0.3994, urogenital: 2.1725 |

### `fig3_fingerprints.cohens_d_class_vs_rest`

| Item | Value |
|---|---|
| Psychedelic | gastrointestinal: 0.1786, somatosensory: 0.0271, pain: 0.0179, cardiac: -0.1053, respiratory: -0.0327, thermoregulatory: 0.0807, fatigue: -0.0501, vestibular: -0.1169, hunger_thirst: 0.0054, urogenital: 0.0519 |
| Dissociative | gastrointestinal: -0.2932, somatosensory: 0.1657, pain: -0.0908, cardiac: -0.1271, respiratory: 0.2834, thermoregulatory: 0.0068, fatigue: -0.144, vestibular: 0.3069, hunger_thirst: -0.2176, urogenital: -0.0783 |
| Empathogen | gastrointestinal: -0.146, somatosensory: -0.0399, pain: 0.1662, cardiac: 0.0096, respiratory: -0.2067, thermoregulatory: 0.1998, fatigue: 0.1479, vestibular: -0.042, hunger_thirst: 0.1164, urogenital: 0.0769 |
| Stimulant | gastrointestinal: -0.2016, somatosensory: -0.1124, pain: 0.0844, cardiac: 0.4405, respiratory: 0.1437, thermoregulatory: -0.0923, fatigue: 0.1519, vestibular: -0.1864, hunger_thirst: 0.2336, urogenital: -0.0369 |
| Cannabinoid | gastrointestinal: -0.0745, somatosensory: 0.0168, pain: -0.0376, cardiac: 0.3651, respiratory: 0.1524, thermoregulatory: -0.0686, fatigue: -0.046, vestibular: 0.064, hunger_thirst: -0.0278, urogenital: -0.0609 |
| Opioid | gastrointestinal: 0.1111, somatosensory: -0.0218, pain: 0.0283, cardiac: -0.1867, respiratory: -0.1298, thermoregulatory: -0.0187, fatigue: -0.0155, vestibular: -0.1098, hunger_thirst: -0.0296, urogenital: -0.0733 |
| Depressant | gastrointestinal: -0.1032, somatosensory: -0.1217, pain: 0.0019, cardiac: -0.1166, respiratory: -0.1678, thermoregulatory: -0.1447, fatigue: 0.0947, vestibular: 0.1431, hunger_thirst: 0.0397, urogenital: -0.0636 |
| Deliriant | gastrointestinal: 0.3459, somatosensory: -0.0687, pain: -0.1648, cardiac: -0.0797, respiratory: -0.2589, thermoregulatory: -0.096, fatigue: 0.0929, vestibular: 0.0691, hunger_thirst: -0.0305, urogenital: 0.1752 |

### `fig3_fingerprints.max_abs_deviation_pp_by_class`

| Item | Value |
|---|---|
| Psychedelic | domain: gastrointestinal, deviation_pp: 2.0388 |
| Dissociative | domain: gastrointestinal, deviation_pp: -5.0864 |
| Empathogen | domain: respiratory, deviation_pp: -3.9562 |
| Stimulant | domain: cardiac, deviation_pp: 6.9362 |
| Cannabinoid | domain: cardiac, deviation_pp: 5.7763 |
| Opioid | domain: cardiac, deviation_pp: -3.0157 |
| Depressant | domain: respiratory, deviation_pp: -3.1112 |
| Deliriant | domain: gastrointestinal, deviation_pp: 6.4636 |

## Difficult vs Positive domain shares (Fig. 4)

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_per_group` | see table below | Reports per group in Fig. 4a (equals difficulty.n_per_group_mainline). Population: topic-population reports inside the taxonomy, including Other, with a Difficult or Positive tag (difficult-dominant rule). Domain share = domain sentences / all topic-assigned sentences. | figures/fig4_difficulty_domain_means.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `mean_share_difficult` | see table below | Fig. 4a: mean domain share in Difficult reports. Population: topic-population reports inside the taxonomy, including Other, with a Difficult or Positive tag (difficult-dominant rule). Domain share = domain sentences / all topic-assigned sentences. | figures/fig4_difficulty_domain_means.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `mean_share_difficult_ci` | see table below | 95% CI (mean +/- 1.96 s.e.m.) of mean_share_difficult. | figures/fig4_difficulty_domain_means.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `mean_share_positive` | see table below | Fig. 4a: mean domain share in Positive reports. Population: topic-population reports inside the taxonomy, including Other, with a Difficult or Positive tag (difficult-dominant rule). Domain share = domain sentences / all topic-assigned sentences. | figures/fig4_difficulty_domain_means.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `mean_share_positive_ci` | see table below | 95% CI (mean +/- 1.96 s.e.m.) of mean_share_positive. | figures/fig4_difficulty_domain_means.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `difference_share` | see table below | Fig. 4a: Difficult minus Positive mean domain share (x100 for percentage points). | figures/fig4_difficulty_domain_means.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `cardiac_ratio_difficult_to_positive` | 2.319 | How many times larger the mean cardiac share is in Difficult than in Positive reports. | computed: mean_share_difficult.cardiac / mean_share_positive.cardiac |
| `domain_order_by_difference` | cardiac; gastrointestinal; pain; urogenital; vestibular; thermoregulatory; respiratory; hunger_thirst; fatigue; somatosensory | Fig. 4a row order: domains sorted by Difficult minus Positive, largest first. | figures/fig4_difficulty_domain_means.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `n_difficult_by_class` | see table below | Fig. 4b: Difficult reports per analysed class. | figures/fig4_difficulty_cohens_d.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `n_positive_by_class` | see table below | Fig. 4b: Positive reports per analysed class. | figures/fig4_difficulty_cohens_d.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `cohens_d_by_class` | see table below | Fig. 4b: Difficult-minus-Positive Cohen's d (pooled SD) per class and domain; null = not tested. Welch t-test per class x domain cell (eight analysed classes x ten domains, cells with at least MIN_N = 30 reports per group), BH-FDR across all tested cells. | figures/fig4_difficulty_cohens_d.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `p_by_class` | see table below | Fig. 4b: raw two-sided Welch p per class and domain. Welch t-test per class x domain cell (eight analysed classes x ten domains, cells with at least MIN_N = 30 reports per group), BH-FDR across all tested cells. | figures/fig4_difficulty_cohens_d.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `q_by_class` | see table below | Fig. 4b: BH-FDR q per class and domain. Welch t-test per class x domain cell (eight analysed classes x ten domains, cells with at least MIN_N = 30 reports per group), BH-FDR across all tested cells. | figures/fig4_difficulty_cohens_d.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `n_comparisons` | 80 | Class x domain cells tested and entering the FDR family. Welch t-test per class x domain cell (eight analysed classes x ten domains, cells with at least MIN_N = 30 reports per group), BH-FDR across all tested cells. | figures/fig4_difficulty_cohens_d.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `n_cells_fdr_significant` | 26 | Tested cells with q < 0.05. | figures/fig4_difficulty_cohens_d.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `cardiac_d_range` | see table below | Range of the cardiac Difficult-minus-Positive d across the analysed classes. | figures/fig4_difficulty_cohens_d.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `n_classes_cardiac_d_positive` | 8 | Analysed classes with a positive cardiac d. | figures/fig4_difficulty_cohens_d.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `n_classes_cardiac_fdr_significant` | 7 | Analysed classes whose cardiac difference has q < 0.05. | figures/fig4_difficulty_cohens_d.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `cardiac_classes_fdr_significant` | Psychedelic; Dissociative; Empathogen; Stimulant; Cannabinoid; Opioid; Deliriant | The classes counted in n_classes_cardiac_fdr_significant. | figures/fig4_difficulty_cohens_d.csv; recomputed by src/visualization/manuscript/fig4_distress.py::compute_tables and checked equal |
| `pooled_cohens_d` | see table below | Fig. 4a: pooled (all classes incl. Other) Difficult-minus-Positive Cohen's d (pooled SD) per domain. | computed with src/visualization/manuscript/fig4_distress.py::load_difficulty_data and _cohens_d (the Fig. 4a report shares); equals results/revision/difficulty_sensitivity/pooled_domain_contrast_all_rules.csv (mainline) and results/revision/denominator_sensitivity/mainline_difficulty_pooled.csv |
| `pooled_cohens_d_ci` | see table below | Normal-approximation 95% CI of pooled_cohens_d (difficulty_domain_deepdive._cohens_d_ci). | computed with src/visualization/manuscript/fig4_distress.py::load_difficulty_data and _cohens_d (the Fig. 4a report shares); equals results/revision/difficulty_sensitivity/pooled_domain_contrast_all_rules.csv (mainline) and results/revision/denominator_sensitivity/mainline_difficulty_pooled.csv |
| `pooled_p` | see table below | Two-sided Welch p of the pooled contrast per domain. | computed with src/visualization/manuscript/fig4_distress.py::load_difficulty_data and _cohens_d (the Fig. 4a report shares); equals results/revision/difficulty_sensitivity/pooled_domain_contrast_all_rules.csv (mainline) and results/revision/denominator_sensitivity/mainline_difficulty_pooled.csv |
| `pooled_q` | see table below | BH-FDR q over the ten pooled domain contrasts. | computed with src/visualization/manuscript/fig4_distress.py::load_difficulty_data and _cohens_d (the Fig. 4a report shares); equals results/revision/difficulty_sensitivity/pooled_domain_contrast_all_rules.csv (mainline) and results/revision/denominator_sensitivity/mainline_difficulty_pooled.csv |
| `cardiac_difference_pp` | 5.652 | Fig. 4a: Difficult minus Positive mean cardiac share, percentage points. | computed: 100 x difficulty_domains.difference_share.cardiac |

### `difficulty_domains.n_per_group`

| Item | Value |
|---|---|
| Difficult | 7,863 |
| Positive | 5,260 |

### `difficulty_domains.mean_share_difficult`

| Item | Value |
|---|---|
| gastrointestinal | 0.10525 |
| somatosensory | 0.08535 |
| pain | 0.11824 |
| cardiac | 0.09939 |
| respiratory | 0.06901 |
| thermoregulatory | 0.05323 |
| fatigue | 0.04519 |
| vestibular | 0.0407 |
| hunger_thirst | 0.03599 |
| urogenital | 0.04443 |

### `difficulty_domains.mean_share_difficult_ci`

| Item | Value |
|---|---|
| gastrointestinal | 0.10053; 0.10998 |
| somatosensory | 0.08107; 0.08964 |
| pain | 0.11314; 0.12334 |
| cardiac | 0.0945; 0.10428 |
| respiratory | 0.06495; 0.07307 |
| thermoregulatory | 0.04992; 0.05654 |
| fatigue | 0.04202; 0.04836 |
| vestibular | 0.0376; 0.0438 |
| hunger_thirst | 0.03321; 0.03878 |
| urogenital | 0.04125; 0.04762 |

### `difficulty_domains.mean_share_positive`

| Item | Value |
|---|---|
| gastrointestinal | 0.07222 |
| somatosensory | 0.10799 |
| pain | 0.09383 |
| cardiac | 0.04287 |
| respiratory | 0.07337 |
| thermoregulatory | 0.0567 |
| fatigue | 0.0556 |
| vestibular | 0.03535 |
| hunger_thirst | 0.04552 |
| urogenital | 0.0368 |

### `difficulty_domains.mean_share_positive_ci`

| Item | Value |
|---|---|
| gastrointestinal | 0.06732; 0.07711 |
| somatosensory | 0.10189; 0.1141 |
| pain | 0.08792; 0.09974 |
| cardiac | 0.03885; 0.04688 |
| respiratory | 0.06792; 0.07882 |
| thermoregulatory | 0.0521; 0.0613 |
| fatigue | 0.051; 0.06021 |
| vestibular | 0.03162; 0.03908 |
| hunger_thirst | 0.04148; 0.04955 |
| urogenital | 0.03314; 0.04046 |

### `difficulty_domains.difference_share`

| Item | Value |
|---|---|
| gastrointestinal | 0.03303 |
| somatosensory | -0.02264 |
| pain | 0.02441 |
| cardiac | 0.05652 |
| respiratory | -0.00436 |
| thermoregulatory | -0.00347 |
| fatigue | -0.01041 |
| vestibular | 0.00535 |
| hunger_thirst | -0.00953 |
| urogenital | 0.00763 |

### `difficulty_domains.n_difficult_by_class`

| Item | Value |
|---|---|
| Psychedelic | 3,005 |
| Dissociative | 888 |
| Empathogen | 325 |
| Stimulant | 462 |
| Cannabinoid | 961 |
| Opioid | 337 |
| Depressant | 582 |
| Deliriant | 560 |

### `difficulty_domains.n_positive_by_class`

| Item | Value |
|---|---|
| Psychedelic | 2,521 |
| Dissociative | 502 |
| Empathogen | 460 |
| Stimulant | 299 |
| Cannabinoid | 384 |
| Opioid | 301 |
| Depressant | 251 |
| Deliriant | 115 |

### `difficulty_domains.cohens_d_by_class`

| Item | Value |
|---|---|
| Psychedelic | gastrointestinal: 0.107, somatosensory: -0.0723, pain: 0.1347, cardiac: 0.2018, respiratory: 0.0357, thermoregulatory: 0.0121, fatigue: -0.0813, vestibular: 0.0158, hunger_thirst: -0.0692, urogenital: 0.0476 |
| Dissociative | gastrointestinal: 0.2631, somatosensory: -0.0371, pain: 0.1021, cardiac: 0.1893, respiratory: -0.154, thermoregulatory: 0.0913, fatigue: 0.0787, vestibular: -0.0396, hunger_thirst: 0.0183, urogenital: 0.1074 |
| Empathogen | gastrointestinal: 0.2461, somatosensory: -0.2546, pain: 0.2219, cardiac: 0.2363, respiratory: -0.0512, thermoregulatory: -0.0368, fatigue: -0.1197, vestibular: 0.0194, hunger_thirst: -0.018, urogenital: -0.0396 |
| Stimulant | gastrointestinal: -0.0289, somatosensory: -0.0793, pain: -0.0012, cardiac: 0.4582, respiratory: 0.0539, thermoregulatory: 0.0336, fatigue: -0.1686, vestibular: 0.0655, hunger_thirst: -0.0965, urogenital: -0.0677 |
| Cannabinoid | gastrointestinal: 0.1383, somatosensory: -0.1571, pain: 0.0823, cardiac: 0.6016, respiratory: -0.2323, thermoregulatory: -0.0149, fatigue: -0.1021, vestibular: -0.0237, hunger_thirst: -0.0139, urogenital: 0.0033 |
| Opioid | gastrointestinal: 0.4154, somatosensory: -0.2293, pain: -0.091, cardiac: 0.2993, respiratory: 0.1124, thermoregulatory: -0.038, fatigue: -0.06, vestibular: 0.2143, hunger_thirst: 0.0607, urogenital: 0.2303 |
| Depressant | gastrointestinal: 0.3182, somatosensory: -0.1805, pain: 0.2297, cardiac: 0.1576, respiratory: 0.0467, thermoregulatory: -0.049, fatigue: 0.0243, vestibular: 0.0531, hunger_thirst: -0.1304, urogenital: 0.2111 |
| Deliriant | gastrointestinal: 0.1184, somatosensory: 0.0724, pain: 0.2614, cardiac: 0.2585, respiratory: 0.0667, thermoregulatory: -0.1721, fatigue: -0.0563, vestibular: -0.1319, hunger_thirst: -0.2594, urogenital: 0.0788 |

### `difficulty_domains.p_by_class`

| Item | Value |
|---|---|
| Psychedelic | gastrointestinal: 6.582e-05, somatosensory: 0.008024, pain: 5.247e-07, cardiac: 1.805e-14, respiratory: 0.1859, thermoregulatory: 0.6555, fatigue: 0.003132, vestibular: 0.5595, hunger_thirst: 0.01151, urogenital: 0.07704 |
| Dissociative | gastrointestinal: 2.759e-08, somatosensory: 0.5015, pain: 0.06179, cardiac: 0.0001542, respiratory: 0.008959, thermoregulatory: 0.09397, fatigue: 0.1411, vestibular: 0.4828, hunger_thirst: 0.7422, urogenital: 0.03943 |
| Empathogen | gastrointestinal: 0.0012, somatosensory: 0.0001945, pain: 0.002894, cardiac: 0.001856, respiratory: 0.4646, thermoregulatory: 0.6023, fatigue: 0.09024, vestibular: 0.7855, hunger_thirst: 0.799, urogenital: 0.5915 |
| Stimulant | gastrointestinal: 0.708, somatosensory: 0.3055, pain: 0.9877, cardiac: 2.895e-11, respiratory: 0.4679, thermoregulatory: 0.6527, fatigue: 0.03015, vestibular: 0.3683, hunger_thirst: 0.2024, urogenital: 0.3828 |
| Cannabinoid | gastrointestinal: 0.01697, somatosensory: 0.02237, pain: 0.1821, cardiac: 2.815e-37, respiratory: 0.00114, thermoregulatory: 0.8191, fatigue: 0.1463, vestibular: 0.722, hunger_thirst: 0.8219, urogenital: 0.9585 |
| Opioid | gastrointestinal: 1.392e-07, somatosensory: 0.004976, pain: 0.2561, cardiac: 0.0001184, respiratory: 0.1545, thermoregulatory: 0.6341, fatigue: 0.4534, vestibular: 0.005581, hunger_thirst: 0.447, urogenital: 0.002969 |
| Depressant | gastrointestinal: 1.034e-06, somatosensory: 0.02796, pain: 0.0007173, cardiac: 0.02152, respiratory: 0.5264, thermoregulatory: 0.5359, fatigue: 0.7399, vestibular: 0.4715, hunger_thirst: 0.1219, urogenital: 0.0003275 |
| Deliriant | gastrointestinal: 0.2194, somatosensory: 0.4578, pain: 0.0006888, cardiac: 0.001397, respiratory: 0.4406, thermoregulatory: 0.1665, fatigue: 0.6013, vestibular: 0.2842, hunger_thirst: 0.05357, urogenital: 0.4552 |

### `difficulty_domains.q_by_class`

| Item | Value |
|---|---|
| Psychedelic | gastrointestinal: 0.0006582, somatosensory: 0.02675, pain: 6.996e-06, cardiac: 7.221e-13, respiratory: 0.338, thermoregulatory: 0.7491, fatigue: 0.01193, vestibular: 0.6993, hunger_thirst: 0.0354, urogenital: 0.1761 |
| Dissociative | gastrointestinal: 5.518e-07, somatosensory: 0.6577, pain: 0.1454, cardiac: 0.001234, respiratory: 0.02867, thermoregulatory: 0.2032, fatigue: 0.2895, vestibular: 0.6437, hunger_thirst: 0.8024, urogenital: 0.09857 |
| Empathogen | gastrointestinal: 0.006001, somatosensory: 0.001415, pain: 0.01188, cardiac: 0.008247, respiratory: 0.6394, thermoregulatory: 0.7192, fatigue: 0.2005, vestibular: 0.8379, hunger_thirst: 0.841, urogenital: 0.7192 |
| Stimulant | gastrointestinal: 0.7977, somatosensory: 0.4988, pain: 0.9877, cardiac: 7.721e-10, respiratory: 0.6394, thermoregulatory: 0.7491, fatigue: 0.07782, vestibular: 0.5892, hunger_thirst: 0.3598, urogenital: 0.6004 |
| Cannabinoid | gastrointestinal: 0.05028, somatosensory: 0.06171, pain: 0.338, cardiac: 2.252e-35, respiratory: 0.006001, thermoregulatory: 0.843, fatigue: 0.2926, vestibular: 0.8022, hunger_thirst: 0.843, urogenital: 0.9706 |
| Opioid | gastrointestinal: 2.227e-06, somatosensory: 0.01809, pain: 0.4359, cardiac: 0.001053, respiratory: 0.3014, thermoregulatory: 0.7461, fatigue: 0.6394, vestibular: 0.01941, hunger_thirst: 0.6394, urogenital: 0.01188 |
| Depressant | gastrointestinal: 1.181e-05, somatosensory: 0.07457, pain: 0.004099, cardiac: 0.06149, respiratory: 0.6792, thermoregulatory: 0.6805, fatigue: 0.8024, vestibular: 0.6394, hunger_thirst: 0.2566, urogenital: 0.002183 |
| Deliriant | gastrointestinal: 0.3816, somatosensory: 0.6394, pain: 0.004099, cardiac: 0.006575, respiratory: 0.6394, thermoregulatory: 0.3171, fatigue: 0.7192, vestibular: 0.4737, hunger_thirst: 0.1299, urogenital: 0.6394 |

### `difficulty_domains.cardiac_d_range`

| Item | Value |
|---|---|
| min | 0.1576 |
| min_class | Depressant |
| max | 0.6016 |
| max_class | Cannabinoid |

### `difficulty_domains.pooled_cohens_d`

| Item | Value |
|---|---|
| gastrointestinal | 0.1641 |
| somatosensory | -0.1092 |
| pain | 0.108 |
| cardiac | 0.2891 |
| respiratory | -0.0228 |
| thermoregulatory | -0.0219 |
| fatigue | -0.0673 |
| vestibular | 0.0384 |
| hunger_thirst | -0.0702 |
| urogenital | 0.0542 |

### `difficulty_domains.pooled_cohens_d_ci`

| Item | Value |
|---|---|
| gastrointestinal | 0.1291; 0.199 |
| somatosensory | -0.1442; -0.0743 |
| pain | 0.073; 0.1429 |
| cardiac | 0.254; 0.3242 |
| respiratory | -0.0577; 0.0121 |
| thermoregulatory | -0.0568; 0.013 |
| fatigue | -0.1022; -0.0323 |
| vestibular | 0.0035; 0.0733 |
| hunger_thirst | -0.1051; -0.0353 |
| urogenital | 0.0193; 0.0891 |

### `difficulty_domains.pooled_p`

| Item | Value |
|---|---|
| gastrointestinal | 2.121e-21 |
| somatosensory | 2.79e-09 |
| pain | 9.246e-10 |
| cardiac | 8.591e-68 |
| respiratory | 0.2088 |
| thermoregulatory | 0.2299 |
| fatigue | 0.0002619 |
| vestibular | 0.03061 |
| hunger_thirst | 0.00014 |
| urogenital | 0.002067 |

### `difficulty_domains.pooled_q`

| Item | Value |
|---|---|
| gastrointestinal | 1.06e-20 |
| somatosensory | 6.976e-09 |
| pain | 3.082e-09 |
| cardiac | 8.591e-67 |
| respiratory | 0.2299 |
| thermoregulatory | 0.2299 |
| fatigue | 0.0004366 |
| vestibular | 0.03826 |
| hunger_thirst | 0.00028 |
| urogenital | 0.002953 |

## Social-setting domain shares (supplement)

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_per_group` | see table below | Reports per social-setting group (equals social.n_per_group). Population: topic-population reports inside the taxonomy, including Other, with a social-setting tag (first match: Alone, Small Group, Large/Public). Unadjusted for drug class or route. | figures/fig4_social_domain_means.csv; recomputed by src/visualization/manuscript/sfig_social_setting.py::compute_social and checked equal |
| `mean_share_by_group` | see table below | Mean domain share per social-setting group. Population: topic-population reports inside the taxonomy, including Other, with a social-setting tag (first match: Alone, Small Group, Large/Public). Unadjusted for drug class or route. | figures/fig4_social_domain_means.csv; recomputed by src/visualization/manuscript/sfig_social_setting.py::compute_social and checked equal |
| `mean_share_ci_by_group` | see table below | 95% CI (mean +/- 1.96 s.e.m.) of mean_share_by_group. | figures/fig4_social_domain_means.csv; recomputed by src/visualization/manuscript/sfig_social_setting.py::compute_social and checked equal |
| `anova_f` | see table below | One-way ANOVA F across the three groups, per domain. | figures/fig4_social_domain_means.csv; recomputed by src/visualization/manuscript/sfig_social_setting.py::compute_social and checked equal |
| `anova_p` | see table below | Raw ANOVA p per domain. | figures/fig4_social_domain_means.csv; recomputed by src/visualization/manuscript/sfig_social_setting.py::compute_social and checked equal |
| `anova_q` | see table below | BH-FDR q across the ten domain ANOVAs. | figures/fig4_social_domain_means.csv; recomputed by src/visualization/manuscript/sfig_social_setting.py::compute_social and checked equal |
| `n_domains_tested` | 10 | Domain ANOVAs in the FDR family. | figures/fig4_social_domain_means.csv; recomputed by src/visualization/manuscript/sfig_social_setting.py::compute_social and checked equal |
| `domains_fdr_significant` | somatosensory; pain; cardiac; respiratory; thermoregulatory; fatigue; vestibular; hunger_thirst | Domains with q < 0.05. | figures/fig4_social_domain_means.csv; recomputed by src/visualization/manuscript/sfig_social_setting.py::compute_social and checked equal |
| `n_domains_fdr_significant` | 8 | Domains with q < 0.05. | figures/fig4_social_domain_means.csv; recomputed by src/visualization/manuscript/sfig_social_setting.py::compute_social and checked equal |
| `domains_not_significant` | gastrointestinal; urogenital | Domains with q >= 0.05. | figures/fig4_social_domain_means.csv; recomputed by src/visualization/manuscript/sfig_social_setting.py::compute_social and checked equal |

### `social_domains.n_per_group`

| Item | Value |
|---|---|
| Alone | 9,059 |
| Small Group | 9,800 |
| Large/Public | 1,675 |

### `social_domains.mean_share_by_group`

| Item | Value |
|---|---|
| Alone | gastrointestinal: 0.08578, somatosensory: 0.09689, pain: 0.09193, cardiac: 0.06175, respiratory: 0.07856, thermoregulatory: 0.04616, fatigue: 0.05962, vestibular: 0.03586, hunger_thirst: 0.04023, urogenital: 0.03633 |
| Small Group | gastrointestinal: 0.08889, somatosensory: 0.1086, pain: 0.09556, cardiac: 0.0554, respiratory: 0.08564, thermoregulatory: 0.05389, fatigue: 0.04867, vestibular: 0.04175, hunger_thirst: 0.03541, urogenital: 0.03729 |
| Large/Public | gastrointestinal: 0.08175, somatosensory: 0.09514, pain: 0.10653, cardiac: 0.05076, respiratory: 0.04845, thermoregulatory: 0.0648, fatigue: 0.07133, vestibular: 0.03666, hunger_thirst: 0.05089, urogenital: 0.03397 |

### `social_domains.mean_share_ci_by_group`

| Item | Value |
|---|---|
| Alone | gastrointestinal: 0.08189; 0.08966, somatosensory: 0.09264; 0.10115, pain: 0.08788; 0.09598, cardiac: 0.05825; 0.06526, respiratory: 0.07437; 0.08276, thermoregulatory: 0.04324; 0.04908, fatigue: 0.0561; 0.06314, vestibular: 0.03309; 0.03863, hunger_thirst: 0.03754; 0.04292, urogenital: 0.03372; 0.03894 |
| Small Group | gastrointestinal: 0.08483; 0.09296, somatosensory: 0.10414; 0.11306, pain: 0.09135; 0.09977, cardiac: 0.0521; 0.0587, respiratory: 0.08138; 0.08991, thermoregulatory: 0.0507; 0.05708, fatigue: 0.04554; 0.0518, vestibular: 0.03882; 0.04468, hunger_thirst: 0.03287; 0.03795, urogenital: 0.03463; 0.03994 |
| Large/Public | gastrointestinal: 0.07249; 0.09101, somatosensory: 0.08483; 0.10544, pain: 0.09526; 0.11779, cardiac: 0.04288; 0.05864, respiratory: 0.04068; 0.05622, thermoregulatory: 0.05631; 0.07329, fatigue: 0.06245; 0.0802, vestibular: 0.03029; 0.04303, hunger_thirst: 0.04338; 0.05839, urogenital: 0.02775; 0.04019 |

### `social_domains.anova_f`

| Item | Value |
|---|---|
| gastrointestinal | 1.2199 |
| somatosensory | 7.8999 |
| pain | 3.5994 |
| cardiac | 4.9757 |
| respiratory | 23.4067 |
| thermoregulatory | 12.8247 |
| fatigue | 18.6642 |
| vestibular | 4.2943 |
| hunger_thirst | 10.796 |
| urogenital | 0.4939 |

### `social_domains.anova_p`

| Item | Value |
|---|---|
| gastrointestinal | 0.2953 |
| somatosensory | 0.0003719 |
| pain | 0.02736 |
| cardiac | 0.006912 |
| respiratory | 7.017e-11 |
| thermoregulatory | 2.715e-06 |
| fatigue | 7.973e-09 |
| vestibular | 0.01366 |
| hunger_thirst | 2.06e-05 |
| urogenital | 0.6103 |

### `social_domains.anova_q`

| Item | Value |
|---|---|
| gastrointestinal | 0.3281 |
| somatosensory | 0.0007438 |
| pain | 0.0342 |
| cardiac | 0.01152 |
| respiratory | 7.017e-10 |
| thermoregulatory | 9.05e-06 |
| fatigue | 3.986e-08 |
| vestibular | 0.01951 |
| hunger_thirst | 5.149e-05 |
| urogenital | 0.6103 |

## Human validation of LLM labels and classifier (revision)

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_sampled` | 1,350 | Sentences sampled for human rating from the 20,000 LLM-labelled sentences: 9 class labels x 3 classifier-score strata, seed 42. | results/revision/human_validation/tables/validation_design.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `n_cells` | 27 | Sampling cells (class label x score stratum). | results/revision/human_validation/tables/validation_design.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `n_per_cell` | 50 | Sentences sampled per cell. | results/revision/human_validation/tables/validation_design.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `n_excluded_items` | 20 | Sampled items whose report is now in the 'Excluded' class (final taxonomy); dropped from every analysis. | results/revision/human_validation/tables/validation_design.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `n_undecidable` | 10 | Non-excluded items left without a 0/1 human label (adjudicated as U, undecidable); dropped. | results/revision/human_validation/tables/validation_design.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `n_analysed` | 1,320 | Analysed items: 0/1 adjudicated human label and report not in the 'Excluded' class (n = 1,320). | results/revision/human_validation/tables/validation_design.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `n_disagreements` | 190 | Items on which the two raters disagreed on the decision or on the body-boundary flag; all went to adjudication. | results/revision/human_validation/tables/validation_design.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `n_disagreements_decision` | 162 | Items without a shared 0/1 decision (different decisions, or U from either rater). | results/revision/human_validation/tables/validation_design.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `n_disagreements_flag_only` | 28 | Items with the same 0/1 decision but a different body-boundary flag. | results/revision/human_validation/tables/validation_design.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `n_adjudicated` | 190 | Items resolved by the adjudicator (source 'adjudicated' in data/processed/human_validation/adjudicated.csv). | results/revision/human_validation/tables/validation_design.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `n_adjudicated_to_0_or_1` | 180 | Adjudicated items given a 0/1 label. | results/revision/human_validation/tables/validation_design.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `n_adjudicated_to_U` | 10 | Adjudicated items left undecidable (U). | results/revision/human_validation/tables/validation_design.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `human_human_u_missing` | see table below | Rater A vs rater B before adjudication: n, percent agreement and Cohen's kappa over non-excluded items, U treated as missing (items with U from either rater dropped); the variant used in the text. | results/revision/human_validation/tables/human_human_agreement.csv (src/analysis/revision/human_validation/merge_ratings.py), group Overall |
| `human_human_u_zero` | see table below | As human_human_u_missing, with U treated as 0 (not interoceptive). | results/revision/human_validation/tables/human_human_agreement.csv (src/analysis/revision/human_validation/merge_ratings.py), group Overall |
| `llm_vs_human_kappa` | see table below | Cohen's kappa, gpt-4.1-mini label vs adjudicated human label. Analysed items: 0/1 adjudicated human label and report not in the 'Excluded' class (n = 1,320). 'weighted' = design-weighted to corpus prevalence (weight = analysis-ready corpus sentences in the sampling cell / analysed items in the cell). 95% CI: percentile bootstrap, 2,000 replicates, items resampled within their sampling cell (staged class x score stratum), seed 42. | results/revision/human_validation/tables/human_vs_llm.csv (src/analysis/revision/human_validation/merge_ratings.py), group Overall |
| `llm_vs_human_agreement` | see table below | Proportion agreement, LLM label vs adjudicated human label. Analysed items: 0/1 adjudicated human label and report not in the 'Excluded' class (n = 1,320). 'weighted' = design-weighted to corpus prevalence (weight = analysis-ready corpus sentences in the sampling cell / analysed items in the cell). 95% CI: percentile bootstrap, 2,000 replicates, items resampled within their sampling cell (staged class x score stratum), seed 42. | results/revision/human_validation/tables/human_vs_llm.csv (src/analysis/revision/human_validation/merge_ratings.py), group Overall |
| `classifier_vs_human_all` | see table below | Classifier at threshold 0.75 vs adjudicated human label: precision, recall, F1. All analysed items (training and held-out split). 'weighted' = design-weighted to corpus prevalence (weight = analysis-ready corpus sentences in the sampling cell / analysed items in the cell). 95% CI: percentile bootstrap, 2,000 replicates, items resampled within their sampling cell (staged class x score stratum), seed 42. | results/revision/human_validation/tables/human_vs_classifier.csv (src/analysis/revision/human_validation/merge_ratings.py), group Overall |
| `classifier_vs_human_heldout` | see table below | As classifier_vs_human_all, held-out-split items only; weights recomputed over held-out items. 95% CI: percentile bootstrap, 2,000 replicates, items resampled within their sampling cell (staged class x score stratum), seed 42. | results/revision/human_validation/tables/human_vs_classifier.csv (src/analysis/revision/human_validation/merge_ratings.py), group Overall |
| `human_prevalence_weighted` | see table below | Design-weighted share of sentences that are human-positive (interoceptive): the estimated corpus prevalence over the analysis-ready, non-excluded frame (a share, 0-1). 95% CI: percentile bootstrap, 2,000 replicates, items resampled within their sampling cell (staged class x score stratum), seed 42. | results/revision/human_validation/tables/human_prevalence.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `classifier_rate_weighted_sample` | 0.09731 | Design-weighted share of sampled sentences the classifier calls positive at 0.75: the sample's estimate of the classifier's corpus rate on the same frame as human_prevalence_weighted (fixed by the score strata, so no bootstrap spread). | results/revision/human_validation/tables/human_prevalence.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `llm_rate_weighted` | see table below | Design-weighted share of sentences the LLM labels positive (a share, 0-1). 95% CI: percentile bootstrap, 2,000 replicates, items resampled within their sampling cell (staged class x score stratum), seed 42. | results/revision/human_validation/tables/human_prevalence.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `classifier_corpus_pct` | 9.78 | Classifier's interoceptive share of analysis-ready corpus sentences, in percent; the comparator for human_prevalence_weighted. | classification.pct_analysis_ready_interoceptive (this registry) |
| `precision_by_topic_status` | see table below | Precision (share human-positive) of classifier-positive analysed items by the sentence's status in the reduced BERTopic model (joined on exp_id, sentence_id): interoceptive_topic = topic in one of the ten domains; non_interoceptive_topic; outlier = topic -1; not_topic_eligible = no topic row (report failed an exclusion filter). 'weighted' = design-weighted to corpus prevalence (weight = analysis-ready corpus sentences in the sampling cell / analysed items in the cell). 95% CI: percentile bootstrap, 2,000 replicates, items resampled within their sampling cell (staged class x score stratum), seed 42. | results/revision/human_validation/tables/precision_by_topic_status.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `precision_topic_status_fisher` | see table below | Two-sided Fisher exact test of precision, interoceptive-topic vs non-interoceptive-topic plus outlier classifier-positive items; unweighted counts as [human-positive, human-negative]. | results/revision/human_validation/tables/precision_topic_status_test.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `precision_cardiac_topic` | see table below | Precision of classifier-positive analysed items in cardiac-domain topics. 'weighted' = design-weighted to corpus prevalence (weight = analysis-ready corpus sentences in the sampling cell / analysed items in the cell). 95% CI: percentile bootstrap, 2,000 replicates, items resampled within their sampling cell (staged class x score stratum), seed 42. precision_exact_ci: Clopper-Pearson on the unweighted precision. | results/revision/human_validation/tables/precision_by_domain.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `precision_by_domain` | see table below | Precision of classifier-positive analysed items per interoceptive domain (interoceptive-topic items only); small_n = fewer than 20 items. Exact CI: Clopper-Pearson on the unweighted precision; bootstrap CIs are in the source table. | results/revision/human_validation/tables/precision_by_domain.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `error_typology_counts` | see table below | Classifier-positive, human-negative analysed items (n = 197) by error category, unweighted. First-pass AI coding, pending author check (results/revision/human_validation/error_typology_codes.csv). | results/revision/human_validation/tables/error_typology_summary.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `error_typology_shares` | see table below | Shares of the error_typology_counts categories (sum to 1). First-pass AI coding, pending author check (results/revision/human_validation/error_typology_codes.csv). | results/revision/human_validation/tables/error_typology_summary.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `error_typology_counts_interoceptive_topic` | see table below | As error_typology_counts, restricted to items in interoceptive topics (n = 56). First-pass AI coding, pending author check (results/revision/human_validation/error_typology_codes.csv). | results/revision/human_validation/tables/error_typology_summary.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `error_typology_shares_interoceptive_topic` | see table below | Shares within interoceptive-topic errors (sum to 1). First-pass AI coding, pending author check (results/revision/human_validation/error_typology_codes.csv). | results/revision/human_validation/tables/error_typology_summary.csv (src/analysis/revision/human_validation/validation_summary.py) |
| `classifier_vs_human_by_class_weighted` | see table below | Per drug class (class of the item's report), classifier at 0.75 vs adjudicated human label, design-weighted precision and recall. All analysed items. 95% CI: percentile bootstrap, 2,000 replicates within sampling cells, seed 42. | results/revision/human_validation/tables/human_vs_classifier.csv (src/analysis/revision/human_validation/merge_ratings.py), subset all, weighted |
| `body_boundary_flag_rate_any_rater` | see table below | Share of rated non-excluded items carrying the body-boundary flag (codebook: body boundary, body schema or proprioception, whatever the 0/1 decision) from either rater, raw and design-weighted, per class of the item's report. | results/revision/human_validation/tables/body_boundary_rate.csv (src/analysis/revision/human_validation/merge_ratings.py) |
| `body_boundary_flag_rate_adjudicated` | see table below | Share of rated non-excluded items carrying the body-boundary flag (codebook: body boundary, body schema or proprioception, whatever the 0/1 decision) from the final adjudicated label, raw and design-weighted, per class of the item's report. | results/revision/human_validation/tables/body_boundary_rate.csv (src/analysis/revision/human_validation/merge_ratings.py) |

**Notes**

- `n_per_cell` — every cell: 50
- `precision_cardiac_topic` — Small n (fewer than 20 items): the within-cell bootstrap understates uncertainty; quote n and the exact interval with any estimate.
- `precision_by_domain` — Per-domain n is small; descriptive only.
- `classifier_vs_human_by_class_weighted` — 24 to 35 human-positive items per class: descriptive only.
- `body_boundary_flag_rate_any_rater` — n counts items with a flag decision, so it differs slightly from n_analysed.
- `body_boundary_flag_rate_adjudicated` — n counts items with a flag decision, so it differs slightly from n_analysed.

### `human_validation.human_human_u_missing`

| Item | Value |
|---|---|
| n | 1,284 |
| pct_agreement | 90.97 |
| kappa | 0.7105 |

### `human_validation.human_human_u_zero`

| Item | Value |
|---|---|
| n | 1,330 |
| pct_agreement | 89.32 |
| kappa | 0.6631 |

### `human_validation.llm_vs_human_kappa`

| Item | Value |
|---|---|
| unweighted | est: 0.6689, ci: 0.6239; 0.7141 |
| weighted | est: 0.6814, ci: 0.6134; 0.7446 |

### `human_validation.llm_vs_human_agreement`

| Item | Value |
|---|---|
| unweighted | est: 0.8795, ci: 0.8636; 0.8955 |
| weighted | est: 0.9543, ci: 0.9448; 0.9632 |

### `human_validation.classifier_vs_human_all`

| Item | Value |
|---|---|
| unweighted | n: 1,320, precision: est: 0.5482, ci: 0.5; 0.5963, recall: est: 0.9228, ci: 0.891; 0.9533, f1: est: 0.6878, ci: 0.6459; 0.7268 |
| weighted | n: 1,320, precision: est: 0.5507, ci: 0.483; 0.6166, recall: est: 0.8847, ci: 0.8126; 0.9405, f1: est: 0.6789, ci: 0.6192; 0.7347 |

### `human_validation.classifier_vs_human_heldout`

| Item | Value |
|---|---|
| unweighted | n: 1,125, precision: est: 0.5336, ci: 0.4704; 0.5968, recall: est: 0.871, ci: 0.8205; 0.9187, f1: est: 0.6618, ci: 0.6056; 0.7136 |
| weighted | n: 1,125, precision: est: 0.5412, ci: 0.4718; 0.6065, recall: est: 0.8819, ci: 0.8106; 0.9378, f1: est: 0.6707, ci: 0.6087; 0.7263 |

### `human_validation.human_prevalence_weighted`

| Item | Value |
|---|---|
| est | 0.0606 |
| ci | 0.0529; 0.0685 |

### `human_validation.llm_rate_weighted`

| Item | Value |
|---|---|
| est | 0.0942 |
| ci | 0.0858; 0.1033 |

### `human_validation.precision_by_topic_status`

| Item | Value |
|---|---|
| interoceptive_topic | n: 151, n_human_pos: 95, precision: est: 0.6291, ci: 0.5563; 0.702, precision_weighted: est: 0.6305, ci: 0.518; 0.7322 |
| non_interoceptive_topic | n: 93, n_human_pos: 39, precision: est: 0.4194, ci: 0.3226; 0.5161, precision_weighted: est: 0.4013, ci: 0.2673; 0.5418 |
| outlier | n: 192, n_human_pos: 105, precision: est: 0.5469, ci: 0.4792; 0.6146, precision_weighted: est: 0.5532, ci: 0.4557; 0.6525 |
| not_topic_eligible | n: 0, n_human_pos: 0 |
| non_interoceptive_or_outlier | n: 285, n_human_pos: 144, precision: est: 0.5053, ci: 0.4491; 0.5614, precision_weighted: est: 0.5029, ci: 0.4236; 0.5808 |
| all_classifier_positive | n: 436, n_human_pos: 239, precision: est: 0.5482, ci: 0.5023; 0.5941, precision_weighted: est: 0.5507, ci: 0.4845; 0.6205 |

### `human_validation.precision_topic_status_fisher`

| Item | Value |
|---|---|
| odds_ratio | 1.6611 |
| p | 0.01522 |
| interoceptive_topic | 95; 56 |
| non_interoceptive_or_outlier | 144; 141 |

### `human_validation.precision_cardiac_topic`

| Item | Value |
|---|---|
| n | 18 |
| n_human_pos | 12 |
| precision | est: 0.6667, ci: 0.4444; 0.8333 |
| precision_weighted | est: 0.5812, ci: 0.2545; 0.9284 |
| precision_exact_ci | 0.4099; 0.8666 |
| small_n | True |

### `human_validation.precision_by_domain`

| Item | Value |
|---|---|
| gastrointestinal | n: 22, n_human_pos: 18, precision: 0.8182, precision_weighted: 0.9061, precision_exact_ci: 0.5972; 0.9481, small_n: False |
| somatosensory | n: 20, n_human_pos: 13, precision: 0.65, precision_weighted: 0.7607, precision_exact_ci: 0.4078; 0.8461, small_n: False |
| pain | n: 27, n_human_pos: 17, precision: 0.6296, precision_weighted: 0.5222, precision_exact_ci: 0.4237; 0.806, small_n: False |
| cardiac | n: 18, n_human_pos: 12, precision: 0.6667, precision_weighted: 0.5812, precision_exact_ci: 0.4099; 0.8666, small_n: True |
| respiratory | n: 17, n_human_pos: 7, precision: 0.4118, precision_weighted: 0.5134, precision_exact_ci: 0.1844; 0.6708, small_n: True |
| thermoregulatory | n: 8, n_human_pos: 5, precision: 0.625, precision_weighted: 0.6682, precision_exact_ci: 0.2449; 0.9148, small_n: True |
| fatigue | n: 5, n_human_pos: 2, precision: 0.4, precision_weighted: 0.3487, precision_exact_ci: 0.0527; 0.8534, small_n: True |
| vestibular | n: 12, n_human_pos: 8, precision: 0.6667, precision_weighted: 0.8108, precision_exact_ci: 0.3489; 0.9008, small_n: True |
| hunger_thirst | n: 12, n_human_pos: 7, precision: 0.5833, precision_weighted: 0.4212, precision_exact_ci: 0.2767; 0.8483, small_n: True |
| urogenital | n: 10, n_human_pos: 6, precision: 0.6, precision_weighted: 0.5947, precision_exact_ci: 0.2624; 0.8784, small_n: True |

### `human_validation.error_typology_counts`

| Item | Value |
|---|---|
| general_drug_effect | 48 |
| other_person_measurement_knowledge | 47 |
| other_sense_motor_body_image | 39 |
| behaviour_event | 34 |
| emotion_metaphor | 18 |
| borderline | 11 |

### `human_validation.error_typology_shares`

| Item | Value |
|---|---|
| general_drug_effect | 0.24365 |
| other_person_measurement_knowledge | 0.23858 |
| other_sense_motor_body_image | 0.19797 |
| behaviour_event | 0.17259 |
| emotion_metaphor | 0.09137 |
| borderline | 0.05584 |

### `human_validation.error_typology_counts_interoceptive_topic`

| Item | Value |
|---|---|
| general_drug_effect | 6 |
| other_person_measurement_knowledge | 20 |
| other_sense_motor_body_image | 6 |
| behaviour_event | 10 |
| emotion_metaphor | 7 |
| borderline | 7 |

### `human_validation.error_typology_shares_interoceptive_topic`

| Item | Value |
|---|---|
| general_drug_effect | 0.10714 |
| other_person_measurement_knowledge | 0.35714 |
| other_sense_motor_body_image | 0.10714 |
| behaviour_event | 0.17857 |
| emotion_metaphor | 0.125 |
| borderline | 0.125 |

### `human_validation.classifier_vs_human_by_class_weighted`

| Item | Value |
|---|---|
| Psychedelic | n: 135, n_human_pos: 27, n_classifier_pos: 46, precision: est: 0.5672, ci: 0.4257; 0.7087, recall: est: 0.9171, ci: 0.7646; 1 |
| Dissociative | n: 165, n_human_pos: 31, n_classifier_pos: 55, precision: est: 0.4907, ci: 0.2907; 0.698, recall: est: 0.9522, ci: 0.8378; 1 |
| Empathogen | n: 119, n_human_pos: 25, n_classifier_pos: 39, precision: est: 0.5897, ci: 0.4359; 0.7436, recall: est: 0.8504, ci: 0.6749; 1 |
| Stimulant | n: 167, n_human_pos: 35, n_classifier_pos: 54, precision: est: 0.5963, ci: 0.4543; 0.7231, recall: est: 0.8435, ci: 0.7003; 1 |
| Cannabinoid | n: 148, n_human_pos: 24, n_classifier_pos: 48, precision: est: 0.5, ci: 0.3542; 0.6458, recall: est: 1, ci: 1; 1 |
| Opioid | n: 150, n_human_pos: 34, n_classifier_pos: 50, precision: est: 0.52, ci: 0.38; 0.66, recall: est: 0.6446, ci: 0.5057; 0.823 |
| Depressant | n: 149, n_human_pos: 28, n_classifier_pos: 50, precision: est: 0.52, ci: 0.38; 0.66, recall: est: 0.8425, ci: 0.6729; 1 |
| Deliriant | n: 149, n_human_pos: 26, n_classifier_pos: 49, precision: est: 0.5102, ci: 0.3673; 0.6531, recall: est: 0.9306, ci: 0.7973; 1 |
| Other | n: 138, n_human_pos: 29, n_classifier_pos: 45, precision: est: 0.5858, ci: 0.431; 0.7341, recall: est: 0.8947, ci: 0.7647; 1 |

### `human_validation.body_boundary_flag_rate_any_rater`

| Item | Value |
|---|---|
| Overall | n: 1,330, n_flagged: 47, rate: 0.03534, rate_weighted: 0.03881 |
| Psychedelic | n: 136, n_flagged: 10, rate: 0.07353, rate_weighted: 0.05619 |
| Dissociative | n: 166, n_flagged: 14, rate: 0.08434, rate_weighted: 0.04194 |
| Empathogen | n: 120, n_flagged: 4, rate: 0.03333, rate_weighted: 0.05222 |
| Stimulant | n: 167, n_flagged: 1, rate: 0.00599, rate_weighted: 0.01222 |
| Cannabinoid | n: 150, n_flagged: 6, rate: 0.04, rate_weighted: 0.02807 |
| Opioid | n: 151, n_flagged: 2, rate: 0.01325, rate_weighted: 0.00801 |
| Depressant | n: 150, n_flagged: 3, rate: 0.02, rate_weighted: 0.00935 |
| Deliriant | n: 150, n_flagged: 5, rate: 0.03333, rate_weighted: 0.01872 |
| Other | n: 140, n_flagged: 2, rate: 0.01429, rate_weighted: 0.00898 |

### `human_validation.body_boundary_flag_rate_adjudicated`

| Item | Value |
|---|---|
| Overall | n: 1,327, n_flagged: 29, rate: 0.02185, rate_weighted: 0.01598 |
| Psychedelic | n: 135, n_flagged: 7, rate: 0.05185, rate_weighted: 0.01968 |
| Dissociative | n: 166, n_flagged: 8, rate: 0.04819, rate_weighted: 0.02747 |
| Empathogen | n: 120, n_flagged: 1, rate: 0.00833, rate_weighted: 0.00257 |
| Stimulant | n: 167, n_flagged: 0, rate: 0, rate_weighted: 0 |
| Cannabinoid | n: 150, n_flagged: 5, rate: 0.03333, rate_weighted: 0.02613 |
| Opioid | n: 151, n_flagged: 2, rate: 0.01325, rate_weighted: 0.00801 |
| Depressant | n: 150, n_flagged: 1, rate: 0.00667, rate_weighted: 0.00213 |
| Deliriant | n: 148, n_flagged: 3, rate: 0.02027, rate_weighted: 0.00957 |
| Other | n: 140, n_flagged: 2, rate: 0.01429, rate_weighted: 0.00898 |

## Eight-class decoding and substance-name masking (Fig. 3c-d)

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_reports` | 21,134 | Reports in the eight-class decoding. Population: reports in the eight analysed classes with at least one sentence in an interoceptive domain (Other, non-drug and Excluded reports dropped); target = report-level drug class. Same features, estimators, 80/20 stratified split (seed 42) and 5-fold training CV as the mainline decoding; the estimator and then the feature set are chosen by training-CV macro-F1, the test set is scored once. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `n_classes` | 8 | Classes in the eight-class decoding. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `n_reports_by_class` | see table below | Reports per class in the eight-class decoding. | results/revision/decoding/class_counts.csv |
| `n_test` | 4,227 | Reports in the held-out test set (20%). | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `selected_feature_set` | InteroProb+Topic (105d) | Feature set selected by training-CV macro-F1. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `selected_estimator` | Logistic Regression | Estimator selected within that feature set. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `cv_macro_f1_by_estimator_selected_set` | see table below | Training-CV macro-F1 (mean of 5 folds) of each estimator on the selected feature set. | results/revision/decoding/cv_results_eight_class.csv |
| `chance_macro_f1` | 0.124 | Stratified-chance baseline macro-F1 (training CV). | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `macro_f1_cv_mean` | 0.3015 | Training-CV macro-F1, mean over 5 folds, selected model. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `macro_f1_cv_sd` | 0.0073 | Training-CV macro-F1 SD over 5 folds, selected model. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `macro_f1_test` | 0.3052 | Held-out macro-F1 of the selected model. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `accuracy_test` | 0.352 | Held-out accuracy. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `balanced_accuracy_test` | 0.3501 | Held-out balanced accuracy (uniform chance 1/8 = 0.125). | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `ratio_to_chance` | 2.46 | Held-out macro-F1 over stratified-chance macro-F1 (same definition as decoding.ratio_to_chance). | computed: results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) test_f1_macro / chance_f1_stratified |
| `ratio_to_chance_cv` | 2.43 | Training-CV macro-F1 over stratified-chance macro-F1 (same definition as decoding.ratio_to_chance_cv). | computed: results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) cv_f1_macro_mean / chance_f1_stratified |
| `balanced_accuracy_ratio_to_uniform` | 2.8 | Held-out balanced accuracy divided by uniform chance 1/8. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `f1_per_class` | see table below | Held-out F1 per class, selected model. | results/revision/decoding/classification_report_eight_class.csv |
| `recall_per_class` | see table below | Held-out recall per class (the diagonal of the row-normalised confusion matrix). | results/revision/decoding/classification_report_eight_class.csv |
| `best_class` | see table below | Class with the highest held-out F1. | results/revision/decoding/classification_report_eight_class.csv |
| `worst_class` | see table below | Class with the lowest held-out F1. | results/revision/decoding/classification_report_eight_class.csv |
| `largest_confusion_by_class` | see table below | Per true class, the wrong class it is most often predicted as and the share of its test reports predicted so (row-normalised confusion, selected model). | results/revision/decoding/confusion_rownorm_eight_class.csv |
| `largest_confusions` | true: Depressant, predicted: Opioid, share: 0.2074; true: Depressant, predicted: Deliriant, share: 0.192; true: Empathogen, predicted: Psychedelic, share: 0.1891; true: Depressant, predicted: Stimulant, share: 0.1827; true: Cannabinoid, predicted: Psychedelic, share: 0.1667 | The five largest off-diagonal cells of the row-normalised test confusion matrix (share of the true class's test reports). | results/revision/decoding/confusion_rownorm_eight_class.csv |
| `masked_n_reports` | 20,813 | Reports in the masked variant. Masked variant: every interoceptive sentence containing a substance name (lexicon of 2,112 names) is removed and the features are rebuilt; reports left with no domain sentence drop out. Control: unmasked features on exactly the masked report set. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `masked_selected_model` | see table below | Model selected in the masked variant. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `masked_macro_f1_cv_mean` | 0.3035 | Masked variant: training-CV macro-F1, mean. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `masked_macro_f1_cv_sd` | 0.0099 | Masked variant: training-CV macro-F1, SD. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `masked_macro_f1_test` | 0.308 | Masked variant: held-out macro-F1. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `masked_balanced_accuracy_test` | 0.3389 | Masked variant: held-out balanced accuracy. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `control_macro_f1_cv_mean` | 0.3043 | Control (unmasked, masked report set): training-CV macro-F1, mean. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `control_macro_f1_test` | 0.3034 | Control: held-out macro-F1. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `control_balanced_accuracy_test` | 0.3358 | Control: held-out balanced accuracy. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) |
| `masking_change_vs_control` | see table below | Masked minus control on the same reports (positive = masking raised the score). | computed: results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) eight_class_masked minus eight_class_masked_set_unmasked |
| `mask_sentences` | see table below | Interoceptive sentences of the eight-class decoding reports that contain a substance name, all and within the ten interoceptive domains. | results/revision/decoding/mask_removal_summary.csv |
| `mask_reports` | see table below | Reports touched by masking and reports dropped because no domain sentence was left. | results/revision/decoding/mask_removal_summary.csv |
| `mask_pct_sentences_removed_by_class` | see table below | Per class, percent of interoceptive sentences removed by masking. | results/revision/decoding/mask_removal_summary.csv |
| `masked_f1_per_class` | see table below | Masked variant: held-out F1 per class. | results/revision/decoding/per_class_f1.csv |
| `fine_grained_decoding_keys` | decoding | Pointer: the 13-group decoding (supplement) is the 'decoding' section of this registry; summary.csv's mainline_fine row was checked equal to it here. | results/revision/decoding/summary.csv (src/analysis/revision/decoding_variants.py) (row mainline_fine) = this registry's decoding section |

**Notes**

- `n_reports_by_class` — The decoding population (eight classes, at least one domain sentence) is not one of the three drug_class populations; state which population when quoting class Ns.
- `cv_macro_f1_by_estimator_selected_set` — Logistic regression and gradient boosting are within CV noise of each other; the masked variants select gradient boosting.

### `decoding_eight_class.n_reports_by_class`

| Item | Value |
|---|---|
| Stimulant | 1,986 |
| Empathogen | 1,190 |
| Psychedelic | 9,148 |
| Dissociative | 2,556 |
| Cannabinoid | 1,922 |
| Deliriant | 1,248 |
| Depressant | 1,615 |
| Opioid | 1,469 |

### `decoding_eight_class.cv_macro_f1_by_estimator_selected_set`

| Item | Value |
|---|---|
| Logistic Regression | 0.3015 |
| Random Forest | 0.2274 |
| Gradient Boosting | 0.2976 |

### `decoding_eight_class.f1_per_class`

| Item | Value |
|---|---|
| Stimulant | 0.3035 |
| Empathogen | 0.2382 |
| Psychedelic | 0.478 |
| Dissociative | 0.3672 |
| Cannabinoid | 0.2338 |
| Deliriant | 0.3069 |
| Depressant | 0.1724 |
| Opioid | 0.3413 |

### `decoding_eight_class.recall_per_class`

| Item | Value |
|---|---|
| Stimulant | 0.3753 |
| Empathogen | 0.3403 |
| Psychedelic | 0.3617 |
| Dissociative | 0.3992 |
| Cannabinoid | 0.1979 |
| Deliriant | 0.464 |
| Depressant | 0.1796 |
| Opioid | 0.483 |

### `decoding_eight_class.best_class`

| Item | Value |
|---|---|
| class | Psychedelic |
| f1 | 0.478 |

### `decoding_eight_class.worst_class`

| Item | Value |
|---|---|
| class | Depressant |
| f1 | 0.1724 |

### `decoding_eight_class.largest_confusion_by_class`

| Item | Value |
|---|---|
| Stimulant | predicted: Empathogen, share: 0.1108 |
| Empathogen | predicted: Psychedelic, share: 0.1891 |
| Psychedelic | predicted: Dissociative, share: 0.141 |
| Dissociative | predicted: Psychedelic, share: 0.1155 |
| Cannabinoid | predicted: Psychedelic, share: 0.1667 |
| Deliriant | predicted: Psychedelic, share: 0.108 |
| Depressant | predicted: Opioid, share: 0.2074 |
| Opioid | predicted: Depressant, share: 0.1429 |

### `decoding_eight_class.masked_selected_model`

| Item | Value |
|---|---|
| feature_set | InteroProb+Topic (105d) |
| estimator | Gradient Boosting |

### `decoding_eight_class.masking_change_vs_control`

| Item | Value |
|---|---|
| cv_macro_f1 | -0.0008 |
| test_macro_f1 | 0.0046 |
| test_balanced_accuracy | 0.0031 |

### `decoding_eight_class.mask_sentences`

| Item | Value |
|---|---|
| n_interoceptive_sentences | 153,852 |
| n_removed | 15,223 |
| pct_removed | 9.89 |
| n_domain_sentences | 63,646 |
| n_domain_removed | 2,055 |
| pct_domain_removed | 3.23 |

### `decoding_eight_class.mask_reports`

| Item | Value |
|---|---|
| n_reports | 21,134 |
| n_with_any_removed | 8,670 |
| n_dropped | 321 |
| pct_dropped | 1.52 |

### `decoding_eight_class.mask_pct_sentences_removed_by_class`

| Item | Value |
|---|---|
| Stimulant | 12.45 |
| Empathogen | 8.1 |
| Psychedelic | 9.33 |
| Dissociative | 8.48 |
| Cannabinoid | 7.42 |
| Deliriant | 9.4 |
| Depressant | 13.37 |
| Opioid | 13.96 |

### `decoding_eight_class.masked_f1_per_class`

| Item | Value |
|---|---|
| Stimulant | 0.2632 |
| Empathogen | 0.2159 |
| Psychedelic | 0.5338 |
| Dissociative | 0.356 |
| Cannabinoid | 0.2251 |
| Deliriant | 0.2986 |
| Depressant | 0.2402 |
| Opioid | 0.3311 |

## Difficulty-rule sensitivity of the cardiac contrast (supplement)

| Key | Value | Definition | Source |
|---|---|---|---|
| `rule_definitions` | see table below | The four grouping rules. | src/analysis/revision/difficulty_sensitivity.py |
| `n_per_group_by_rule` | see table below | Reports per group under each rule (topic population, Other included). Rules: mainline = difficult-dominant: any of five difficult tags = Difficult; otherwise any positive tag = Positive; A_psych = psychological tags only: reports whose only difficult tags are Health Problems / Overdose are dropped; Positive as mainline; B_nomixed = mixed excluded: reports with both a difficult and a positive tag dropped; C_both = A and B together. | results/revision/difficulty_sensitivity/summary.csv (src/analysis/revision/difficulty_sensitivity.py) |
| `n_difficult_removed_by_rule` | see table below | Reports removed relative to the mainline Difficult group. | results/revision/difficulty_sensitivity/reports_removed_by_rule.csv (row ALL) |
| `pooled_cardiac_d_by_rule` | see table below | Pooled (all classes incl. Other) Difficult-vs-Positive cardiac d. Cardiac domain share (Fig. 4 denominator), Difficult minus Positive, pooled-SD Cohen's d with normal-approximation 95% CI, Welch t-test; pooled family = ten domains (BH-FDR), per-class family = 80 class x domain cells (BH-FDR), each rule corrected separately. | results/revision/difficulty_sensitivity/summary.csv (src/analysis/revision/difficulty_sensitivity.py) |
| `pooled_cardiac_shift_pp_by_rule` | see table below | Mean cardiac share, Difficult minus Positive, percentage points. | results/revision/difficulty_sensitivity/summary.csv (src/analysis/revision/difficulty_sensitivity.py) |
| `cardiac_d_by_class_by_rule` | see table below | Per-class Difficult-vs-Positive cardiac d under each rule. Cardiac domain share (Fig. 4 denominator), Difficult minus Positive, pooled-SD Cohen's d with normal-approximation 95% CI, Welch t-test; pooled family = ten domains (BH-FDR), per-class family = 80 class x domain cells (BH-FDR), each rule corrected separately. | results/revision/difficulty_sensitivity/cardiac_d_by_class_and_rule.csv |
| `cardiac_q_by_class_by_rule` | see table below | BH-FDR q of the per-class cardiac contrast (80-cell family per rule). | results/revision/difficulty_sensitivity/cardiac_d_by_class_and_rule.csv |
| `n_classes_cardiac_d_positive_by_rule` | see table below | Analysed classes (of 8) with a positive cardiac d. | results/revision/difficulty_sensitivity/summary.csv (src/analysis/revision/difficulty_sensitivity.py) |
| `n_classes_cardiac_fdr_significant_by_rule` | see table below | Analysed classes whose cardiac contrast has q < 0.05. | results/revision/difficulty_sensitivity/summary.csv (src/analysis/revision/difficulty_sensitivity.py) |
| `cardiac_classes_not_significant_by_rule` | see table below | Classes whose cardiac contrast has q >= 0.05 under each rule. | results/revision/difficulty_sensitivity/cardiac_d_by_class_and_rule.csv |
| `class_cardiac_d_range_by_rule` | see table below | Smallest and largest per-class cardiac d. | results/revision/difficulty_sensitivity/summary.csv (src/analysis/revision/difficulty_sensitivity.py) |
| `n_cells_fdr_significant_by_rule` | see table below | Class x domain cells (of 80) with q < 0.05 under each rule. | results/revision/difficulty_sensitivity/summary.csv (src/analysis/revision/difficulty_sensitivity.py) |

### `difficulty_sensitivity.rule_definitions`

| Item | Value |
|---|---|
| mainline | difficult-dominant: any of five difficult tags = Difficult; otherwise any positive tag = Positive |
| A_psych | psychological tags only: reports whose only difficult tags are Health Problems / Overdose are dropped; Positive as mainline |
| B_nomixed | mixed excluded: reports with both a difficult and a positive tag dropped |
| C_both | A and B together |

### `difficulty_sensitivity.n_per_group_by_rule`

| Item | Value |
|---|---|
| mainline | Difficult: 7,863, Positive: 5,260 |
| A_psych | Difficult: 6,411, Positive: 5,260 |
| B_nomixed | Difficult: 7,108, Positive: 5,260 |
| C_both | Difficult: 5,767, Positive: 5,260 |

### `difficulty_sensitivity.n_difficult_removed_by_rule`

| Item | Value |
|---|---|
| A_psych | n: 1,452, pct_of_mainline_difficult: 18.47 |
| B_nomixed | n: 755, pct_of_mainline_difficult: 9.6 |
| C_both | n: 2,096, pct_of_mainline_difficult: 26.66 |

### `difficulty_sensitivity.pooled_cardiac_d_by_rule`

| Item | Value |
|---|---|
| mainline | d: 0.2891, ci: 0.254; 0.3242, q: 8.591e-67 |
| A_psych | d: 0.2729, ci: 0.2363; 0.3096, q: 1.522e-50 |
| B_nomixed | d: 0.3034, ci: 0.2675; 0.3392, q: 3.838e-68 |
| C_both | d: 0.2881, ci: 0.2505; 0.3256, q: 1.165e-51 |

### `difficulty_sensitivity.pooled_cardiac_shift_pp_by_rule`

| Item | Value |
|---|---|
| mainline | 5.652 |
| A_psych | 5.103 |
| B_nomixed | 5.952 |
| C_both | 5.396 |

### `difficulty_sensitivity.cardiac_d_by_class_by_rule`

| Item | Value |
|---|---|
| mainline | Psychedelic: 0.2018, Dissociative: 0.1893, Empathogen: 0.2363, Stimulant: 0.4582, Cannabinoid: 0.6016, Opioid: 0.2993, Depressant: 0.1576, Deliriant: 0.2585 |
| A_psych | Psychedelic: 0.1913, Dissociative: 0.1819, Empathogen: 0.2146, Stimulant: 0.445, Cannabinoid: 0.6011, Opioid: 0.281, Depressant: 0.188, Deliriant: 0.2522 |
| B_nomixed | Psychedelic: 0.2162, Dissociative: 0.1936, Empathogen: 0.2485, Stimulant: 0.465, Cannabinoid: 0.6321, Opioid: 0.3016, Depressant: 0.1448, Deliriant: 0.2597 |
| C_both | Psychedelic: 0.2014, Dissociative: 0.1883, Empathogen: 0.229, Stimulant: 0.4525, Cannabinoid: 0.634, Opioid: 0.272, Depressant: 0.1668, Deliriant: 0.2551 |

### `difficulty_sensitivity.cardiac_q_by_class_by_rule`

| Item | Value |
|---|---|
| mainline | Psychedelic: 7.221e-13, Dissociative: 0.001234, Empathogen: 0.008247, Stimulant: 7.721e-10, Cannabinoid: 2.252e-35, Opioid: 0.001053, Depressant: 0.06149, Deliriant: 0.006575 |
| A_psych | Psychedelic: 1.207e-10, Dissociative: 0.003908, Empathogen: 0.04774, Stimulant: 3.257e-06, Cannabinoid: 3.778e-30, Opioid: 0.01668, Depressant: 0.04262, Deliriant: 0.01241 |
| B_nomixed | Psychedelic: 4.553e-13, Dissociative: 0.001561, Empathogen: 0.006967, Stimulant: 9.14e-10, Cannabinoid: 1.528e-36, Opioid: 0.001339, Depressant: 0.0999, Deliriant: 0.006967 |
| C_both | Psychedelic: 2.138e-10, Dissociative: 0.00489, Empathogen: 0.04253, Stimulant: 2.958e-06, Cannabinoid: 3.91e-31, Opioid: 0.02212, Depressant: 0.08822, Deliriant: 0.01068 |

### `difficulty_sensitivity.n_classes_cardiac_d_positive_by_rule`

| Item | Value |
|---|---|
| mainline | 8 |
| A_psych | 8 |
| B_nomixed | 8 |
| C_both | 8 |

### `difficulty_sensitivity.n_classes_cardiac_fdr_significant_by_rule`

| Item | Value |
|---|---|
| mainline | 7 |
| A_psych | 8 |
| B_nomixed | 7 |
| C_both | 7 |

### `difficulty_sensitivity.cardiac_classes_not_significant_by_rule`

| Item | Value |
|---|---|
| mainline | Depressant |
| A_psych |  |
| B_nomixed | Depressant |
| C_both | Depressant |

### `difficulty_sensitivity.class_cardiac_d_range_by_rule`

| Item | Value |
|---|---|
| mainline | 0.1576; 0.6016 |
| A_psych | 0.1819; 0.6011 |
| B_nomixed | 0.1448; 0.6321 |
| C_both | 0.1668; 0.634 |

### `difficulty_sensitivity.n_cells_fdr_significant_by_rule`

| Item | Value |
|---|---|
| mainline | 26 |
| A_psych | 23 |
| B_nomixed | 27 |
| C_both | 22 |

## Report length, topic outliers and subacute content (supplement)

| Key | Value | Definition | Source |
|---|---|---|---|
| `method` | Negative binomial (NB2) regression of a report's interoceptive sentence count, exposure log(analysis-ready sentences), covariate centred log length, one dummy per class and no intercept, so each class coefficient is its rate at the grand-mean report length; 95% CI from the model. Analysis-ready reports in the eight classes. | How the length-adjusted rates are computed. | src/analysis/revision/length_outliers_subacute.py |
| `n_reports` | 33,442 | Reports in the length models. | results/revision/length_outliers_subacute/A2_length_coefficients.csv |
| `reference_length_sentences` | 55.62 | Grand-mean (arithmetic) report length, analysis-ready sentences, at which adjusted rates are set. | results/revision/length_outliers_subacute/A2_length_coefficients.csv |
| `nb_log_length_coefficient` | see table below | NB coefficient of centred log length on the log interoceptive rate. | results/revision/length_outliers_subacute/A2_length_coefficients.csv |
| `rate_multiplier_per_doubling` | 0.865 | Factor by which a report's expected interoceptive rate changes when its length doubles. | computed: 2 ** results/revision/length_outliers_subacute/A2_length_coefficients.csv NB log_len_c estimate |
| `raw_rate_pct_by_class` | see table below | Pooled interoceptive rate per class (percent; equals drug_class.pct_interoceptive_sentences_per_class). | results/revision/length_outliers_subacute/A2_adjusted_rates.csv (src/analysis/revision/length_outliers_subacute.py) |
| `adjusted_rate_pct_by_class` | see table below | Length-adjusted interoceptive rate per class (percent). Negative binomial (NB2) regression of a report's interoceptive sentence count, exposure log(analysis-ready sentences), covariate centred log length, one dummy per class and no intercept, so each class coefficient is its rate at the grand-mean report length; 95% CI from the model. Analysis-ready reports in the eight classes. | results/revision/length_outliers_subacute/A2_adjusted_rates.csv (src/analysis/revision/length_outliers_subacute.py) |
| `adjusted_rate_ci_pct_by_class` | see table below | 95% CI of adjusted_rate_pct_by_class. | results/revision/length_outliers_subacute/A2_adjusted_rates.csv (src/analysis/revision/length_outliers_subacute.py) |
| `rate_range_pct` | see table below | Lowest and highest class rate, raw and length-adjusted. | results/revision/length_outliers_subacute/A2_adjusted_rates.csv (src/analysis/revision/length_outliers_subacute.py) |
| `lowest_class` | see table below | Class with the lowest interoceptive rate, raw and adjusted. | results/revision/length_outliers_subacute/A2_adjusted_rates.csv (src/analysis/revision/length_outliers_subacute.py) |
| `rank_raw_vs_adjusted_spearman` | 0.929 | Spearman correlation of raw and adjusted class rates. | computed from results/revision/length_outliers_subacute/A2_adjusted_rates.csv (src/analysis/revision/length_outliers_subacute.py) |
| `domain_d_max_abs_change_length` | see table below | Largest absolute change in Fig. 3 class-vs-rest d over the 80 cells when centred log report length is added (OLS, HC3; same pooled SD). | results/revision/length_outliers_subacute/A4_domain_d_length_adjusted.csv |
| `domain_d_max_abs_change_length_headline` | 0.0072 | Largest absolute change in d among the 8 headline cells (column headline). | results/revision/length_outliers_subacute/A4_domain_d_length_adjusted.csv |
| `outlier_share_pct_by_class` | see table below | Share of a class's interoceptive sentences that BERTopic left as outliers (topic -1), percent, 95% CI clustered by report. | results/revision/length_outliers_subacute/B1_outlier_share_by_class.csv |
| `psychedelic_outlier_odds_ratio` | see table below | Odds of an interoceptive sentence being an outlier, Psychedelic vs the other seven classes pooled; logistic regression, SEs clustered by report. | results/revision/length_outliers_subacute/B3_psychedelic_outlier_odds.csv |
| `subacute_tagged_pct_by_class` | see table below | Percent of topic-population reports carrying at least one subacute tag. Subacute tags: Hangover / Days After, Retrospective / Summary, Post Trip Problems, Multi-Day Experience, Addiction & Habituation (Erowid editor tags). | results/revision/length_outliers_subacute/C1_subacute_tag_counts.csv |
| `fatigue_d_excluding_subacute` | see table below | Fatigue class-vs-rest d (Fig. 3 definition) with all topic-population reports and recomputed on reports without any subacute tag. Subacute tags: Hangover / Days After, Retrospective / Summary, Post Trip Problems, Multi-Day Experience, Addiction & Habituation (Erowid editor tags). | results/revision/length_outliers_subacute/C2_profiles_excluding_subacute.csv |
| `subacute_exclusion_d_correlation` | 0.982 | Pearson r of the 80 class-vs-rest d values, all reports vs untagged reports only. | computed from results/revision/length_outliers_subacute/C2_profiles_excluding_subacute.csv |
| `subacute_exclusion_sign_flips` | see table below | Among cells with mainline \|d\| >= 0.10, how many change sign when subacute-tagged reports are removed. | results/revision/length_outliers_subacute/C2_profiles_excluding_subacute.csv |
| `fatigue_tagged_vs_untagged` | see table below | Within class, mean fatigue share in subacute-tagged minus untagged reports (percentage points), Welch t-test. | results/revision/length_outliers_subacute/C3_fatigue_tagged_vs_untagged.csv |

**Notes**

- `psychedelic_outlier_odds_ratio` — No per-class outlier odds ratios were computed; per-class shares are in outlier_share_pct_by_class.

### `length_adjustment.nb_log_length_coefficient`

| Item | Value |
|---|---|
| est | -0.2091 |
| ci | -0.2213; -0.1969 |
| p | 4.403e-247 |

### `length_adjustment.raw_rate_pct_by_class`

| Item | Value |
|---|---|
| Psychedelic | 8.06 |
| Dissociative | 8.78 |
| Empathogen | 9.96 |
| Stimulant | 11.4 |
| Cannabinoid | 9.69 |
| Opioid | 14.75 |
| Depressant | 10.7 |
| Deliriant | 12.15 |

### `length_adjustment.adjusted_rate_pct_by_class`

| Item | Value |
|---|---|
| Psychedelic | 8.99 |
| Dissociative | 9.04 |
| Empathogen | 9.94 |
| Stimulant | 11.15 |
| Cannabinoid | 10.23 |
| Opioid | 13.87 |
| Depressant | 10.12 |
| Deliriant | 12.54 |

### `length_adjustment.adjusted_rate_ci_pct_by_class`

| Item | Value |
|---|---|
| Psychedelic | 8.87; 9.11 |
| Dissociative | 8.81; 9.28 |
| Empathogen | 9.58; 10.32 |
| Stimulant | 10.82; 11.48 |
| Cannabinoid | 9.93; 10.54 |
| Opioid | 13.42; 14.34 |
| Depressant | 9.81; 10.44 |
| Deliriant | 12.08; 13.02 |

### `length_adjustment.rate_range_pct`

| Item | Value |
|---|---|
| raw | 8.06; 14.75 |
| adjusted | 8.99; 13.87 |

### `length_adjustment.lowest_class`

| Item | Value |
|---|---|
| raw | Psychedelic |
| adjusted | Psychedelic |

### `length_adjustment.domain_d_max_abs_change_length`

| Item | Value |
|---|---|
| change | 0.0537 |
| cell | Depressant thermoregulatory |
| d_raw | -0.1447 |
| d_adjusted | -0.091 |

### `length_adjustment.outlier_share_pct_by_class`

| Item | Value |
|---|---|
| Psychedelic | pct: 46.28, ci: 45.89; 46.67 |
| Dissociative | pct: 46.71, ci: 45.94; 47.47 |
| Empathogen | pct: 46.79, ci: 45.72; 47.86 |
| Stimulant | pct: 42.15, ci: 41.24; 43.05 |
| Cannabinoid | pct: 44.58, ci: 43.71; 45.45 |
| Opioid | pct: 47.81, ci: 46.88; 48.74 |
| Depressant | pct: 47.7, ci: 46.76; 48.65 |
| Deliriant | pct: 43.5, ci: 42.49; 44.52 |

### `length_adjustment.psychedelic_outlier_odds_ratio`

| Item | Value |
|---|---|
| unadjusted | or: 1.03, ci: 1.0085; 1.052, p: 0.006035 |
| score_decile_adjusted | or: 1.0273, ci: 1.0057; 1.0492, p: 0.01277 |

### `length_adjustment.subacute_tagged_pct_by_class`

| Item | Value |
|---|---|
| Psychedelic | 13.76 |
| Dissociative | 19.76 |
| Empathogen | 32.58 |
| Stimulant | 49.76 |
| Cannabinoid | 24.36 |
| Opioid | 47.03 |
| Depressant | 37.44 |
| Deliriant | 32.93 |

### `length_adjustment.fatigue_d_excluding_subacute`

| Item | Value |
|---|---|
| Psychedelic | d_mainline: -0.0501, d_untagged: -0.0371, ci_untagged: -0.0655; -0.0086, n_mainline: 10,796, n_untagged: 9,310 |
| Dissociative | d_mainline: -0.144, d_untagged: -0.134, ci_untagged: -0.1758; -0.0922, n_mainline: 3,173, n_untagged: 2,546 |
| Empathogen | d_mainline: 0.1479, d_untagged: 0.1198, ci_untagged: 0.0545; 0.185, n_mainline: 1,409, n_untagged: 950 |
| Stimulant | d_mainline: 0.1519, d_untagged: 0.1379, ci_untagged: 0.0783; 0.1974, n_mainline: 2,295, n_untagged: 1,153 |
| Cannabinoid | d_mainline: -0.046, d_untagged: -0.0421, ci_untagged: -0.092; 0.0077, n_mainline: 2,245, n_untagged: 1,698 |
| Opioid | d_mainline: -0.0155, d_untagged: 0.02, ci_untagged: -0.0442; 0.0842, n_mainline: 1,854, n_untagged: 982 |
| Depressant | d_mainline: 0.0947, d_untagged: 0.1481, ci_untagged: 0.0927; 0.2035, n_mainline: 2,158, n_untagged: 1,350 |
| Deliriant | d_mainline: 0.0929, d_untagged: 0.0787, ci_untagged: 0.0151; 0.1424, n_mainline: 1,494, n_untagged: 1,002 |

### `length_adjustment.subacute_exclusion_sign_flips`

| Item | Value |
|---|---|
| n_cells_abs_d_ge_0_10 | 39 |
| n_sign_flips | 0 |

### `length_adjustment.fatigue_tagged_vs_untagged`

| Item | Value |
|---|---|
| Stimulant | diff_pp: 0.924, ci_pp: -0.754; 2.602, d: 0.0451, p: 0.2804, n_tagged: 1,142, n_untagged: 1,153 |
| Empathogen | diff_pp: 2.278, ci_pp: -0.104; 4.66, d: 0.113, p: 0.06127, n_tagged: 459, n_untagged: 950 |

## Route, social setting, publication year and gender (supplement)

| Key | Value | Definition | Source |
|---|---|---|---|
| `route_pct_by_class` | see table below | Percent of topic-population reports per route. Route = first listed dose method: oral; smoked/vaporized/inhaled; insufflated; injected; other/unknown. | results/revision/covariates/B1_route_by_class.csv (src/analysis/revision/covariates.py) |
| `respiratory_route_F` | 282.8 | Joint F (HC3) of the route terms in the respiratory model share ~ class + route + log length; the largest of the ten domains. | results/revision/covariates/B2_route_adjusted_class_profiles.csv (src/analysis/revision/covariates.py) |
| `respiratory_deviation_pp` | see table below | Respiratory class deviation (pp, Fig. 3 centring) before and after adjusting for route and log length. Route = first listed dose method: oral; smoked/vaporized/inhaled; insufflated; injected; other/unknown. | results/revision/covariates/B2_route_adjusted_class_profiles.csv (src/analysis/revision/covariates.py) |
| `cardiac_deviation_pp` | see table below | Cardiac class deviation (pp) before and after route + length adjustment. | results/revision/covariates/B2_route_adjusted_class_profiles.csv (src/analysis/revision/covariates.py) |
| `route_adjustment_headline_cells` | see table below | Headline cells (Fig. 3 \|d\| >= 0.10): how many are flagged (shift > 1 pp or sign change), change sign, and the largest shift outside respiratory and GI. | results/revision/covariates/B2_route_adjusted_class_profiles.csv (src/analysis/revision/covariates.py) |
| `cannabis_cardiac_d_by_route` | see table below | Cannabinoid reports in the mainline difficulty population; cardiac share (Fig. 4 denominator), Difficult minus Positive, pooled-SD d, Welch t-test. Route = first listed dose method: oral; smoked/vaporized/inhaled; insufflated; injected; other/unknown. | results/revision/covariates/B3_cannabis_cardiac_d_by_route.csv (src/analysis/revision/covariates.py) |
| `cannabis_cardiac_route_interaction` | see table below | OLS cardiac ~ difficult x smoked + log length (HC3), cannabinoid oral and smoked reports (n = 1,288): difficult x smoked interaction, percentage points. | results/revision/covariates/B3_cannabis_cardiac_route_x_difficulty_ols.csv (src/analysis/revision/covariates.py) |
| `cannabis_cardiac_d_by_publication_tertile` | see table below | Cannabinoid reports in the mainline difficulty population; cardiac share (Fig. 4 denominator), Difficult minus Positive, pooled-SD d, Welch t-test. Split by tertile of Erowid publication year. | results/revision/covariates/C_cannabis_cardiac_by_year_tertile.csv (src/analysis/revision/covariates.py) |
| `cannabis_cardiac_year_interaction` | see table below | OLS cardiac ~ difficult x publication year (decades, centred at 2010), cannabinoid reports (n = 1,345): interaction, percentage points per decade. | results/revision/covariates/C_cannabis_cardiac_difficult_x_year_ols.csv (src/analysis/revision/covariates.py) |
| `social_n_model` | 20,534 | Reports in the class-adjusted social-setting models. | results/revision/covariates/D_social_setting_adjusted.csv (src/analysis/revision/covariates.py) |
| `social_domains_significant_unadjusted` | somatosensory; pain; cardiac; respiratory; thermoregulatory; fatigue; vestibular; hunger_thirst | Domains significant in the unadjusted social-setting ANOVA (equals social_domains.domains_fdr_significant). | results/revision/covariates/D_social_setting_adjusted.csv (src/analysis/revision/covariates.py) |
| `social_domains_surviving_adjustment` | somatosensory; cardiac; respiratory; thermoregulatory; fatigue; vestibular | Of those, domains whose setting effect stays significant (robust joint F, BH-FDR over ten domains, q < 0.05) with drug class (nine incl. Other), route and log length as covariates. | results/revision/covariates/D_social_setting_adjusted.csv (src/analysis/revision/covariates.py) |
| `social_n_surviving` | see table below | Counts behind the two lists above. | results/revision/covariates/D_social_setting_adjusted.csv (src/analysis/revision/covariates.py) |
| `social_adjusted_q` | see table below | BH-FDR q of the adjusted setting effect per domain. | results/revision/covariates/D_social_setting_adjusted.csv (src/analysis/revision/covariates.py) |
| `gender_pct_female_of_stated` | 16.6 | Percent female among eight-class topic-population reports with a stated gender. | results/revision/covariates/A1_gender_by_class.csv (src/analysis/revision/covariates.py) |
| `gender_cardiac_difficulty_d` | see table below | Difficult-vs-Positive cardiac d by reporter gender (difficulty population, all nine classes). | results/revision/covariates/A3_cardiac_difficulty_by_gender_cells.csv (src/analysis/revision/covariates.py) |
| `gender_cardiac_difficulty_ols` | see table below | OLS cardiac ~ difficult x female + class + log length (HC3), n = 12,475: difficult effect per gender and the interaction, percentage points. | results/revision/covariates/A3_cardiac_gender_x_difficulty_ols.csv (src/analysis/revision/covariates.py) |
| `gender_domain_difference` | see table below | Female minus male mean domain share (pp), raw and adjusted for class and log length, BH-FDR over ten domains; the two domains with raw q < 0.05. | results/revision/covariates/A2_domain_by_gender.csv (src/analysis/revision/covariates.py) |

### `covariates.route_pct_by_class`

| Item | Value |
|---|---|
| Psychedelic | oral: 74.03, smoked_vaporized_inhaled: 12.21, insufflated: 5.44, injected: 0.84 |
| Dissociative | oral: 24.96, smoked_vaporized_inhaled: 55.03, insufflated: 11.16, injected: 3.03 |
| Empathogen | oral: 86.3, smoked_vaporized_inhaled: 3.9, insufflated: 4.26, injected: 0.64 |
| Stimulant | oral: 45.71, smoked_vaporized_inhaled: 11.02, insufflated: 29.93, injected: 3.7 |
| Cannabinoid | oral: 34.7, smoked_vaporized_inhaled: 60.13, insufflated: 1.65, injected: 0.09 |
| Opioid | oral: 59.33, smoked_vaporized_inhaled: 4.48, insufflated: 13.54, injected: 9.22 |
| Depressant | oral: 85.31, smoked_vaporized_inhaled: 3.61, insufflated: 4.03, injected: 1.02 |
| Deliriant | oral: 92.44, smoked_vaporized_inhaled: 4.02, insufflated: 0.4, injected: 0.33 |

### `covariates.respiratory_deviation_pp`

| Item | Value |
|---|---|
| Psychedelic | unadjusted: -0.381, route_adjusted: 1.015 |
| Dissociative | unadjusted: 5.01, route_adjusted: -0.538 |
| Empathogen | unadjusted: -3.956, route_adjusted: -1.189 |
| Stimulant | unadjusted: 2.65, route_adjusted: 1.155 |
| Cannabinoid | unadjusted: 2.815, route_adjusted: -2.177 |
| Opioid | unadjusted: -2.441, route_adjusted: -1.153 |
| Depressant | unadjusted: -3.111, route_adjusted: -0.358 |
| Deliriant | unadjusted: -4.934, route_adjusted: -1.627 |

### `covariates.cardiac_deviation_pp`

| Item | Value |
|---|---|
| Psychedelic | unadjusted: -1.055, route_adjusted: -0.98 |
| Dissociative | unadjusted: -1.939, route_adjusted: -2.251 |
| Empathogen | unadjusted: 0.158, route_adjusted: 0.441 |
| Stimulant | unadjusted: 6.936, route_adjusted: 6.804 |
| Cannabinoid | unadjusted: 5.776, route_adjusted: 5.323 |
| Opioid | unadjusted: -3.016, route_adjusted: -3.135 |
| Depressant | unadjusted: -1.861, route_adjusted: -1.321 |
| Deliriant | unadjusted: -1.309, route_adjusted: -1.206 |

### `covariates.route_adjustment_headline_cells`

| Item | Value |
|---|---|
| n_headline | 39 |
| n_flagged | 10 |
| n_sign_change | 2 |
| sign_change_cells | Dissociative respiratory; Cannabinoid respiratory |
| max_abs_shift_pp_outside_respiratory_gi | 1.026 |

### `covariates.cannabis_cardiac_d_by_route`

| Item | Value |
|---|---|
| oral | d: 0.5406, ci: 0.3375; 0.7438, p: 5.204e-12, n_difficult: 320, n_positive: 137 |
| smoked | d: 0.6364, ci: 0.4793; 0.7935, p: 5.019e-26, n_difficult: 611, n_positive: 220 |

### `covariates.cannabis_cardiac_route_interaction`

| Item | Value |
|---|---|
| est_pp | 4.671 |
| ci_pp | -0.093; 9.435 |
| p | 0.05464 |

### `covariates.cannabis_cardiac_d_by_publication_tertile`

| Item | Value |
|---|---|
| T1 | years: 2,000; 2,007, d: 0.7422, ci: 0.5344; 0.95, p: 6.241e-23, n_difficult: 332, n_positive: 131 |
| T2 | years: 2,008; 2,018, d: 0.6315, ci: 0.4057; 0.8574, p: 1.309e-15, n_difficult: 353, n_positive: 100 |
| T3 | years: 2,019; 2,026, d: 0.4054, ci: 0.206; 0.6048, p: 8.859e-06, n_difficult: 276, n_positive: 153 |

### `covariates.cannabis_cardiac_year_interaction`

| Item | Value |
|---|---|
| est_pp | -6.623 |
| ci_pp | -9.742; -3.505 |
| p | 3.143e-05 |

### `covariates.social_n_surviving`

| Item | Value |
|---|---|
| surviving | 6 |
| significant_unadjusted | 8 |

### `covariates.social_adjusted_q`

| Item | Value |
|---|---|
| gastrointestinal | 0.05883 |
| somatosensory | 0.03645 |
| pain | 0.2465 |
| cardiac | 0.02731 |
| respiratory | 0.01816 |
| thermoregulatory | 0.01816 |
| fatigue | 0.007795 |
| vestibular | 0.01816 |
| hunger_thirst | 0.1107 |
| urogenital | 0.1107 |

### `covariates.gender_cardiac_difficulty_d`

| Item | Value |
|---|---|
| male | d: 0.2771, ci: 0.2376; 0.3167, p: 6.928e-48, n_difficult: 5,878, n_positive: 4,288 |
| female | d: 0.349, ci: 0.2616; 0.4363, p: 5.379e-20, n_difficult: 1,548, n_positive: 761 |

### `covariates.gender_cardiac_difficulty_ols`

| Item | Value |
|---|---|
| difficult_effect_male | est_pp: 4.827, ci_pp: 4.109; 5.546, p: 1.331e-39 |
| difficult_effect_female | est_pp: 6.255, ci_pp: 4.74; 7.77, p: 5.839e-16 |
| interaction | est_pp: 1.428, ci_pp: -0.234; 3.09, p: 0.09226 |

### `covariates.gender_domain_difference`

| Item | Value |
|---|---|
| pain | raw_pp: 2.119, raw_q: 8.93e-07, class_adjusted_pp: 1.694, class_adjusted_q: 0.0002133 |
| cardiac | raw_pp: 1.202, raw_q: 0.000757, class_adjusted_pp: 0.556, class_adjusted_q: 0.2585 |

## Fig. 3a reference sensitivity (supplement)

| Key | Value | Definition | Source |
|---|---|---|---|
| `psychedelic_share_of_pooled_reference` | 0.42464 | Psychedelic reports as a share of the eight-class Fig. 3 population (0-1). | computed: results/revision/reference_profiles/deviations_pooled_pp.csv (src/analysis/revision/reference_profiles.py) n_reports |
| `reference_vectors_pct` | see table below | Reference domain shares (percent) under the two references. References: pooled = mean over all eight-class reports (Fig. 3a); unweighted = mean of the eight class means; leave_one_out = pooled mean of the other seven classes' reports. Shares use the Fig. 3 denominator. | results/revision/reference_profiles/reference_vectors.csv (src/analysis/revision/reference_profiles.py) |
| `deviation_pp_unweighted` | see table below | Class mean domain share minus the unweighted mean of class means (pp); compare fig3_fingerprints.deviation_pp (pooled reference). | results/revision/reference_profiles/deviations_unweighted_pp.csv (src/analysis/revision/reference_profiles.py) |
| `rms_deviation_pp_by_reference` | see table below | Root-mean-square of a class's ten deviations (pp) under each reference. References: pooled = mean over all eight-class reports (Fig. 3a); unweighted = mean of the eight class means; leave_one_out = pooled mean of the other seven classes' reports. Shares use the Fig. 3 denominator. | results/revision/reference_profiles/profile_magnitude.csv (src/analysis/revision/reference_profiles.py) |
| `max_abs_deviation_pp_by_reference` | see table below | Largest absolute deviation of a class (pp) under each reference. | results/revision/reference_profiles/profile_magnitude.csv (src/analysis/revision/reference_profiles.py) |
| `least_distinctive_class_by_reference` | see table below | Class with the smallest RMS deviation under each reference, and the runner-up. | results/revision/reference_profiles/profile_magnitude.csv (src/analysis/revision/reference_profiles.py) |
| `n_classes_same_top_domain_all_references` | 8 | Classes (of 8) whose largest positive deviation is the same domain under all three references. | results/revision/reference_profiles/rank_stability.csv (src/analysis/revision/reference_profiles.py) |
| `spearman_pooled_vs_unweighted_by_class` | see table below | Per class, Spearman rho of the ten deviations, pooled vs unweighted reference. | results/revision/reference_profiles/rank_stability.csv (src/analysis/revision/reference_profiles.py) |
| `n_sign_flips_ge_0_5pp` | 0 | Cells whose sign differs between the pooled and unweighted reference where either value is at least 0.5 pp. | results/revision/reference_profiles/sign_flips.csv (src/analysis/revision/reference_profiles.py) |
| `sign_flips_any_size` | cell: Psychedelic respiratory, pooled_pp: -0.381, unweighted_pp: 0.162; cell: Psychedelic hunger_thirst, pooled_pp: 0.043, unweighted_pp: -0.113; cell: Empathogen cardiac, pooled_pp: 0.158, unweighted_pp: -0.304; cell: Opioid thermoregulatory, pooled_pp: -0.265, unweighted_pp: 0.013 | All cells whose sign differs between the two references, with both values. | computed from results/revision/reference_profiles/deviations_pooled_pp.csv (src/analysis/revision/reference_profiles.py) and deviations_unweighted_pp.csv |
| `leave_one_out_factor_psychedelic` | 1.738 | Leave-one-out deviation = pooled deviation x this factor for Psychedelic (algebraic identity; the rank order within a class is unchanged). | computed: 1 / (1 - psychedelic_share_of_pooled_reference) |

### `reference_profiles.reference_vectors_pct`

| Item | Value |
|---|---|
| gastrointestinal | pooled: 8.6882, unweighted: 8.1685, pooled_minus_unweighted_pp: 0.5197 |
| somatosensory | pooled: 9.8861, unweighted: 9.454, pooled_minus_unweighted_pp: 0.4321 |
| pain | pooled: 9.7139, unweighted: 9.7225, pooled_minus_unweighted_pp: -0.0086 |
| cardiac | pooled: 5.9083, unweighted: 6.3696, pooled_minus_unweighted_pp: -0.4613 |
| respiratory | pooled: 7.5169, unweighted: 6.9735, pooled_minus_unweighted_pp: 0.5434 |
| thermoregulatory | pooled: 4.9354, unweighted: 4.6572, pooled_minus_unweighted_pp: 0.2782 |
| fatigue | pooled: 5.405, unweighted: 5.9051, pooled_minus_unweighted_pp: -0.5001 |
| vestibular | pooled: 3.6679, unweighted: 3.9162, pooled_minus_unweighted_pp: -0.2483 |
| hunger_thirst | pooled: 4.1181, unweighted: 4.2746, pooled_minus_unweighted_pp: -0.1565 |
| urogenital | pooled: 3.6115, unweighted: 3.5844, pooled_minus_unweighted_pp: 0.0271 |

### `reference_profiles.deviation_pp_unweighted`

| Item | Value |
|---|---|
| Psychedelic | gastrointestinal: 2.5585, somatosensory: 0.7676, pain: 0.2125, cardiac: -1.5167, respiratory: 0.1621, thermoregulatory: 0.9878, fatigue: -0.9785, vestibular: -1.1783, hunger_thirst: -0.1129, urogenital: 0.4202 |
| Dissociative | gastrointestinal: -4.5668, somatosensory: 3.5541, pain: -1.7182, cardiac: -2.4002, respiratory: 5.5539, thermoregulatory: 0.3693, fatigue: -2.592, vestibular: 3.4511, hunger_thirst: -2.803, urogenital: -0.8764 |
| Empathogen | gastrointestinal: -2.2254, somatosensory: -0.3796, pain: 3.3683, cardiac: -0.3037, respiratory: -3.4128, thermoregulatory: 3.1615, fatigue: 1.8207, vestibular: -0.7973, hunger_thirst: 1.3741, urogenital: 0.9847 |
| Stimulant | gastrointestinal: -3.1269, somatosensory: -1.7704, pain: 1.6436, cardiac: 6.4749, respiratory: 3.1934, thermoregulatory: -1.0057, fatigue: 1.794, vestibular: -2.5929, hunger_thirst: 2.7966, urogenital: -0.4155 |
| Cannabinoid | gastrointestinal: -0.8335, somatosensory: 0.7616, pain: -0.747, cardiac: 5.315, respiratory: 3.3588, thermoregulatory: -0.6776, fatigue: -1.1971, vestibular: 0.5593, hunger_thirst: -0.5098, urogenital: -0.7047 |
| Opioid | gastrointestinal: 2.571, somatosensory: -0.0044, pain: 0.5568, cardiac: -3.477, respiratory: -1.8972, thermoregulatory: 0.0131, fatigue: -0.7388, vestibular: -1.6573, hunger_thirst: -0.5388, urogenital: -0.8684 |
| Depressant | gastrointestinal: -1.3602, somatosensory: -1.9667, pain: 0.0281, cardiac: -2.322, respiratory: -2.5678, thermoregulatory: -1.7446, fatigue: 0.9392, vestibular: 1.5634, hunger_thirst: 0.3497, urogenital: -0.7395 |
| Deliriant | gastrointestinal: 6.9832, somatosensory: -0.9623, pain: -3.3442, cardiac: -1.7704, respiratory: -4.3904, thermoregulatory: -1.1038, fatigue: 0.9526, vestibular: 0.652, hunger_thirst: -0.5558, urogenital: 2.1995 |

### `reference_profiles.rms_deviation_pp_by_reference`

| Item | Value |
|---|---|
| Psychedelic | pooled: 0.856, unweighted: 1.141, leave_one_out: 1.488 |
| Dissociative | pooled: 3.054, unweighted: 3.169, leave_one_out: 3.49 |
| Empathogen | pooled: 2.292, unweighted: 2.121, leave_one_out: 2.427 |
| Stimulant | pooled: 3.12, unweighted: 2.944, leave_one_out: 3.429 |
| Cannabinoid | pooled: 2.156, unweighted: 2.105, leave_one_out: 2.365 |
| Opioid | pooled: 1.511, unweighted: 1.642, leave_one_out: 1.63 |
| Depressant | pooled: 1.809, unweighted: 1.573, leave_one_out: 1.977 |
| Deliriant | pooled: 3.01, unweighted: 3.016, leave_one_out: 3.198 |

### `reference_profiles.max_abs_deviation_pp_by_reference`

| Item | Value |
|---|---|
| Psychedelic | pooled: 2.039, unweighted: 2.558, leave_one_out: 3.543 |
| Dissociative | pooled: 5.086, unweighted: 5.554, leave_one_out: 5.812 |
| Empathogen | pooled: 3.956, unweighted: 3.413, leave_one_out: 4.188 |
| Stimulant | pooled: 6.936, unweighted: 6.475, leave_one_out: 7.624 |
| Cannabinoid | pooled: 5.776, unweighted: 5.315, leave_one_out: 6.336 |
| Opioid | pooled: 3.016, unweighted: 3.477, leave_one_out: 3.253 |
| Depressant | pooled: 3.111, unweighted: 2.568, leave_one_out: 3.4 |
| Deliriant | pooled: 6.464, unweighted: 6.983, leave_one_out: 6.867 |

### `reference_profiles.least_distinctive_class_by_reference`

| Item | Value |
|---|---|
| pooled | class: Psychedelic, rms_pp: 0.856, next_class: Opioid, next_rms_pp: 1.511 |
| unweighted | class: Psychedelic, rms_pp: 1.141, next_class: Depressant, next_rms_pp: 1.573 |
| leave_one_out | class: Psychedelic, rms_pp: 1.488, next_class: Opioid, next_rms_pp: 1.63 |

### `reference_profiles.spearman_pooled_vs_unweighted_by_class`

| Item | Value |
|---|---|
| Psychedelic | 0.976 |
| Dissociative | 0.988 |
| Empathogen | 0.988 |
| Stimulant | 0.988 |
| Cannabinoid | 0.83 |
| Opioid | 0.915 |
| Depressant | 0.927 |
| Deliriant | 0.952 |

## Domain-share denominator sensitivity (supplement)

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_reports_alternative` | see table below | Eight-class reports under the alternative denominator. Alternative denominator: a report's domain share = its sentences in that domain / its sentences in any of the ten interoceptive domains (shares sum to 1); reports with no domain sentence drop out. Mainline = / all topic-assigned sentences. | results/revision/denominator_sensitivity/n_per_class.csv (src/analysis/revision/denominator_sensitivity.py) |
| `pct_dropped_by_class` | see table below | Percent of each class's Fig. 3 reports dropped under the alternative (no domain sentence). | results/revision/denominator_sensitivity/n_per_class.csv (src/analysis/revision/denominator_sensitivity.py) |
| `fig3_deviation_correlation` | see table below | Agreement of the 80 Fig. 3a cells between denominators. | computed from results/revision/denominator_sensitivity/mainline_deviations_pp.csv (src/analysis/revision/denominator_sensitivity.py) and the alternative/_cohens_d files |
| `fig3_top_domain_by_class` | see table below | Per class, the domain with the largest positive deviation under each denominator. | computed from results/revision/denominator_sensitivity/mainline_deviations_pp.csv (src/analysis/revision/denominator_sensitivity.py), alternative_deviations_pp.csv |
| `fig3_n_classes_same_top_domain` | 6 | Classes (of 8) with the same top domain under both denominators. | computed from the entry above |
| `fig3_d_changes` | see table below | Fig. 3a cells (of 80) whose d changes sign or crosses the \|d\| = 0.10 annotation threshold between denominators. | results/revision/denominator_sensitivity/comparison.csv (src/analysis/revision/denominator_sensitivity.py) (fig3a_class_vs_pooled) |
| `alternative_cohens_d` | see table below | Fig. 3a class-vs-rest d under the alternative denominator. Alternative denominator: a report's domain share = its sentences in that domain / its sentences in any of the ten interoceptive domains (shares sum to 1); reports with no domain sentence drop out. Mainline = / all topic-assigned sentences. | results/revision/denominator_sensitivity/alternative_cohens_d.csv (src/analysis/revision/denominator_sensitivity.py) |
| `difficulty_pooled_alternative` | see table below | Pooled Difficult-minus-Positive shift (pp), d and BH-FDR q (ten domains) under the alternative denominator. | results/revision/denominator_sensitivity/alternative_difficulty_pooled.csv (src/analysis/revision/denominator_sensitivity.py) |
| `difficulty_pooled_rank_order_same` | True | Whether the ten pooled Difficult-minus-Positive shifts keep their rank order. | computed from mainline/alternative_difficulty_pooled.csv |
| `difficulty_pooled_significance_changes` | see table below | Pooled domains that become (gained) or stop being (lost) significant at q < 0.05 under the alternative. | computed from mainline/alternative_difficulty_pooled.csv |
| `difficulty_by_class_changes` | see table below | Fig. 4b class x domain cells (80): significant under each denominator, changes in significance or sign, and changes among the eight cardiac cells. | results/revision/denominator_sensitivity/comparison.csv (src/analysis/revision/denominator_sensitivity.py) (fig4b_difficult_vs_positive_by_class) |

**Notes**

- `difficulty_pooled_alternative` — n = 6,948 Difficult / 4,325 Positive reports.

### `denominator_sensitivity.n_reports_alternative`

| Item | Value |
|---|---|
| total | 21,134 |
| pct_dropped | 16.87 |
| by_class | Psychedelic: 9,148, Dissociative: 2,556, Empathogen: 1,190, Stimulant: 1,986, Cannabinoid: 1,922, Opioid: 1,469, Depressant: 1,615, Deliriant: 1,248 |

### `denominator_sensitivity.pct_dropped_by_class`

| Item | Value |
|---|---|
| Psychedelic | 15.26 |
| Dissociative | 19.45 |
| Empathogen | 15.54 |
| Stimulant | 13.46 |
| Cannabinoid | 14.39 |
| Opioid | 20.77 |
| Depressant | 25.16 |
| Deliriant | 16.47 |

### `denominator_sensitivity.fig3_deviation_correlation`

| Item | Value |
|---|---|
| pearson_deviation_pp | 0.97 |
| pearson_d | 0.973 |
| spearman_d | 0.966 |

### `denominator_sensitivity.fig3_top_domain_by_class`

| Item | Value |
|---|---|
| Psychedelic | mainline: gastrointestinal, alternative: gastrointestinal |
| Dissociative | mainline: respiratory, alternative: respiratory |
| Empathogen | mainline: pain, alternative: thermoregulatory |
| Stimulant | mainline: cardiac, alternative: cardiac |
| Cannabinoid | mainline: cardiac, alternative: cardiac |
| Opioid | mainline: gastrointestinal, alternative: gastrointestinal |
| Depressant | mainline: vestibular, alternative: fatigue |
| Deliriant | mainline: gastrointestinal, alternative: gastrointestinal |

### `denominator_sensitivity.fig3_d_changes`

| Item | Value |
|---|---|
| n_sign_flips | 6 |
| max_abs_d_among_flips | 0.0392 |
| n_annotation_changes | 11 |
| n_annotated_mainline | 39 |
| n_annotated_alternative | 42 |

### `denominator_sensitivity.alternative_cohens_d`

| Item | Value |
|---|---|
| Psychedelic | gastrointestinal: 0.2013, somatosensory: 0.0143, pain: 0.0007, cardiac: -0.1238, respiratory: -0.0472, thermoregulatory: 0.078, fatigue: -0.0614, vestibular: -0.1466, hunger_thirst: -0.0068, urogenital: 0.0412 |
| Dissociative | gastrointestinal: -0.3242, somatosensory: 0.2356, pain: -0.0662, cardiac: -0.1323, respiratory: 0.3666, thermoregulatory: 0.0095, fatigue: -0.1599, vestibular: 0.375, hunger_thirst: -0.2472, urogenital: -0.0755 |
| Empathogen | gastrointestinal: -0.1957, somatosensory: -0.0658, pain: 0.15, cardiac: 0.0042, respiratory: -0.2459, thermoregulatory: 0.2172, fatigue: 0.1354, vestibular: -0.0657, hunger_thirst: 0.1012, urogenital: 0.0654 |
| Stimulant | gastrointestinal: -0.2694, somatosensory: -0.1861, pain: 0.0153, cardiac: 0.4563, respiratory: 0.1172, thermoregulatory: -0.1248, fatigue: 0.1119, vestibular: -0.2206, hunger_thirst: 0.2035, urogenital: -0.0546 |
| Cannabinoid | gastrointestinal: -0.1302, somatosensory: -0.0339, pain: -0.0752, cardiac: 0.3505, respiratory: 0.1409, thermoregulatory: -0.097, fatigue: -0.0636, vestibular: 0.0512, hunger_thirst: -0.0533, urogenital: -0.085 |
| Opioid | gastrointestinal: 0.1836, somatosensory: 0.0177, pain: 0.1203, cardiac: -0.1973, respiratory: -0.1275, thermoregulatory: 0.0392, fatigue: 0.0087, vestibular: -0.0874, hunger_thirst: 0.021, urogenital: -0.0475 |
| Depressant | gastrointestinal: -0.0584, somatosensory: -0.0499, pain: 0.0705, cardiac: -0.093, respiratory: -0.1518, thermoregulatory: -0.1444, fatigue: 0.1768, vestibular: 0.2047, hunger_thirst: 0.1419, urogenital: -0.0168 |
| Deliriant | gastrointestinal: 0.3861, somatosensory: -0.0716, pain: -0.1613, cardiac: -0.07, respiratory: -0.3021, thermoregulatory: -0.0968, fatigue: 0.1364, vestibular: 0.1002, hunger_thirst: -0.0317, urogenital: 0.1867 |

### `denominator_sensitivity.difficulty_pooled_alternative`

| Item | Value |
|---|---|
| gastrointestinal | shift_pp: 3.044, d: 0.1113, q: 1.602e-08 |
| somatosensory | shift_pp: -5.358, d: -0.1983, q: 1.052e-21 |
| pain | shift_pp: 2.268, d: 0.0789, q: 6.979e-05 |
| cardiac | shift_pp: 7.114, d: 0.2829, q: 8.982e-54 |
| respiratory | shift_pp: -1.819, d: -0.0725, q: 0.0004097 |
| thermoregulatory | shift_pp: -1.391, d: -0.0666, q: 0.001188 |
| fatigue | shift_pp: -2.433, d: -0.1175, q: 1.643e-08 |
| vestibular | shift_pp: 0.304, d: 0.0166, q: 0.3945 |
| hunger_thirst | shift_pp: -2.348, d: -0.1288, q: 1.317e-09 |
| urogenital | shift_pp: 0.619, d: 0.0336, q: 0.09036 |

### `denominator_sensitivity.difficulty_pooled_significance_changes`

| Item | Value |
|---|---|
| gained | respiratory; thermoregulatory |
| lost | urogenital; vestibular |

### `denominator_sensitivity.difficulty_by_class_changes`

| Item | Value |
|---|---|
| n_sig_mainline | 26 |
| n_sig_alternative | 28 |
| n_significance_changes | 10 |
| n_sign_flips | 8 |
| n_cardiac_significance_changes | 0 |

## Non-drug reference reports (supplement)

| Key | Value | Definition | Source |
|---|---|---|---|
| `n_reports` | 624 | Non-drug reports (dreams, meditation, breathing and the other NONDRUG_KEYS) with at least 5 sentences. | results/revision/nondrug_reference/interoceptive_rate_nondrug_vs_classes.csv (src/analysis/revision/nondrug_reference.py) |
| `n_sentences` | 32,808 | Their analysis-ready sentences. | results/revision/nondrug_reference/interoceptive_rate_nondrug_vs_classes.csv (src/analysis/revision/nondrug_reference.py) |
| `n_interoceptive` | 3,083 | Their interoceptive sentences (classifier, threshold 0.75). | results/revision/nondrug_reference/interoceptive_rate_nondrug_vs_classes.csv (src/analysis/revision/nondrug_reference.py) |
| `n_reports_with_interoceptive` | 498 | Non-drug reports with at least one interoceptive sentence. | results/revision/nondrug_reference/nondrug_counts_by_key.csv |
| `pooled_rate_pct` | 9.4 | Non-drug interoceptive rate: interoceptive / all sentences, percent (the drug_class.pct_interoceptive_sentences_per_class definition). | results/revision/nondrug_reference/interoceptive_rate_nondrug_vs_classes.csv (src/analysis/revision/nondrug_reference.py) |
| `mean_report_rate_pct` | see table below | Mean of per-report interoceptive rates, percent, normal 95% CI. | results/revision/nondrug_reference/interoceptive_rate_nondrug_vs_classes.csv (src/analysis/revision/nondrug_reference.py) |
| `classes_below_nondrug` | Psychedelic; Dissociative | Analysed classes whose pooled rate is below the non-drug rate. | results/revision/nondrug_reference/interoceptive_rate_nondrug_vs_classes.csv (src/analysis/revision/nondrug_reference.py) |
| `n_classes_above_nondrug` | 6 | Analysed classes (of 8) whose pooled rate is above the non-drug rate. | results/revision/nondrug_reference/interoceptive_rate_nondrug_vs_classes.csv (src/analysis/revision/nondrug_reference.py) |
| `topic_assignment_possible` | False | Whether the saved BERTopic models can assign new sentences to topics as in the mainline (no: saved without the fitted UMAP and HDBSCAN); so no non-drug domain profile. | results/revision/nondrug_reference/feasibility.json |
| `centroid_rule_diagnostic` | see table below | Nearest-topic-centroid rule applied to the 202,031 mainline interoceptive sentences and compared with their HDBSCAN topics (shares 0-1; deviations = class minus pooled, 80 cells). | results/revision/nondrug_reference/feasibility.json |

### `nondrug_reference.mean_report_rate_pct`

| Item | Value |
|---|---|
| est | 10.32 |
| ci | 9.5; 11.13 |

### `nondrug_reference.centroid_rule_diagnostic`

| Item | Value |
|---|---|
| outlier_rate_hdbscan | 0.4599 |
| outlier_rate_centroid | 0.0096 |
| domain_agreement_on_hdbscan_assigned | 0.89471 |
| deviation_corr | 0.9152 |
| deviation_sign_agreement_all80 | 0.9125 |
| deviation_sign_agreement_abs_ge_1pp | 1 |
| n_cells_abs_ge_1pp | 47 |

## Cardiac appraisal: Cannabinoid contrasts within Positive and Difficult reports

| Key | Value | Definition | Source |
|---|---|---|---|
| `positive_cannabinoid_vs_stimulant` | see table below | Cardiac sentences from Positive-tagged reports (mainline difficult-dominant rule): threatening share, Cannabinoid vs Stimulant. Two-sided Fisher exact test (sentences independent; odds ratio = sample odds ratio) and logistic regression threat ~ Cannabinoid indicator with SEs clustered by report (Wald 95% CI, p). | results/revision/cardiac_subcoding/positive_contrast.csv (src/analysis/revision/cardiac_positive_contrast.py) |
| `positive_cannabinoid_vs_other_analysed_classes` | see table below | Cardiac sentences from Positive-tagged reports (mainline difficult-dominant rule): threatening share, Cannabinoid vs the other seven analysed classes pooled (Stimulant, Empathogen, Psychedelic, Dissociative, Deliriant, Depressant, Opioid). Two-sided Fisher exact test (sentences independent; odds ratio = sample odds ratio) and logistic regression threat ~ Cannabinoid indicator with SEs clustered by report (Wald 95% CI, p). | results/revision/cardiac_subcoding/positive_contrast.csv (src/analysis/revision/cardiac_positive_contrast.py) |
| `difficult_cannabinoid_vs_stimulant` | see table below | Cardiac sentences from Difficult-tagged reports (mainline difficult-dominant rule): threatening share, Cannabinoid vs Stimulant. Two-sided Fisher exact test (sentences independent; odds ratio = sample odds ratio) and logistic regression threat ~ Cannabinoid indicator with SEs clustered by report (Wald 95% CI, p). | results/revision/cardiac_subcoding/positive_contrast.csv (src/analysis/revision/cardiac_positive_contrast.py) |
| `difficult_cannabinoid_vs_other_analysed_classes` | see table below | Cardiac sentences from Difficult-tagged reports (mainline difficult-dominant rule): threatening share, Cannabinoid vs the other seven analysed classes pooled (Stimulant, Empathogen, Psychedelic, Dissociative, Deliriant, Depressant, Opioid). Two-sided Fisher exact test (sentences independent; odds ratio = sample odds ratio) and logistic regression threat ~ Cannabinoid indicator with SEs clustered by report (Wald 95% CI, p). | results/revision/cardiac_subcoding/positive_contrast.csv (src/analysis/revision/cardiac_positive_contrast.py) |
| `class_x_direction_interaction_key` | cardiac.appraisal_logit_block_interaction | Pointer: the class x direction interaction Wald test for the appraisal logit is already recorded as cardiac.appraisal_logit_block_interaction. | this registry |

### `cardiac_contrasts.positive_cannabinoid_vs_stimulant`

| Item | Value |
|---|---|
| n_threatening_cannabinoid | 14 |
| n_cannabinoid | 44 |
| n_reports_cannabinoid | 38 |
| share_cannabinoid | 0.31818 |
| n_threatening_comparison | 15 |
| n_comparison | 98 |
| n_reports_comparison | 69 |
| share_comparison | 0.15306 |
| fisher_odds_ratio | 2.5822 |
| fisher_p | 0.04101 |
| logit_odds_ratio | 2.5822 |
| logit_ci | 1.1019; 6.0511 |
| logit_p_cluster | 0.02901 |
| n_report_clusters | 107 |

### `cardiac_contrasts.positive_cannabinoid_vs_other_analysed_classes`

| Item | Value |
|---|---|
| n_threatening_cannabinoid | 14 |
| n_cannabinoid | 44 |
| n_reports_cannabinoid | 38 |
| share_cannabinoid | 0.31818 |
| n_threatening_comparison | 145 |
| n_comparison | 650 |
| n_reports_comparison | 473 |
| share_comparison | 0.22308 |
| fisher_odds_ratio | 1.6253 |
| fisher_p | 0.1925 |
| logit_odds_ratio | 1.6253 |
| logit_ci | 0.8119; 3.2535 |
| logit_p_cluster | 0.1702 |
| n_report_clusters | 511 |

### `cardiac_contrasts.difficult_cannabinoid_vs_stimulant`

| Item | Value |
|---|---|
| n_threatening_cannabinoid | 537 |
| n_cannabinoid | 927 |
| n_reports_cannabinoid | 388 |
| share_cannabinoid | 0.57929 |
| n_threatening_comparison | 283 |
| n_comparison | 475 |
| n_reports_comparison | 192 |
| share_comparison | 0.59579 |
| fisher_odds_ratio | 0.9342 |
| fisher_p | 0.5672 |
| logit_odds_ratio | 0.9342 |
| logit_ci | 0.7209; 1.2106 |
| logit_p_cluster | 0.6066 |
| n_report_clusters | 580 |

### `cardiac_contrasts.difficult_cannabinoid_vs_other_analysed_classes`

| Item | Value |
|---|---|
| n_threatening_cannabinoid | 537 |
| n_cannabinoid | 927 |
| n_reports_cannabinoid | 388 |
| share_cannabinoid | 0.57929 |
| n_threatening_comparison | 1,255 |
| n_comparison | 2,174 |
| n_reports_comparison | 1,192 |
| share_comparison | 0.57728 |
| fisher_odds_ratio | 1.0083 |
| fisher_p | 0.9367 |
| logit_odds_ratio | 1.0083 |
| logit_ci | 0.8477; 1.1993 |
| logit_p_cluster | 0.9258 |
| n_report_clusters | 1,580 |
