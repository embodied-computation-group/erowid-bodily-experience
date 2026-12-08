# Data release (text-free)

Derived, text-free measures for the 40,409 Erowid Experience Vault reports analysed in
*Large language models map bodily experience across psychoactive drugs* (Francesco Bavato, Francesca Fardo, Ashley Tyrer, Natasha L. Mason, Johannes G. Ramaekers, Micah G. Allen). Licence: CC BY 4.0 (see `LICENSE` in this folder).

**No report text is included.** The reports are first-person accounts by Erowid contributors,
published by Erowid Center at <https://erowid.org/experiences/>. Obtain the text from Erowid.
Please credit Erowid Center and the Experience Vault contributors in any use of these data.

## Rejoining to the reports

Every table is keyed by `exp_id`, Erowid's report identifier. The report page is

    https://erowid.org/experiences/exp.php?ID=<exp_id>

Sentence-level rows are keyed by (`exp_id`, `sentence_id`). `sentence_id` is the 0-based
position of the sentence within its report after splitting the report body with NLTK's punkt
sentence tokenizer (`src/pipeline/reports_to_sentences.py`, which also documents the text
cleaning applied before splitting). Re-splitting a report with that script reproduces the
sentence order; a different copy of a report (edited later on Erowid, or extracted
differently) can shift the numbering, so check `n_sentences` in `reports.parquet` against your
own split before joining sentence-level values.

## Files

| File | Rows | Contents |
|---|---:|---|
| `reports.parquet` | 40,409 | one row per report: class, tags, publication year, counts, exclusions, groups, domain shares, LLM dimension ratings |
| `sentences.parquet` | 2,099,215 | one row per sentence: classifier score and label, topic, domain, exclusions |
| `reports_sample.csv` | 1,000 | first 1,000 rows of reports.parquet (sorted by exp_id) |
| `sentences_sample.csv` | 960 | every sentence row of the first 20 reports of `reports.parquet` (960 rows, sorted by `exp_id` and `sentence_id`) |
| `cardiac_codes.parquet` | 8,068 | LLM direction and appraisal codes for cardiac-domain sentences |
| `human_validation.parquet` | 1,350 | human validation sample: two raters, adjudicated label, LLM label, classifier score |
| `human_validation.csv` | 1,350 | the same as CSV |

Parquet files are zstd-compressed (read with pandas/pyarrow). The CSV samples are for a quick
look without parquet tools (list columns joined with "; "): `reports_sample.csv` holds the first
1,000 rows of `reports.parquet` (sorted by `exp_id`), and `sentences_sample.csv` holds every sentence row of the first 20 reports of `reports.parquet` (960 rows, sorted by `exp_id` and `sentence_id`).

## `reports.parquet`: one row per report

| Column | Type | Meaning |
|---|---|---|
| `exp_id` | string | Erowid report identifier |
| `drug_key` | string | Erowid substance key of the report (its primary substance) |
| `drug_class` | string | report-level drug class: one of the eight analysed classes (Psychedelic, Dissociative, Empathogen, Stimulant, Cannabinoid, Opioid, Depressant, Deliriant), `Other`, or `Excluded` |
| `class_rule` | string | which rule set the class: `map` (class from the substance-to-class map, absent key gives Other); `nondrug` (non-drug reports such as dreams and meditation: class Other, and `exclude_nondrug` is true); `excluded_key` (Pharmaceuticals and Inhalants vaults: Excluded); `harmala_cosubstance_kept` (harmala or B. caapi report naming a qualifying psychedelic co-substance: Psychedelic); `harmala_excluded` (harmala or B. caapi without one: Excluded); `manual_excluded` (removed by hand: Excluded). Rules and the map: `src/pipeline/pipeline_config.py` (`classify_reports`, `DRUG_CLASS_MAP`) |
| `class_excluded` | bool | `drug_class == "Excluded"`; these reports enter no class analysis |
| `categories` | list of string | Erowid category tags of the report (e.g. "Glowing Experiences", "Small Group (2-9)") |
| `pub_year` | int | year the report was published on Erowid |
| `n_sentences` | int | sentences in the report |
| `n_interoceptive` | int | sentences with classifier score >= 0.75 |
| `exclude_nondrug` | bool | report excluded from the topic model as a non-drug report |
| `exclude_few_sentences` | bool | report excluded from the topic model for having too few sentences |
| `n_topic_model_sentences` | int | interoceptive sentences that entered the topic model |
| `n_topic_assigned` | int | of those, sentences assigned to a topic (not an outlier); the denominator of the domain shares |
| `in_topic_population` | bool | `n_topic_assigned > 0` and class not Excluded: the population of every domain-level analysis and figure |
| `difficulty_group` | string | `Difficult`, `Positive` or empty, from the categories by the mainline rule: Difficult if any of Difficult Experiences, Bad Trips, Train Wrecks & Trip Disasters, Health Problems, Overdose; else Positive if any of Glowing Experiences, Mystical Experiences, Health Benefits (ties go to Difficult) |
| `social_group` | string | `Alone`, `Small Group`, `Large/Public` or empty: first match among Alone; Small Group (2-9); Large Group (10+), Festival / Lg. Crowd, Rave / Dance Event, Club / Bar, Large Party, Group Ceremony |
| `share_<domain>` | float | share of the report's topic-assigned sentences in each of the ten domains (cardiac, respiratory, gastrointestinal, thermoregulatory, vestibular, pain, fatigue, hunger_thirst, urogenital, somatosensory). The denominator includes topics reduced to non-interoceptive content, as in the paper. Empty when `n_topic_assigned` is 0. `share_cardiac` is the cardiac share used as the exposure in the mediation analysis |
| `share_interoceptive_domains` | float | sum of the ten domain shares |
| `masked_<dimension>`, `unmasked_<dimension>` | int | LLM (gpt-4.1-mini) ratings of the whole report on seven experiential dimensions: euphoria, ego_dissolution_pleasant, perceptual_alteration, sedation, anxiety and paranoia_loss_of_control rated 0 (absent) to 4 (a dominant feature of the experience), and valence rated -2 (very negative) to 2 (very positive). `masked_` ratings (used in the paper) were made on the report text with every sentence scoring at least 0.75 on the interoceptive classifier replaced by "[...]"; `unmasked_` ratings used the full text. Ratings exist for the 29,727 reports with topic-assigned sentences before the final exclusion step (Excluded reports are dropped at analysis); empty otherwise. Design: `src/analysis/revision/paid_runs/stage_dimensions.py`, `prompts.py`. LLM-only, not validated by human raters |

Group sizes in the paper are counted within `in_topic_population`. Author age, gender, body
weight, dose amounts, titles and all free text are deliberately not included.

## `sentences.parquet`: one row per sentence (2,099,215 rows)

| Column | Type | Meaning |
|---|---|---|
| `exp_id`, `sentence_id` | string, int | sentence key (see above) |
| `interoceptive_prob` | float | classifier probability that the sentence describes interoceptive experience |
| `is_interoceptive` | bool | `interoceptive_prob >= 0.75` (the operating threshold) |
| `exclude_nondrug`, `exclude_few_sentences` | bool | report-level exclusions, repeated per sentence |
| `in_topic_model` | bool | interoceptive sentence that entered the topic model (interoceptive and not excluded) |
| `topic` | int | topic id after LLM-guided reduction; -1 is the BERTopic outlier topic; empty if not in the topic model |
| `domain` | string | one of the ten domains, `non_interoceptive` (topic reduced to non-bodily content), `outlier` (topic -1), or empty if not in the topic model |

Topic keywords and the topic-to-domain reduction are in
`results/topic_analysis/pos-repr/llm_reduced/` (`topic_summary.csv`, `reduction_config.json`).

## `cardiac_codes.parquet`: LLM subcoding of cardiac sentences

One row per cardiac-domain sentence (8,068). `direction` (increased, decreased, irregular,
unspecified), `appraisal` (threatening, neutral, positive, as coded), `not_cardiac` (the coder
judged the sentence not to be about the heart), `parse_status`; `drug_class` is the
report-level class, `staged_drug_class` the class at staging time, `topic` the topic id.
Prompt and design: `src/analysis/revision/paid_runs/prompts.py`, `stage_cardiac.py`.

## `human_validation.parquet` / `.csv`: human ratings of 1,350 sentences

| Column | Meaning |
|---|---|
| `item_id` | item number in the rating order |
| `exp_id`, `sentence_id` | sentence key |
| `drug_class` | report-level class at sampling |
| `score_stratum`, `split`, `weight` | sampling stratum (by classifier score), whether the item was in the classifier's training or held-out split of the 20,000 labelled sentences, and the inverse-probability weight for corpus-level estimates (`make_sample.py`) |
| `llm_label` | gpt-4.1-mini label (1 interoceptive, 0 not) |
| `interoceptive_prob` | classifier score |
| `rater_a_decision`, `rater_b_decision` | independent decisions of two trained raters: `1`, `0`, or `U` (unsure) |
| `rater_a_body_boundary`, `rater_b_body_boundary` | rater flag for body-boundary cases (codebook: `src/analysis/revision/human_validation/codebook.md`) |
| `human_label` | adjudicated label (agreement, or adjudication of disagreements) |
| `body_boundary_final` | adjudicated body-boundary flag |
| `adjudication_source` | `consensus` or adjudicated |

Rater identities are replaced by A and B; free-text notes and timestamps are not included.

## How these files were made

`src/release/data_release.py` assembles every table from the outputs of the released
pipeline, keyed by `exp_id` (and `sentence_id`); no table carries report text. Before
writing, it checks the tables against the registered numbers (`registry/numbers.json`: class,
difficulty and social group sizes, corpus counts) and against the figure code (domain shares).

- `reports.parquet`: `drug_key`, publication year and Erowid category tags from the report
  metadata (`data/reports.parquet`); `drug_class` and `class_rule` from
  `src/pipeline/build_report_classes.py` (`data/processed/report_classes.parquet`); sentence
  counts, interoceptive counts and exclusion flags from `src/pipeline/classify.py`
  (`classified_sentences.parquet`); topic-model counts and domain shares from
  `src/analysis/topic_analysis.py` and `src/analysis/topic_reduce_llm.py`
  (`sentences_with_topics.parquet`); difficulty and social groups from the category tags by the
  rules in `src/core/style.py`; the dimension ratings from the rating run
  (`src/analysis/revision/paid_runs/`, `src/analysis/revision/dimension_ratings_full.py`).
- `sentences.parquet`: classifier score, label and exclusion flags from
  `src/pipeline/classify.py`; topic and domain from `src/analysis/topic_analysis.py` and
  `src/analysis/topic_reduce_llm.py`.
- `cardiac_codes.parquet`: `src/analysis/revision/paid_runs/stage_cardiac.py`,
  `parse_results.py` and `src/analysis/revision/cardiac_subcoding_export.py`.
- `human_validation.parquet` / `.csv`: the sample from
  `src/analysis/revision/human_validation/make_sample.py`, the two raters' decisions from the
  rating tool (`build_rater_tool.py`), and the adjudicated labels completed from the template
  that `merge_ratings.py` writes.
- The CSV samples are cut from `reports.parquet` and `sentences.parquet`.
