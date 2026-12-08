# Large language models map bodily experience across psychoactive drugs

Francesco Bavato, Francesca Fardo, Ashley Tyrer, Natasha L. Mason, Johannes G. Ramaekers, Micah G. Allen

## Abstract

Psychoactive drugs exert widespread physiological effects across body organs, yet how they shape subjective bodily experience remains poorly characterized. Here, we used large language models to map bodily experience across 40,409 first-person drug reports. A human-validated classifier identified interoceptive bodily content in 9.8% of 2.1 million sentences, organized into 95 topics across ten domains. Drug classes exhibited distinct interoceptive profiles that enabled above-chance classification. Cardiac experiences showed the most consistent association with difficult experiences across all eight drug classes, with the largest effect size for cannabinoids (Cohen’s d = 0.60). Anxiety, rated with interoceptive sentences masked, accounted for 61% of this association. Threatening appraisals of cardiac sensations were twice as frequent in cannabinoid as in stimulant reports. These findings highlight the relationship between bodily sensations and their affective appraisal to subjective drug effects and demonstrate the utility of language-model-based analyses for psychoactive drug research.

## Main figures

### Figure 1. Identifying interoceptive descriptions in drug experience reports

![Figure 1](figures/fig1_excerpt.png)

a, Analysis pipeline. A language model labeled a sample of 20,000 sentences for interoceptive content. A logistic regression classifier trained on the labels and sentence embeddings was applied to the corpus; topic modeling and language-model-assisted curation grouped the selected sentences by sensation and bodily domain. b, Reports in each of the eight analyzed drug classes (33,679 of the 40,409 reports), with the three most frequent substances of each class. Reports labeled Other (5,807) and the 923 reports excluded from class analyses are not shown. c, Precision–recall curve against language-model labels in the held-out sample (n = 4,000 sentences; 411 labeled interoceptive). Markers indicate thresholds of 0.50 and 0.75; at 0.75, precision was 0.730, recall 0.696 and F1 0.712. d, Interoceptive sentence rates under the primary pipeline (gpt-4.1-mini labels, Qwen3-Embedding-4B) and local pipeline (Qwen3.5-27B labels, Qwen3-Embedding-8B). Dashed line, identity. Class-rate Spearman ρ = 0.976; sentence-classification κ = 0.809. e, Ten consecutive sentences from a cannabis report, chosen by the authors as representative. Bars show classifier scores, with the 0.75 threshold marked by a dotted line. Sentences above threshold are tinted and their bars colored by domain; bars below threshold are light gray. Scores are not calibrated probabilities.

### Figure 2. Interoceptive descriptions form 95 topics across ten bodily domains

![Figure 2](figures/fig2_terms.png)

a, Two-dimensional UMAP projection of the 202,031 sentences entering topic modeling. Sentences in interoceptive topics (73,977) are colored by domain; sentences in non-interoceptive topics (35,140) and clustering outliers (92,914) are gray. Domain labels lie near local density peaks; axes are arbitrary UMAP coordinates. b, Domain-specific projections and characteristic vocabulary. Term size and lightness indicate c-TF-IDF weight, weighted by topic size. Subtitles give topic and sentence counts. c, Sentence counts by domain, with bars subdivided by topic. d, Topic curation. Of 224 original topics, 150 were assigned to bodily domains and merged within domains to yield 95 interoceptive topics; 74 non-interoceptive topics were excluded from domain shares. Ribbon widths represent topic counts.

### Figure 3. Drug classes have distinct bodily profiles that enable above-chance drug-class prediction

![Figure 3](figures/fig3.png)

a, Class differences in domain shares. Each report’s domain count is divided by all its topic-assigned sentences, including non-interoceptive topics. Cells show class means minus the pooled mean across eight classes, in percentage points. Values are annotated where the class-versus-rest absolute Cohen’s d is at least 0.10. The population comprises 25,424 reports with at least one topic assignment; per-class counts appear beside the rows. b, The same deviations on a common radial scale; the key glyph (top left) names the ten domains. The dashed ring marks the pooled mean; colored wedges extend outward for positive deviations and gray wedges inward for negative deviations. c, Drug-class decoding of 21,134 reports in the eight classes. Points show mean macro-F1 across five stratified training folds for the best estimator of each feature set; bars show the standard deviation. The dashed line is the stratified-chance baseline (0.124). Score summaries and topic shares together reached macro-F1 0.302 ± 0.007, 2.4 times chance. Topic and domain shares use interoceptive topics only; score summaries describe the classifier scores of all sentences in a report. d, Row-normalized confusion matrix of the selected decoder on the held-out test set (n = 4,227 reports); the outlined diagonal gives recall. Cells of 0.10 or more are annotated.

### Figure 4. Cardiac descriptions are associated with difficult experiences across drug classes, with anxiety statistically accounting for a substantial proportion of this association

![Figure 4](figures/fig4.png)

a, Mean domain shares in reports tagged Difficult (n = 7,863) or Positive (n = 5,260), including reports labeled Other. Domain shares use all topic-assigned sentences as the denominator, including non-interoceptive topics. Reports carrying both tag types are assigned to Difficult. Points show means and whiskers 95% confidence intervals. Domains are ordered by the between-group difference; the cardiac domain share rises from 4.3% to 9.9%. b, Difficult-minus-positive Cohen’s d within each of eight drug classes. Row labels give group counts (D, difficult; P, positive). Asterisks indicate two-sided Welch t-tests after Benjamini–Hochberg correction across 80 cells (, q < 0.05; , q < 0.01; , q < 0.001). Cardiac effects are positive in all classes (d = 0.16–0.60), with seven meeting the corrected threshold. c, Mediation of the cardiac–difficulty association by anxiety in 11,953 reports from the eight classes. Exposure, the report’s cardiac domain share; mediator, anxiety rated by gpt-4.1-mini with interoceptive sentences masked; outcome, the Difficult tag (probit). Cardiac domain share and anxiety are standardized; mediator and outcome are adjusted for drug class. Path a is in standard deviations of anxiety; b and are probit coefficients on the latent-response scale, not changes in probability. Brackets give 95% bootstrap percentile intervals (1,000 samples). The model is saturated, and the reverse ordering of cardiac domain share and anxiety fits equally well; the decomposition assumes the order shown. d, The model in c fitted separately to stimulant (n = 761) and cannabinoid (n = 1,345) reports. Left, group estimates; right, cannabinoid minus stimulant; bottom, proportion mediated. All difference intervals include zero; a joint test rejects equal a, b and (χ²(3) = 9.58, P = 0.023).

### Figure 5. Direction and appraisal of cardiac sensations across drug classes

![Figure 5](figures/fig5_cardiac.png)

a, Coding scheme. Each sentence in a cardiac topic was coded by gpt-4.1-mini, with its neighboring sentences as context, for direction (increased, decreased, irregular or unspecified), appraisal (threatening, neutral or positive) and whether it described no bodily heart sensation. The input shown is an illustrative example written for the figure, not a corpus sentence; the hexagon marks the language-model step, as in Fig. 1a. Of 8,068 sentences, 7,334 cardiac sentences from 4,320 reports remained after exclusions (Methods). b, Composition by direction and appraisal: increased 59.7%, unspecified 27.2%, decreased 8.4%, irregular 4.7%; threatening 40.7%, neutral 53.4%, positive 5.9%. c, Share of each class’s cardiac sentences describing an increased rate (hollow markers) and appraised as threatening (filled markers), with Wilson 95% confidence intervals; the dashed line marks the pooled threatening share. Adjusting for direction, threatening appraisal differs by class (logistic regression with report-clustered standard errors; relative to psychedelics, cannabinoid odds ratio 1.69, 95% CI 1.43–1.99; stimulant 0.83, 0.70–0.99). d, Threatening share in reports tagged positive (P) and difficult (D), by class and pooled (22.0% versus 56.8%). Fisher’s exact tests with Benjamini–Hochberg correction across the five classes with at least 30 sentences per group; all five reach q < 0.05. Deliriant, depressant and opioid classes are drawn faded and were not tested. Tests treat sentences as independent.

---

## About this repository

Code and text-free data for:

> Francesco Bavato, Francesca Fardo, Ashley Tyrer, Natasha L. Mason, Johannes G. Ramaekers, Micah G. Allen. *Large language models map bodily experience across psychoactive drugs*. Manuscript submitted for publication.

We analyse 40,409 reports from the [Erowid Experience Vaults](https://erowid.org/experiences/)
(2,099,215 sentences) to identify descriptions of interoceptive experience, the felt state of
the body, and relate them to pharmacology. Sentences are labelled as interoceptive or not by a
large language model on a 20,000-sentence sample; a logistic-regression classifier on sentence
embeddings extends the labels to the corpus; topic modelling with LLM-guided reduction groups
interoceptive sentences into ten bodily domains; drug classes, difficult experiences and cardiac
content are then compared at the report level.

Every number in the paper is in [`registry/numbers.json`](registry/numbers.json) (readable
version: [`registry/numbers.md`](registry/numbers.md)), each with its source file and
definition, computed by `src/analysis/compute_manuscript_numbers.py`.

## Contents

```
src/core/            figure style (palettes, orders, labels), preprocessing, labelling prompt
src/pipeline/        configuration (paths, drug-class taxonomy, threshold) and pipeline steps 1-4
src/analysis/        topic modelling, LLM topic reduction, decoding, robustness, numbers registry,
                     Supplementary Tables
src/analysis/mediation/   cardiac -> anxiety -> difficult mediation (Python prep + R/lavaan)
src/analysis/revision/    sensitivity analyses, LLM rating runs, human validation
src/visualization/   results figures; manuscript/ holds the main and supplementary figure scripts
src/release/         assembles the text-free data tables in data/release/
registry/            numbers registry: every number in the paper (numbers.json, numbers.md)
figures/             main and supplementary figures (PDF, PNG) and the CSV tables behind them
results/             text-free analysis outputs (tables, figures, model summaries)
results/supplementary_tables/   Supplementary Tables 1-6 (markdown), rendered from the registry
docs/pipeline/       methods documentation for each pipeline step
data/release/        text-free data release (see data/release/README.md)
data/processed/report_classes.parquet   report-level drug class, read by all class analyses
```

## The Erowid corpus is not redistributed

This repository contains **no report text**. The reports are first-person accounts written by
Erowid contributors and published by Erowid Center; they are available at
<https://erowid.org/experiences/>. Every table in `data/release/` is keyed by Erowid's report
identifier (`exp_id`), so the derived measures can be joined to reports you obtain yourself
(see [`data/release/README.md`](data/release/README.md)).

To rerun the pipeline from the start you need your own copy of the corpus as
`data/reports.parquet`: one row per report with at least the columns `exp_id`, `drug_key`,
`substance`, `text`, `categories`, `published`, `year`, `gender`, `dose_substances_unique` and the
other report fields listed in `docs/pipeline/corpus_description.md`. The corpus used here was
collected from the public Experience Vaults in January 2026.

Figure 1 is included as an image only (`figures/fig1_excerpt.png`); panel e quotes ten
sentences of one report. Its PDF and Supplementary Figure 1 (example sentences per domain) are
not included. Render them locally from your own corpus copy with
`src/visualization/manuscript/fig1_measure.py --with-excerpt` and `--supplementary`;
`figures/fig1.pdf` is Figure 1 without panel e.

## Environment

- Python 3.10.11, packages pinned in [`requirements.lock.txt`](requirements.lock.txt).
- The PyTorch wheels are CUDA 12.8 builds from the PyTorch index; llama-cpp-python (needed only
  for the local robustness labeller, `src/pipeline/label_local.py`) was installed from a local
  CUDA wheel and is commented out in the lockfile; the spaCy model `en_core_web_sm` is installed
  from its release URL (in the lockfile).
- R 4.5.1 with lavaan 0.7.3 and jsonlite, for `src/analysis/mediation/mediation.R`.
- GPU: the embeddings were computed on one NVIDIA RTX 3090 (24 GB).
- An OpenAI API key (`OPENAI_API_KEY` in a local `.env`, never committed) is needed only for the
  API labelling, topic-reduction and rating steps.

```bash
python -m venv .venv                       # Python 3.10.11
.venv/Scripts/python.exe -m pip install -r requirements.lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128
```

(On Linux or macOS the interpreter is `.venv/bin/python`.) Run every script from the
repository root.

## Run order

Steps 2, 3, 5 and 6 cost GPU hours or API credit and are not bit-identical on rerun (hosted
models); the outputs they produced are summarised in `results/` and `data/release/`.

```bash
PY=.venv/Scripts/python.exe

# Pipeline
$PY src/pipeline/reports_to_sentences.py          # 1. sentences (NLTK punkt)
$PY src/pipeline/build_report_classes.py          #    report-level drug class (text-free table)
$PY src/pipeline/embed_local.py                   # 2. Qwen3-Embedding-4B embeddings (GPU, ~1 h)
$PY src/pipeline/label_sample.py run              # 3. gpt-4.1-mini labels, 20,000-sentence sample
$PY src/pipeline/classify.py                      # 4. logistic-regression classifier, threshold 0.75
$PY src/analysis/topic_analysis.py                # 5. BERTopic on interoceptive sentences
$PY src/analysis/topic_reduce_llm.py              # 6. LLM-guided reduction to ten domains
$PY src/analysis/intero_decoding.py               # 7. 13-group decoder (Supplementary Fig. 2)
$PY src/analysis/pipeline_comparison.py           # 8. API vs local pipeline robustness

# Robustness variant (run before step 8)
$PY src/pipeline/embed_local.py --model Qwen/Qwen3-Embedding-8B --dtype fp16
$PY src/pipeline/label_local.py                   # Qwen3.5-27B via llama.cpp
$PY src/pipeline/classify.py --variant qwen35

# LLM rating runs (Batch API): cardiac sentence subcoding and report dimension ratings
$PY src/analysis/revision/paid_runs/stage_cardiac.py
$PY src/analysis/revision/paid_runs/stage_dimensions.py
$PY src/analysis/revision/paid_runs/send_batch.py      # see its --help; guarded, costs credit
$PY src/analysis/revision/paid_runs/parse_results.py
$PY src/analysis/revision/cardiac_subcoding_export.py
$PY src/analysis/revision/dimension_ratings_full.py

# Human validation (sample, rater tool, merge, summaries)
$PY src/analysis/revision/human_validation/make_sample.py
$PY src/analysis/revision/human_validation/build_rater_tool.py
$PY src/analysis/revision/human_validation/merge_ratings.py
$PY src/analysis/revision/human_validation/validation_summary.py

# Eight-class decoder of Fig. 3c-d and the substance-name-masking control
$PY src/analysis/revision/decoding_variants.py

# Sensitivity analyses (each asserts the mainline values it varies)
$PY src/analysis/revision/substance_table.py
$PY src/analysis/revision/difficulty_sensitivity.py
$PY src/analysis/revision/reference_profiles.py
$PY src/analysis/revision/denominator_sensitivity.py
$PY src/analysis/revision/length_outliers_subacute.py
$PY src/analysis/revision/covariates.py
$PY src/analysis/revision/nondrug_reference.py
$PY src/analysis/revision/cardiac_appraisal4_sensitivity.py
$PY src/analysis/revision/cardiac_positive_contrast.py

# Mediation
$PY src/analysis/mediation/prep_data.py
Rscript src/analysis/mediation/mediation.R

# Text-free data tables in data/release/ (after the steps above)
$PY src/release/data_release.py

# Results figures, main figures and supplementary figures (written to figures/)
$PY src/visualization/domain_overview_figures.py
$PY src/visualization/intero_comparison_figures.py
$PY src/visualization/difficulty_domain_deepdive.py
$PY src/visualization/topic_reduction_deepdive.py
$PY src/visualization/topic_figures.py
$PY src/visualization/dataset_overview.py
$PY src/visualization/manuscript/fig1_measure.py   # add --with-excerpt for panel e (needs the corpus)
$PY src/visualization/manuscript/fig2_landscape.py --tiles terms
$PY src/visualization/manuscript/fig3_fingerprints.py
$PY src/visualization/manuscript/fig4_distress.py
$PY src/visualization/manuscript/fig5_cardiac.py
$PY src/visualization/manuscript/sfig_decoding_fine.py
$PY src/visualization/manuscript/sfig_social_setting.py
$PY src/visualization/manuscript/palette_sheet.py

# Numbers registry and Supplementary Tables
$PY src/analysis/compute_manuscript_numbers.py           # rebuild registry/numbers.json and numbers.md
$PY src/analysis/compute_manuscript_numbers.py --check   # verify the stored registry against the data
$PY src/analysis/supplementary_tables.py                 # Supplementary Tables 1-6 from the registry
```

Methods for each step are documented in [`docs/pipeline/`](docs/pipeline/), and
`src/analysis/mediation/README.md` and the READMEs under `results/revision/` describe the
mediation and sensitivity analyses.

## Data and licences

- Code: MIT licence ([`LICENSE`](LICENSE)).
- Derived data in `data/release/`: CC BY 4.0 ([`data/release/LICENSE`](data/release/LICENSE)).
  The derived measures were computed from reports published by Erowid Center
  (<https://erowid.org/>); please credit Erowid and its contributors when you use them. The
  report text itself remains with its authors and Erowid and is not part of this release.

## Citation

Francesco Bavato, Francesca Fardo, Ashley Tyrer, Natasha L. Mason, Johannes G. Ramaekers, Micah G. Allen. Large language models map bodily experience across psychoactive drugs. (2026).
