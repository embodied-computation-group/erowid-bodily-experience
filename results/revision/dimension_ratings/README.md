# Experiential dimension ratings: experiential ratings run, full-run analysis

These are report-level ratings of seven experiential dimensions, made by gpt-4.1-mini (temperature 0, single call, OpenAI Batch). They cover all 29,727 topic-population reports (`coverage.csv`), each rated twice: masked (interoceptive sentences at classifier score 0.75 or above replaced by `[...]`) and unmasked. For the design see `src/analysis/revision/paid_runs/stage_dimensions.py`. The ratings are **LLM-only and exploratory**. No human has rated them, so the only validity evidence is internal: known-groups contrasts against Erowid tags, the masked-vs-unmasked shift, the inter-dimension structure, and agreement with the pilot rerun. Every analysis drops the 687 reports whose current class is Excluded (`summary.json`: `n_reports_excluded_class`), leaving 29,040 reports rated in both versions (`paired_reports`).

## Command

```bash
.venv/Scripts/python.exe src/analysis/revision/dimension_ratings_full.py
```

It uses seed 42 and 2,000 bootstrap resamples (`SEED`, `N_BOOT` in the script) and makes no network calls.

## Inputs (no report text is read into any output)

- `data/processed/paid_run_staging/dimensions/full_single_tok/{masked,unmasked}_tok0{1,2,3}_output.jsonl`: the six Batch output shards. They are parsed with `src/analysis/revision/paid_runs/parse_results.py::parse_files("dimensions", ...)`, unchanged. Model outputs contain only integer codes.
- `data/processed/paid_run_staging/dimensions/manifest.parquet`: exp_id, staged drug class, difficulty tag (mainline rule), validity-tag flags, sentence counts. The script replaces the staged class with the current report-level class (`apply_report_classes`) and drops Excluded reports; among the 29,040 analysed reports the difficulty tag gives Difficult 7,863 and Positive 5,260 (`cardiac_beyond_anxiety_fit.csv`).
- `data/processed/paid_run_staging/dimensions/parsed.parquet`: the 2,000-report single-call masked pilot (2026-10-09).
- `results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet`: only `exp_id`, `topic` and `intero_domain` are read.

The script also writes one gitignored staging file, `full_single_tok/parsed_full_long.parquet`: the parser output for all six shards in long format. To confirm the pilot rerun used identical requests, it hashes the request files (`pilot_single_masked_part01.jsonl`, `full_single_tok/masked_tok0N.jsonl`). The hashes are not kept, and no text is written anywhere.

## Definitions

- Domain share, primary (`intero_sentences`): a report's topic-assigned sentences in a domain, divided by its topic-assigned sentences in any of the 10 interoceptive domains. Reports with none (5,024; `summary.json`: `reports_zero_intero_domain_sentences`) are left out, which leaves n = 24,016.
- Domain share, mainline (`all_topic_sentences`): the same count divided by all of the report's topic-assigned sentences, non-interoceptive topics included. This is the denominator of the cardiac-difficulty analysis (Fig. 4), n = 29,040 (`summary.json`: `reports_with_topics`).
- Adjusted correlation: the ranks of the share and of the rating are each residualised on drug-class dummies and log sentence count, then correlated (Pearson on the residuals).
- Known groups: pooled-SD Cohen's d, reports carrying the tag against all others. The 95% CI comes from a stratified bootstrap.
- Shift: masked minus unmasked for the same report; d_z = mean difference / SD of the differences.
- PCA: eigen-decomposition of the masked Spearman matrix. Signs are oriented so that PC1 = distress (anxiety +), PC2 = depth (perception +) and PC3 = sedation (+). Class scores are z-scored ratings projected onto the eigenvectors and scaled to unit variance.
- Cardiac logistic: outcome Difficult (1) vs Positive (0), with untagged reports dropped. Predictors are z-scored, so odds ratios are per SD. Standard errors are HC1. Class fixed effects use Psychedelic as the reference.

## Files

| File | Content |
|---|---|
| `parse_qc_by_shard.csv` | Per shard: output lines, requests parsed, unique exp_ids, counts by parse status (ok, api_error, invalid_json, missing_key, extra_key, bad_value = out of range), out-of-range values among ok rows, finish_reason != stop, token totals |
| `coverage.csv` | Per version: manifest reports, returned, ok, missing, not in manifest |
| `ratings_full_wide.parquet` | One row per (exp_id, version M/U): seven ratings, parse_status, shard. Codes only, text-free |
| `distributions.csv` | Count and share at each rating level, per dimension and version |
| `descriptives.csv` | Mean, SD, median, floor and ceiling share per dimension and version |
| `known_groups_d.csv` | Tag x dimension x version: group sizes and means, d, 95% bootstrap CI |
| `pilot_vs_full_known_groups.csv` | Masked d recomputed from the pilot's reports outside the Excluded class beside the full-run d and its CI |
| `pilot_rerun_agreement.csv` | The 2,000 pilot reports were sent again with byte-identical requests (messages, model, temperature, max_tokens and response_format all match by hash; count in `summary.json`); agreement between the pilot and the full-run ratings of the 1,960 of them outside the Excluded class: QWK, exact agreement, Spearman |
| `masked_vs_unmasked_shift.csv` | Paired shift per dimension, pooled ("All") and per class: means, mean difference with 95% CI, d_z, share identical, one-sample t p with BH q (70 tests), Spearman and QWK between versions |
| `corr_spearman_{masked,unmasked}.csv`, `corr_pearson_{masked,unmasked}.csv` | 7 x 7 inter-dimension correlations |
| `pca_eigen_masked.csv`, `pca_loadings_masked.csv`, `pca_class_scores_masked.csv` | PCA of the masked ratings: eigenvalues, loadings on three components, class mean / SEM / n of the component scores |
| `class_profiles.csv` | Class x dimension x version: n, mean, t-based 95% CI, deviation from the grand mean |
| `domain_x_dimension_spearman.csv` | Domain x dimension Spearman rho (raw and adjusted), p, BH q over the 70 cells (separately for raw and adjusted). Masked, both denominators; unmasked, primary denominator only, for comparison |
| `cardiac_beyond_anxiety_logit.csv` | Odds ratios per SD with 95% CI and p for cardiac, anxiety and paranoia in five models (m1 cardiac; m2 + anxiety; m3 + class FE; m4 cardiac + anxiety + paranoia; m5 + class FE), for both denominators |
| `cardiac_beyond_anxiety_fit.csv` | Per model: n, n difficult / positive, McFadden pseudo-R2, AIC, and the raw SDs needed to convert ORs back to raw units |
| `summary.json` | Duplicate check, coverage, share of reports with all seven ratings identical in M and U, anxiety-paranoia r (full and pilot), domain-share exclusions, pilot rerun identity rate |
| `page_data.json` | The data embedded in the "Experience Ratings" artifact page |
| `fig_known_groups.{png,pdf}` | d with CI per tag and dimension, masked vs unmasked |
| `fig_masked_unmasked_shift.{png,pdf}` | Pooled masked-minus-unmasked mean shift with CI |
| `fig_class_profiles.{png,pdf}` | Class mean minus grand mean, masked |
| `fig_domain_x_dimension.{png,pdf}` | Domain share x masked rating rho, primary denominator; "ns" marks q >= 0.05 |

## Caveats

- The difficulty tag shares Erowid tags with the known-groups tags: Bad Trips is a Difficult tag and Mystical Experiences is a Positive tag. The large anxiety odds ratio in the cardiac model is therefore partly built in. The quantity of interest is the cardiac term after adjustment.
- Masking removes sentences at score 0.75 or above. Domain shares come only from topic-assigned sentences (outlier topic -1 excluded). The masked rater saw none of the sentences behind the domain shares, but it did see the low-score bodily language that the classifier missed.
- Temperature 0 is not deterministic: on byte-identical requests, 53% of reports got the same seven ratings in the pilot and the full run (`summary.json`).
