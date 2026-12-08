# Mediation: cardiac content -> anxiety -> Difficult

Decomposes the link between cardiac content and a Difficult (vs Positive) Erowid tag into a part that runs through the report's rated anxiety and a direct remainder, adjusting for drug class.

## Run (from the repo root)

```bash
.venv/Scripts/python.exe src/analysis/mediation/prep_data.py   # -> data/processed/mediation/model_data.csv
Rscript src/analysis/mediation/mediation.R                    # -> results/mediation/
```

`mediation.R --draws 50 --out <dir>` makes a quick timing run elsewhere. The full run (1,000 draws for each of seven models) takes about 5 minutes on 8 snow workers (4.8 min on 2026-12-03). No network calls, no API calls.

Requirements: R 4.5.1 with lavaan 0.7.3 and jsonlite in the user library (recorded in the header of `requirements.lock.txt`). Python steps use the project venv.

## Inputs (no report text is read into the output)

- `results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet`: `exp_id`, `topic`, `intero_domain`, `categories`. Gives the population (reports with at least one non-outlier topic sentence), the cardiac share and the difficulty tag.
- `data/processed/report_classes.parquet` via `apply_report_classes`: report-level drug class; Excluded reports are dropped there.
- `results/revision/dimension_ratings/ratings_full_wide.parquet`: masked ratings (version `M`) of anxiety and paranoia/loss of control, 0 to 4.
- `data/processed/paid_run_staging/dimensions/manifest.parquet`: only used to check that its `difficulty` column agrees with the mainline rule (it does, report by report).
- `registry/numbers.json`: the mainline group Ns (`difficulty.n_per_group_mainline`), asserted before Other is dropped.

## Variables and sample

- Unit: one report tagged Difficult or Positive under the mainline difficult-dominant rule (`DIFFICULTY_CATS`, ties toward Difficult, as in Fig. 4), class not Excluded and not Other, with a masked rating. Other (1,170 tagged reports) is dropped here; the exploratory version kept it as a ninth class dummy.
- Exposure `cardiac`: fraction of the report's topic-assigned sentences in the cardiac domain (the Fig. 4 denominator).
- Mediator `anxiety` (primary) or `paranoia` (check): masked LLM rating.
- Outcome `difficult`: 1 Difficult, 0 Positive.
- `cardiac`, `anxiety`, `paranoia` are z-scored once on the analysed sample; every model, including the subgroup ones, uses these units.
- Drug class: dummies, reference Psychedelic, on mediator and outcome; cardiac is regressed on class, with the Cannabinoid path labelled `dCan`, so `can_via_cardiac = dCan * total` and `can_via_cardiac_anxiety = dCan * a * b` are defined.

## Models

| # | Output | Model |
|---|---|---|
| 1 | `model1_primary_anxiety_probit.csv` | primary: anxiety only, probit, class-adjusted |
| 2 | `model2_paranoia_probit.csv` | paranoia as the single mediator |
| 3 | `model3_parallel_probit.csv` | anxiety and paranoia in parallel, residual covariance (exploratory model A) |
| 4 | `model4_linear_probability.csv` | model 1 as a linear probability model (ML); effects in probability units |
| 5 | `model5_cannabinoid_only.csv` | model 1 on Cannabinoid reports only, no class terms |
| 6 | `model6_groups_*.csv` | Cannabinoid vs Stimulant multigroup, anxiety only, all paths free; group-specific a, b, c, indirect, total, proportion and their differences; scaled chi-square test of equal a, b, c |
| 7 | `model7_direction_forward_vs_reverse.csv` | reverse model (anxiety -> cardiac -> Difficult, class-adjusted) beside model 1 |

Probit models declare `difficult` ordered. lavaan 0.7 refuses `estimator = "WLSMV"` together with `se = "bootstrap"`, so the bootstrapped fits use `estimator = "DWLS"`, whose point estimates are the WLSMV estimates (the script asserts this for models 1, 3, 6 and 7); WLSMV fits give the fit statistics, the summary text and the group test. Parameterization is lavaan's default (delta): probit coefficients are on the latent-response scale with unit variance conditional on the exogenous covariates, so they are not the coefficients of an ordinary probit regression (residual variance 1) and are not comparable in size to model 4.

Inference for every model: nonparametric bootstrap, 1,000 draws, percentile 95% CIs, `iseed = 42`, `parallel = "snow"` with a fixed 8 workers (the draws depend on the worker count; the script fixes it so reruns reproduce). The `se` column is the bootstrap SD and `pvalue` the corresponding z test; use the percentile CIs. Each CSV records the number of successful draws (`n_boot`).

## Outputs

`results/mediation/`: one tidy CSV per model (`label, est, se, ci.lower, ci.upper, pvalue, ci_type, model, n, lhs, op, rhs, group, n_boot`), `summary.json` (primary quantities with CIs, key check quantities, versions, run times) and `model_primary_summary.txt` (lavaan summary of the WLSMV fit plus the bootstrap CIs).

## Limits

- All single-group models are saturated (df = 0): fit cannot test them, and the reverse model (7) fits exactly as well as the forward one. The direction cardiac -> anxiety -> Difficult is assumed from the hypothesised causal graph, not shown by the data. The estimates are a decomposition under that graph, not causal effects.
- Cross-sectional text: exposure, mediator and outcome come from the same report.
- Ratings are LLM-only (gpt-4.1-mini, masked text) and have not been validated by human raters.
- Cardiac sentences may mix felt sensation with fear idiom ("my heart sank").
- The group comparison (6) compares probit paths across groups whose latent-response scale is set within each group; differences in b and c can partly reflect different residual variance.
