# Report length, topic outliers and subacute content

Sensitivity analyses of report length, outlier rate by class and acute versus
subacute content.

## Command

```bash
.venv/Scripts/python.exe src/analysis/revision/length_outliers_subacute.py
```

Inputs (read only): `data/processed/classified_sentences.parquet` (analysis-ready rows, both
exclusion flags false), `results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet`,
`registry/numbers.json` and `figures/fig3_deviations_pp.csv` / `fig3_cohens_d.csv`
(reproduction checks and mainline values). Nothing upstream was rerun. No sentence text, titles or
quotes are written to any output.

The script stops unless: the nine class rates equal `drug_class.pct_interoceptive_sentences_per_class`
to two decimals; the topic-population Ns equal `drug_class.reports_per_class_topic_population`
(25,424 eight-class reports); and the unadjusted deviations and class-vs-rest d
equal the fig3 CSVs to 1e-4. All three checks pass.

## A. Report length

**Answer: length dilutes the rate but does not create the class differences.** Doubling a
report's length multiplies its expected interoceptive rate by 0.87.
Adjusting every class to the grand-mean length narrows the class range from
8.06-14.75% (6.69 pp) to 8.99-13.87%
(4.88 pp). Psychedelic remains the lowest class (raw 8.06%, adjusted
8.99%, CI not overlapping any other class: no) and is the lowest class in
2 of 5 length-matched quintiles. The top three classes keep their order (raw
Opioid, Deliriant, Stimulant; adjusted Opioid, Deliriant, Stimulant). The middle classes converge: ranks 4-7 after adjustment are Cannabinoid 10.23% (raw rank 6), Depressant 10.12% (raw rank 4), Empathogen 9.94% (raw rank 5), Dissociative 9.04% (raw rank 7), a spread of 1.19 pp.
The domain effects do not depend on length: across all 80 class x domain cells the largest
change in class-versus-rest d after adding log length is 0.054
(Depressant thermoregulatory, -0.145 to -0.091), and every headline cell moves by less than 0.008.

### A1. Length and rate per class

Analysis-ready reports. Rate = interoceptive / all sentences pooled within class (the numbers.json
definition); 95% CI clustered by report.

| drug_class | n_reports | mean_sentences_per_report | median_sentences_per_report | mean_intero_sentences_per_report | rate_pct | mainline_rate_pct |
|---|---|---|---|---|---|---|
| Stimulant | 3061 | 45.1 | 34 | 5.15 | 11.40 | 11.40 |
| Empathogen | 1958 | 50.1 | 38 | 4.99 | 9.96 | 9.96 |
| Psychedelic | 13764 | 68.8 | 54 | 5.55 | 8.06 | 8.06 |
| Dissociative | 4206 | 52.8 | 42 | 4.63 | 8.78 | 8.78 |
| Cannabinoid | 3010 | 53.2 | 41 | 5.16 | 9.69 | 9.69 |
| Deliriant | 1797 | 50.1 | 39 | 6.09 | 12.15 | 12.15 |
| Depressant | 3230 | 35.1 | 26 | 3.76 | 10.70 | 10.70 |
| Opioid | 2416 | 37.5 | 29 | 5.54 | 14.75 | 14.75 |


### A2. Rates adjusted to the grand-mean length

Eight classes, 33,442 reports. Negative binomial (NB2) of the interoceptive sentence count
with log(sentence count) as exposure, centred log length as a covariate and one dummy per class
(no intercept), so each class coefficient is that class's rate at the grand-mean report length
(55.6 sentences). A Poisson model with robust SEs gives near-identical rates
(`A2_adjusted_rates.csv`). The OLS model regresses each report's own rate on log length plus class
(HC3 SEs); it weights reports equally, so its levels are the per-report mean rate rather than the
pooled rate.

- Length term (NB): -0.209 on the log rate per unit log length (95% CI -0.221
  to -0.197): doubling a report's length multiplies its expected rate by
  0.865.
- Length term (OLS): -2.04 pp per unit log length (95% CI -2.20
  to -1.89).
- Rank correlation of raw and NB-adjusted class rates: Spearman rho = 0.929.

| drug_class | raw % (95% CI) | NB adjusted % (95% CI) | per-report mean % | OLS adjusted mean % (95% CI) |
|---|---|---|---|---|
| Stimulant | 11.40 (10.98-11.82) | 11.15 (10.82-11.48) | 12.20 | 11.15 (10.77-11.53) |
| Empathogen | 9.96 (9.54-10.38) | 9.94 (9.58-10.32) | 10.77 | 9.95 (9.49-10.40) |
| Psychedelic | 8.06 (7.93-8.19) | 8.99 (8.87-9.11) | 9.31 | 9.16 (9.03-9.30) |
| Dissociative | 8.78 (8.53-9.03) | 9.04 (8.81-9.28) | 9.81 | 9.12 (8.86-9.38) |
| Cannabinoid | 9.69 (9.35-10.03) | 10.23 (9.93-10.54) | 11.24 | 10.53 (10.17-10.89) |
| Deliriant | 12.15 (11.69-12.60) | 12.54 (12.08-13.02) | 13.92 | 13.13 (12.63-13.62) |
| Depressant | 10.70 (10.33-11.08) | 10.12 (9.81-10.44) | 11.75 | 10.20 (9.83-10.58) |
| Opioid | 14.75 (14.24-15.26) | 13.87 (13.42-14.34) | 15.77 | 14.41 (13.92-14.90) |


### A3. Rate by length quintile

Within-class quintiles (`A3_rate_by_length_quintile.csv`, `figA_rate_by_length_quintile.png/pdf`):
the rate in the longest fifth is lower than in the shortest fifth in 8 of 8 classes.
At matched length, using corpus-wide quintiles (edges 5; 20; 34; 51; 80; 1283 sentences;
`A3_rate_by_common_length_quintile.csv`), rate % per class and quintile:

| drug_class | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| Stimulant | 13.17 | 12.10 | 12.28 | 11.17 | 10.47 |
| Empathogen | 13.19 | 11.18 | 10.24 | 9.42 | 9.44 |
| Psychedelic | 12.16 | 10.82 | 10.00 | 8.98 | 6.87 |
| Dissociative | 12.40 | 10.60 | 9.56 | 8.73 | 7.67 |
| Cannabinoid | 13.31 | 12.61 | 11.49 | 9.59 | 8.00 |
| Deliriant | 17.57 | 15.16 | 13.50 | 12.01 | 10.08 |
| Depressant | 12.85 | 12.08 | 11.04 | 10.36 | 8.56 |
| Opioid | 16.45 | 16.27 | 15.67 | 14.17 | 12.59 |


### A4. Domain effects adjusted for length

For each class x domain cell: OLS of the report domain share on a class-versus-rest indicator plus
centred log report length (HC3), with the adjusted difference divided by the same pooled SD as the
mainline d (`A4_domain_d_length_adjusted.csv`, `figA_adjusted_rates_and_domain_d`). The second
covariate version (`d_adj_topiclen`) uses the log of the share's own denominator, the number of
topic-assigned interoceptive sentences.

| cell | d_raw | d_adj_len | d_adj_len_ci_lo | d_adj_len_ci_hi | d_adj_topiclen |
|---|---|---|---|---|---|
| Dissociative somatosensory | +0.166 | +0.168 | +0.125 | +0.210 | +0.168 |
| Dissociative vestibular | +0.307 | +0.307 | +0.256 | +0.359 | +0.305 |
| Empathogen thermoregulatory | +0.200 | +0.207 | +0.141 | +0.273 | +0.201 |
| Empathogen fatigue | +0.148 | +0.148 | +0.084 | +0.213 | +0.147 |
| Stimulant cardiac | +0.440 | +0.444 | +0.385 | +0.503 | +0.437 |
| Stimulant fatigue | +0.152 | +0.154 | +0.102 | +0.206 | +0.153 |
| Cannabinoid cardiac | +0.365 | +0.365 | +0.306 | +0.425 | +0.361 |
| Deliriant gastrointestinal | +0.346 | +0.352 | +0.288 | +0.416 | +0.331 |


Across all 80 cells the largest absolute change in d from adding log length is
0.054 (median 0.0038);
with the topic-count covariate the largest change is 0.024.

## B. Topic outliers

**Answer: only marginally.** Outlier shares are similar across classes (42.1-47.8%;
lowest Stimulant, highest Opioid). Psychedelic ranks 5 of 8:
46.28% versus 45.55%
for the other seven classes pooled; odds ratio 1.03 (95% CI
1.01-1.05, report-clustered). Adjusted for classifier-score
decile the OR is 1.03 (1.01-1.05).
Psychedelic reports contribute 44.1% of eight-class
interoceptive sentences and 44.4% of eight-class outliers.
Overall, 45.97% of the 202,031 interoceptive sentences are outliers
(45.87% within the eight classes).

| drug_class | n_intero_sentences | n_outliers | outlier share % (95% CI) | topic_pop_outliers_per_all_sentences_pct | mean_prob |
|---|---|---|---|---|---|
| Stimulant | 15755 | 6640 | 42.15 (41.24-43.05) | 5.14 | 0.891 |
| Empathogen | 9778 | 4575 | 46.79 (45.72-47.86) | 5.07 | 0.888 |
| Psychedelic | 76378 | 35351 | 46.28 (45.89-46.67) | 3.96 | 0.890 |
| Dissociative | 19487 | 9102 | 46.71 (45.94-47.47) | 4.34 | 0.883 |
| Cannabinoid | 15518 | 6918 | 44.58 (43.71-45.45) | 4.68 | 0.890 |
| Deliriant | 10940 | 4759 | 43.50 (42.49-44.52) | 5.47 | 0.895 |
| Depressant | 12146 | 5794 | 47.70 (46.76-48.65) | 5.60 | 0.884 |
| Opioid | 13373 | 6394 | 47.81 (46.88-48.74) | 7.53 | 0.895 |
| Other | 24355 | 11367 | 46.67 (45.94-47.40) | 6.79 | 0.893 |


`topic_pop_outliers_per_all_sentences_pct`: outlier sentences as a share of all analysis-ready
sentences in that class's topic-population reports (at least one topic assignment). `mean_prob`:
mean classifier score of the class's interoceptive sentences.

Borderline sentences do not cluster worse. The outlier rate is flat at
43.4-44.3% over the six lowest score deciles and rises to
53.9% in the highest decile, so the most confidently interoceptive sentences are the
likeliest outliers. Class mean scores are nearly identical (0.883-0.895),
and adjusting for score decile leaves the psychedelic odds ratio unchanged. Deciles of
interoceptive_prob among sentences already above 0.75 (`B2_outlier_by_score_decile.csv`, `figB_outliers`):

| prob_decile | prob_min | prob_max | n | outlier_pct |
|---|---|---|---|---|
| 1 | 0.750 | 0.781 | 19773 | 44.3 |
| 2 | 0.781 | 0.813 | 19773 | 44.1 |
| 3 | 0.813 | 0.843 | 19773 | 44.0 |
| 4 | 0.843 | 0.872 | 19773 | 43.4 |
| 5 | 0.872 | 0.900 | 19773 | 44.2 |
| 6 | 0.900 | 0.924 | 19773 | 44.3 |
| 7 | 0.924 | 0.946 | 19773 | 46.1 |
| 8 | 0.946 | 0.965 | 19773 | 46.8 |
| 9 | 0.965 | 0.981 | 19773 | 48.6 |
| 10 | 0.981 | 1.000 | 19773 | 53.9 |


## C. Subacute content

11,004 of 40,409 reports carry at least one of: Hangover / Days After, Retrospective / Summary, Post Trip Problems, Multi-Day Experience, Addiction & Habituation.

### C1. Tagged reports per class

`all` = every report in the classified corpus; `topic_population` = the 25,424
eight-class reports behind Fig. 3 (per-tag counts in `C1_subacute_tag_counts.csv`).

| drug_class | all_reports | all_tagged | all_tagged_pct | topic_population_reports | topic_population_tagged | topic_population_tagged_pct |
|---|---|---|---|---|---|---|
| Stimulant | 3097 | 1630 | 52.6 | 2295 | 1142 | 49.8 |
| Empathogen | 1977 | 687 | 34.7 | 1409 | 459 | 32.6 |
| Psychedelic | 13818 | 1924 | 13.9 | 10796 | 1486 | 13.8 |
| Dissociative | 4234 | 847 | 20.0 | 3173 | 627 | 19.8 |
| Cannabinoid | 3026 | 741 | 24.5 | 2245 | 547 | 24.4 |
| Deliriant | 1819 | 578 | 31.8 | 1494 | 492 | 32.9 |
| Depressant | 3271 | 1207 | 36.9 | 2158 | 808 | 37.4 |
| Opioid | 2437 | 1164 | 47.8 | 1854 | 872 | 47.0 |
| Other | 5807 | 1839 | 31.7 | 0 | 0 | nan |
| Total | 39486 | 10617 | 26.9 | 25424 | 6433 | 25.3 |


### C2. Class profiles without tagged reports

Recomputed on 18,991 untagged topic-population reports with the fig3 definitions
(deviation from the pooled eight-class mean in pp; class-versus-rest d). Correlation of the 80 d
values with the mainline: r = 0.982. Of the 39 mainline cells with |d| >= 0.10,
0 change sign. Cells whose d moves by more than 0.05: Stimulant respiratory +0.144 to +0.027; Stimulant hunger_thirst +0.234 to +0.158; Opioid pain +0.028 to -0.033; Stimulant cardiac +0.441 to +0.493; Depressant fatigue +0.095 to +0.148. Full table `C2_profiles_excluding_subacute.csv`; scatter
`figC_profiles_excluding_subacute`.

### C3. Fatigue after stimulants and empathogens

**Answer: yes, the fatigue elevation persists, attenuated by about a sixth.** Removing tagged reports
(half of stimulant and a third of empathogen topic-population reports) lowers d by
9% for stimulants and 19% for empathogens; both stay
positive (95% CIs below). Without tagged reports the largest fatigue deviations are
Depressant +2.23, Stimulant +2.10, Empathogen +1.85 (pooled-mean deviation, pp).

Stimulant fatigue: d +0.152 mainline, +0.138 (95% CI +0.078 to +0.197) without tagged reports
(deviation +2.29 pp to +2.10 pp).
Empathogen fatigue: d +0.148 mainline, +0.120 (95% CI +0.055 to +0.185) without tagged reports
(deviation +2.32 pp to +1.85 pp).

| drug_class | n_mainline | n_untagged | dev_pp_mainline | dev_pp_untagged | d_mainline | d_untagged |
|---|---|---|---|---|---|---|
| Stimulant | 2295 | 1153 | +2.29 | +2.10 | +0.152 | +0.138 |
| Empathogen | 1409 | 950 | +2.32 | +1.85 | +0.148 | +0.120 |
| Psychedelic | 10796 | 9310 | -0.48 | -0.31 | -0.050 | -0.037 |
| Dissociative | 3173 | 2546 | -2.09 | -1.88 | -0.144 | -0.134 |
| Cannabinoid | 2245 | 1698 | -0.70 | -0.62 | -0.046 | -0.042 |
| Deliriant | 1494 | 1002 | +1.45 | +1.21 | +0.093 | +0.079 |
| Depressant | 2158 | 1350 | +1.44 | +2.23 | +0.095 | +0.148 |
| Opioid | 1854 | 982 | -0.24 | +0.31 | -0.015 | +0.020 |


### C4. Fatigue share in tagged versus untagged reports

Within both classes, tagged reports carry somewhat more fatigue than untagged ones (Stimulant
+0.92 pp, p = 0.28; Empathogen +2.28 pp, p = 0.061), with the largest
contrasts for Hangover / Days After, Post Trip Problems and (stimulants) Multi-Day Experience. So
subacute reports contribute part of the fatigue signal, but untagged reports alone still show it.
Mean report-level fatigue share (%), Welch t-test, d = tagged minus untagged:

| drug_class | subset | n_tagged | n_untagged | fatigue_pct_tagged | fatigue_pct_untagged | diff_pp | d | welch_p |
|---|---|---|---|---|---|---|---|---|
| Stimulant | any subacute tag | 1142 | 1153 | 8.16 | 7.24 | +0.92 | +0.045 | 0.28 |
| Stimulant | Hangover / Days After | 298 | 1153 | 9.00 | 7.24 | +1.76 | +0.089 | 0.15 |
| Stimulant | Retrospective / Summary | 659 | 1153 | 7.77 | 7.24 | +0.53 | +0.026 | 0.59 |
| Stimulant | Post Trip Problems | 88 | 1153 | 9.14 | 7.24 | +1.90 | +0.093 | 0.46 |
| Stimulant | Multi-Day Experience | 137 | 1153 | 10.46 | 7.24 | +3.22 | +0.159 | 0.1 |
| Stimulant | Addiction & Habituation | 459 | 1153 | 7.28 | 7.24 | +0.04 | +0.002 | 0.97 |
| Empathogen | any subacute tag | 459 | 950 | 9.26 | 6.98 | +2.28 | +0.113 | 0.061 |
| Empathogen | Hangover / Days After | 236 | 950 | 9.50 | 6.98 | +2.52 | +0.131 | 0.089 |
| Empathogen | Retrospective / Summary | 197 | 950 | 9.15 | 6.98 | +2.16 | +0.110 | 0.22 |
| Empathogen | Post Trip Problems | 105 | 950 | 10.23 | 6.98 | +3.25 | +0.164 | 0.22 |
| Empathogen | Multi-Day Experience | 33 | 950 | 4.26 | 6.98 | -2.72 | -0.145 | 0.16 |
| Empathogen | Addiction & Habituation | 42 | 950 | 9.33 | 6.98 | +2.34 | +0.122 | 0.54 |


Same contrast in the other classes, for reference:

| drug_class | n_tagged | n_untagged | fatigue_pct_tagged | fatigue_pct_untagged | diff_pp | welch_p |
|---|---|---|---|---|---|---|
| Psychedelic | 1486 | 9310 | 5.54 | 4.83 | +0.72 | 0.1 |
| Dissociative | 627 | 2546 | 3.56 | 3.25 | +0.31 | 0.62 |
| Cannabinoid | 547 | 1698 | 5.32 | 4.51 | +0.81 | 0.28 |
| Deliriant | 492 | 1002 | 7.90 | 6.35 | +1.55 | 0.13 |
| Depressant | 808 | 1350 | 5.97 | 7.37 | -1.40 | 0.1 |
| Opioid | 872 | 982 | 4.85 | 5.44 | -0.59 | 0.41 |


## Caveats

- Erowid tags are editor-assigned and incomplete: an untagged report can still describe the
  come-down or next day, and a tagged report is mostly acute content. Tag exclusion is a
  sensitivity check, not a phase separation. Sentence-level acute/subacute labelling (action
  plan item 7, later pass) is the direct test.
- Length is the number of analysis-ready sentences; writers who split sentences differently are
  not modelled.
- A1/A2 raw and NB rates are pooled over sentences; the OLS model is report-weighted, so its levels
  differ from the pooled rates by design.
- Adjusted d keeps the unadjusted pooled SD, so a change reflects only the shift in the mean
  difference.
- Outlier status comes from a single BERTopic/HDBSCAN fit and depends on local embedding density;
  a class with more varied phrasing will produce more outliers by construction.
- Outlier CIs and class-rate CIs are clustered by report (delta method for ratios; cluster-robust
  logistic for the odds ratios).
