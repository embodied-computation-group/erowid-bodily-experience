# Denominator sensitivity of the domain fingerprints (Fig. 3a) and the difficulty contrast (Fig. 4)

## Command

```bash
.venv/Scripts/python.exe src/analysis/revision/denominator_sensitivity.py
```

## Inputs

- `results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet` (reads only `exp_id`, `topic`, `intero_domain`, `drug_class` and `categories`; no text is read or written)
- Ground truth for the reproduction check: `figures/fig3_deviations_pp.csv`, `fig3_cohens_d.csv`, `fig4_difficulty_domain_means.csv`, `fig4_difficulty_cohens_d.csv`
- `src/core/style.py`: `DOMAIN_ORDER`, `DRUG_CLASS_ORDER`, `DRUG_CLASS_DISPLAY_ORDER`, `DIFFICULTY_CATS`, `MIN_N`, `DIVERGING_CMAP`

## Definitions

- **Mainline**: a report's domain share is its sentences in that domain divided by all its sentences with `topic != -1`. The 74 non-interoceptive topics (substance identity, dose, timing) are therefore in the denominator. Reports in the topic population that have no domain sentence keep all-zero shares. The Fig. 3a population is 25,424 eight-class reports.
- **Alternative**: a report's domain share is its sentences in that domain divided by its sentences in any of the ten interoceptive domains. Shares sum to 1 per report. A report with no domain sentence has no defined share and drops out, which leaves 21,134 reports in the eight classes.
- **Fig. 3a statistics**: class mean minus the pooled eight-class mean, in percentage points (pp), and class-versus-rest Cohen's d with pooled SD. A cell is annotated when |d| >= 0.10. The formulas are copied from `fig3_fingerprints.compute_fingerprints`.
- **Difficulty contrast**: the mainline tag rule. A report is Difficult if it carries any of Difficult Experiences, Bad Trips, Train Wrecks & Trip Disasters, Health Problems or Overdose. Otherwise it is Positive if it carries any of Glowing Experiences, Mystical Experiences or Health Benefits. A report with tags from both sets counts as Difficult. The contrast runs over all 29,040 topic-population reports inside the taxonomy, Other included. The pooled analysis gives group means, the shift, Cohen's d and a Welch t-test per domain, with BH-FDR over the ten domains. The per-class analysis gives d and Welch p, with BH-FDR over all 80 cells and at least 30 reports per group, as in `fig4_distress.compute_tables`.

## Reproduction (step 1; asserted in the script and logged in `reproduction_log.txt`)

- `fig3_deviations_pp.csv` and `fig3_cohens_d.csv`: all 80 cells are identical at the files' 4 decimals.
- `fig4_difficulty_domain_means.csv`: means, shift and Ns are identical (Difficult 7,863, Positive 5,260).
- `fig4_difficulty_cohens_d.csv`: all 80 cells are identical in n, d, p and q.

## Outputs

| File | Content |
|---|---|
| `mainline_deviations_pp.csv`, `mainline_cohens_d.csv` | The Fig. 3a tables, reproduced |
| `alternative_deviations_pp.csv`, `alternative_cohens_d.csv` | The same tables under the alternative denominator |
| `{mainline,alternative}_difficulty_pooled.csv` | Pooled difficult vs positive means, shift, d, p and q per domain |
| `{mainline,alternative}_difficulty_by_class.csv` | Per-class difficult vs positive d, p and q (Fig. 4b) |
| `n_per_class.csv` | Reports per class under each denominator, dropouts, and mean domain sentences per report |
| `comparison.csv` | Mainline and alternative side by side for the 80 Fig. 3a cells (`fig3a_class_vs_pooled`), the 10 pooled difficulty cells (`fig4a_difficult_vs_positive_pooled`) and the 80 per-class difficulty cells (`fig4b_difficult_vs_positive_by_class`). Flags mark sign flips, annotation-threshold changes and significance changes. |
| `deviation_heatmaps_two_denominators.{pdf,png}` | Two-panel heatmap on the same +/-7 pp scale, classes in display order, with values printed where |d| >= 0.10 |
| `reproduction_log.txt` | Output of the reproduction check |

## Summary

**Numbers to quote come from `registry/numbers.json`, section `denominator_sensitivity`**; values here are rounded copies.

**Population.** The alternative denominator drops 4,290 of the 25,424 eight-class reports (16.9%), leaving 21,134 (the same report set as the eight-class decoding). The loss is uneven: Depressant 25.2%, Opioid 20.8%, Dissociative 19.4%, Deliriant 16.5%, Empathogen 15.5%, Psychedelic 15.3%, Cannabinoid 14.4%, Stimulant 13.5%.

Domain sentences make up 63.4% of a report's topic-assigned sentences on average; the non-interoceptive topics take the rest. Shares under the alternative are therefore larger and the deviations widen in pp. The alternative deviations run from -7.8 to +10.0 pp, so the shared +/-7 pp scale saturates 6 cells: Dissociative GI (-7.8), Dissociative respiratory (+8.6), Stimulant cardiac (+9.4), Cannabinoid cardiac (+7.3), Deliriant GI (+10.0), Deliriant respiratory (-7.6).

**Fig. 3a fingerprints: the main conclusions hold.**

- The two denominators agree closely. The 80 deviations correlate at Pearson r = 0.970 and the 80 d values at r = 0.973 (Spearman 0.966).
- 6 of 8 classes keep their largest positive deviation: Psychedelic GI, Dissociative respiratory, Stimulant cardiac, Cannabinoid cardiac, Opioid GI, Deliriant GI. The other two change: Empathogen pain -> thermoregulatory; Depressant vestibular -> fatigue.
- The headline cells keep their sign and roughly their size:

  | Cell | d mainline | d alternative |
  |---|---:|---:|
  | Stimulant cardiac | 0.441 | 0.456 |
  | Cannabinoid cardiac | 0.365 | 0.350 |
  | Deliriant GI | 0.346 | 0.386 |
  | Deliriant respiratory | -0.259 | -0.302 |
  | Dissociative respiratory | 0.283 | 0.367 |
  | Dissociative vestibular | 0.307 | 0.375 |
  | Opioid cardiac | -0.187 | -0.197 |

- 6 of the 80 cells change sign, all with |d| < 0.04 under both denominators: Psychedelic hunger/thirst, Cannabinoid somatosensory, Opioid somatosensory, Opioid thermoregulatory, Opioid fatigue, Opioid hunger/thirst.
- 11 of the 80 cells cross the |d| = 0.10 annotation threshold; annotated cells go from 39 to 42.
  - Newly annotated: Stimulant thermoregulatory, Cannabinoid GI, Deliriant fatigue, Deliriant vestibular, Depressant fatigue, Depressant hunger/thirst, Opioid pain.
  - No longer annotated: Depressant GI, Depressant somatosensory, Depressant cardiac, Opioid vestibular.

**What changes.**

- **Depressant** has the fewest domain sentences per report (1.76 against 2.50 overall) and the largest drop-out. Under the mainline its row is low across most domains; under the alternative its fatigue d rises from 0.095 to 0.177 and hunger/thirst from 0.040 to 0.142, and fatigue becomes its top domain. Part of its mainline pattern therefore reflects a lower overall density of interoceptive content rather than a shift towards specific domains.
- **Opioid pain** grows under the alternative (d 0.028 to 0.120).

**Fig. 4 difficulty contrast: cardiac stays on top.**

- **Pooled.** The ten difficult-minus-positive shifts keep the same rank order under both denominators. Cardiac is the largest (+5.7 to +7.1 pp; d 0.289 to 0.283). No pooled d changes sign.
- **Negative shifts deepen under the alternative**, as a closed, sum-to-one composition forces. Somatosensory d moves from -0.109 to -0.198, fatigue from -0.067 to -0.118, hunger/thirst from -0.070 to -0.129. Newly significant: respiratory, thermoregulatory; no longer significant: urogenital, vestibular. GI (d 0.164 to 0.111) and pain (0.108 to 0.079) shrink but stay significant.
- **Per class (Fig. 4b).** Significant cells go from 26 to 28, and 10 cells change significance.
  - Newly significant: Stimulant fatigue, Dissociative somatosensory, Cannabinoid somatosensory, Depressant somatosensory, Depressant hunger/thirst, Opioid pain.
  - No longer significant: Psychedelic GI, Depressant pain, Depressant urogenital, Opioid urogenital.
  - 8 cells change sign; none is significant under either denominator.
  - No per-class cardiac cell changes significance (0 changes).

## The methodological case for each denominator

- **Mainline (all topic-assigned sentences).** This share measures how much of what a person wrote about the drug experience concerns a given bodily system. A class that produces more bodily talk overall therefore scores higher in every domain, which is the quantity the paper's claims about interoceptive density rest on. It also keeps every topic-population report, so the population is not selected on whether the report contains bodily content.
- **Alternative (interoceptive-domain sentences only).** This share measures the composition of bodily experience, given that some was reported. It separates which systems a drug engages from how much bodily talk the drug produces and from how much a report dwells on dose and logistics. The costs are that the shares are compositional (a rise in one domain mechanically lowers the others) and that reports with no domain sentence must be dropped: 17% of the eight-class population and 25% of depressant reports.

## Caveats

- The alternative population is selected on the outcome (at least one domain sentence), and that selection differs by class.
- Alternative shares are closed. Negative deviations under the alternative partly mirror positive deviations elsewhere in the same row, so the cells are not independent.
- Fig. 3a has no p-values (cells are annotated by |d|). A "change" there means a sign flip or a threshold crossing, not a change in significance.
- Quote from `registry/numbers.json` (`denominator_sensitivity`), not from this README.
