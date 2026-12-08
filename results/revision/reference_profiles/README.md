# Reference-profile sensitivity of the Fig. 3a fingerprints

Sensitivity analysis. It asks whether the choice of reference for the drug-class interoceptive fingerprints (Fig. 3a) changes what the figure says, and it supplies the absolute-share supplementary table.

## Command

```bash
.venv/Scripts/python.exe src/analysis/revision/reference_profiles.py
```

Runs end to end in about 10 s. It reads only `exp_id`, `drug_class`, `topic` and `intero_domain`. No sentence, title or report text is loaded or written.

## Inputs

- `results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet`
- `figures/fig3_deviations_pp.csv`, `fig3_cohens_d.csv`, used as ground truth for the reproduction check

**Share definition (mainline):** a report's share for a domain is the number of its sentences in that domain divided by all of its sentences with `topic != -1`, including non-interoceptive topics.

**Population:** 25,424 reports in the eight analysed classes (Fig. 3 population, `drug_class.reports_per_class_topic_population`). Psychedelic 10,796 (42.5%), Dissociative 3,173, Stimulant 2,295, Cannabinoid 2,245, Depressant 2,158, Opioid 1,854, Deliriant 1,494, Empathogen 1,409.

## Reproduction

The mainline pooled-reference deviations and the class-vs-rest Cohen's d match `fig3_deviations_pp.csv` and `fig3_cohens_d.csv` exactly (max |diff| = 0 at 4 dp). The script raises an error if they do not match.

## Outputs

| File | Content |
|---|---|
| `absolute_shares_table.csv` | **Supplementary table.** Mean share (%) with 95% CI per class x domain, n per row, plus the pooled-mean row and the unweighted mean-of-class-means row |
| `absolute_shares_long.csv` | Same table in long format (mean, SE, CI low/high as separate columns) |
| `absolute_shares_heatmap.{png,pdf}` | Absolute shares, sequential scale (`SEQUENTIAL_CMAP`) |
| `reference_vectors.csv` | Pooled and unweighted reference vectors and their difference (pp) |
| `deviations_pooled_pp.csv` | Mainline: class mean minus pooled mean of all 25,424 reports |
| `deviations_unweighted_pp.csv` | Class mean minus the unweighted mean of the eight class means |
| `deviations_leave_one_out_pp.csv` | Class mean minus the pooled mean of the other seven classes' reports |
| `cohens_d_class_vs_rest.csv` | Mainline class-vs-rest d (copy of the Fig. 3 values, in display order) |
| `deviation_heatmaps_three_references.{png,pdf}` | The three references side by side, shared ±7 pp diverging scale (`DIVERGING_CMAP`), classes in `DRUG_CLASS_DISPLAY_ORDER` |
| `rank_stability.csv` | Per class: domain rank order under each reference, the top domain under each, and Spearman rho between pairs of references |
| `profile_magnitude.csv` | Per class and reference: max |dev|, RMS dev, range, number of cells with |dev| ≥ 1 pp, top positive and top negative domain |
| `sign_flips.csv` | Cells whose sign differs from the pooled reference where either value is ≥ 0.5 pp (empty) |

CIs: class and pooled rows use a t-interval on report-level shares. The unweighted row uses SE = sqrt(Σ SE_k²)/8 across the eight independent classes, with a normal interval.

## Findings

**Numbers to quote come from `registry/numbers.json`, section `reference_profiles`**; values here are rounded copies.

**The pooled reference leans psychedelic.** Psychedelic reports make up 42.5% of the pool. The two reference vectors differ by at most 0.54 pp in any domain (respiratory +0.54, gastrointestinal +0.52, fatigue -0.50, cardiac -0.46, somatosensory +0.43; pooled minus unweighted). Because the reference is a single vector, switching to the unweighted reference shifts every class's deviation in a domain by the same amount, so no cell moves by more than 0.54 pp.

**The psychedelic profile is the least distinctive under every reference, and it is small, not flat.** RMS deviation: pooled 0.86 pp (max |dev| 2.04, 2 cells >= 1 pp), unweighted 1.14 pp (max 2.56, 3 cells), leave-one-out 1.49 pp (max 3.54, 4 cells). The runner-up is Opioid under the pooled reference (1.51), Depressant under the unweighted one (1.57) and Opioid under leave-one-out (1.63). The direction does not change: GI elevated (pooled +2.04, unweighted +2.56, leave-one-out +3.54 pp), thermoregulatory elevated, cardiac reduced (-1.06, -1.52, -1.83), vestibular and fatigue reduced. Respiratory is near zero under every reference (-0.38, +0.16, -0.66). A defensible wording is "the most diffuse profile, with modest GI and thermoregulatory elevation and cardiac reduction"; do not call it flat.

**Every class keeps its signature.**
- The top domain (largest positive deviation) is the same under all three references for 8 of 8 classes: Stimulant cardiac, Empathogen pain, Psychedelic gastrointestinal, Dissociative respiratory, Cannabinoid cardiac, Deliriant gastrointestinal, Depressant vestibular, Opioid gastrointestinal.
- Spearman rho between the pooled and unweighted deviation vectors: Dissociative 0.99, Empathogen 0.99, Stimulant 0.99, Psychedelic 0.98, Deliriant 0.95, Depressant 0.93, Opioid 0.92, Cannabinoid 0.83.
- No cell of >= 0.5 pp changes sign. 4 cells change sign at all, all near zero: Psychedelic respiratory (-0.38 -> +0.16); Psychedelic hunger_thirst (+0.04 -> -0.11); Empathogen cardiac (+0.16 -> -0.30); Opioid thermoregulatory (-0.27 -> +0.01).

**Leave-one-out adds nothing beyond a rescaling.** Algebraically, the leave-one-out deviation equals the pooled deviation divided by (1 - the class's share of the pool). Rank orders are therefore identical (rho = 1.00 for every class), and the signs always agree with the class-vs-rest d. The factor is 1.74 for Psychedelic and close to 1 for the other classes. Ranges: pooled -5.09 to +6.94 pp, unweighted -4.57 to +6.98, leave-one-out -5.81 to +7.62.

**Absolute shares** (supplementary table): the largest single cells are Deliriant GI 15.2%, Empathogen pain 13.1%, Dissociative somatosensory 13.0%, Stimulant cardiac 12.8%, Dissociative respiratory 12.5%, Cannabinoid cardiac 11.7%. These match the deviation signatures, so the fingerprints are not artefacts of the subtraction.

## Choice of reference

The unweighted mean of class means treats each class equally. With the final taxonomy the choice matters less than it did: the reference vectors differ by at most 0.54 pp, no class changes its top domain and no cell of 0.5 pp or more flips. If the pooled reference is kept, the legend should state that psychedelics are 42% of the reference. Changing the reference is an analysis choice.

## Caveats

- Quote from `registry/numbers.json` (`reference_profiles`), not from this README.
- CIs describe report-level sampling variability only. Topic and domain assignment are taken as fixed.
- Shares use the mainline denominator, which includes non-interoceptive topic sentences, so absolute shares do not sum to 100% across the ten domains.
- The Cohen's d values are the mainline class-vs-rest values. No d was computed against the unweighted reference, because d needs a comparison group and the unweighted mean is not one.
