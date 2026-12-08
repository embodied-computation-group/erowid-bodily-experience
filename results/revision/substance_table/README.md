# Substance table

The CSVs use the final report-level class table.

## Command

```bash
.venv/Scripts/python.exe src/analysis/revision/substance_table.py
```

## Inputs

- `data/reports.parquet` (`exp_id`, `drug_key` only; 40,409 reports)
- `data/processed/classified_sentences.parquet` (`exp_id`, `exclude_nondrug`, `exclude_few_sentences`; flags are constant within each report)
- `results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet` (`exp_id`, `topic`)
- Report-level class from `data/processed/report_classes.parquet` via `apply_report_classes` (`src/pipeline/pipeline_config.py`); `DRUG_CLASS_MAP`, `EXCLUDED_KEYS`, `NONDRUG_KEYS`; `dose_substances_unique` from `data/reports.parquet` for the generic-key relabel
- `DRUG_CLASS_DISPLAY_ORDER` from `src/core/style.py`; current Fig. 1b labels from `substance_name` in `src/visualization/manuscript/fig1_measure.py`

No report or sentence text is read or written. All outputs hold only drug_key values and counts.

## Populations

| Column | Definition |
|---|---|
| `n_corpus` | all 40,409 reports |
| `n_analysis_ready` | reports with both exclusion flags false |
| `n_topic_population` | reports with at least one sentence where `topic != -1` (29,727 in total, of which 687 are Excluded; 25,424 in the eight classes; this is the Fig. 3 population) |

## Outputs

| File | Content |
|---|---|
| `substance_class_map.csv` | All 140 `DRUG_CLASS_MAP` keys plus the two excluded vaults, one row per (key, report-level class) with its `class_rule` and `display_name`, counts in the three populations, sorted by class (display order, Excluded last), with a subtotal row per class. Harmala_Alkaloids and Banisteriopsis_caapi appear twice (Psychedelic kept, Excluded). |
| `other_composition.csv` | The top 60 of the 537 drug_key values in Other, each flagged `non_drug_key` (in `NONDRUG_KEYS`), `pharms_key` (`Pharms_*`) or `unmapped_substance`; `generic_group_key` marks catch-all vaults (Pharmaceuticals, Inhalants, Inhalants_Nitrites, Unknown, Products_*). |
| `other_flag_summary.csv` | Other report counts by flag over all 537 keys, not only the top 60. |
| `class_composition.csv` | Every drug_key in each of the eight classes with its share of the class (corpus and topic population). |
| `fig1b_top3.csv` | Three commonest keys per class (these are exactly the keys Fig. 1b lists now, since `load_reports_per_class` takes the top 3 by corpus count), the current label and a suggested display name. |
| `generic_key_single_drugs.csv` | Arylcyclohexylamines and Cannabinoid_Receptor_Agonists relabelled by the single substance the dose chart names, where it names exactly one; display only. |

## Summary

- The 140 mapped keys cover 33,679 reports in the eight classes; Other holds 5,807; Excluded 923 (Pharmaceuticals 591, Inhalants 205, harmala/caapi without a qualifying co-substance 126, report 67347 by hand); total 40,409. Class subtotals match `numbers.json` (`drug_class.reports_per_class_*`).
- Other (5,807 reports, 531 keys): non-drug keys 627 (13 keys); `Pharms_*` keys 897 (53 keys); other unmapped substances 4,283 (465 keys), of which 126 in generic vaults (Inhalants_Nitrites, Unknown, Products_*).
- Generic keys by single drug: Arylcyclohexylamines (364) = methoxetamine 105, PCP 50, methoxphenidine 10, other single analogues, 186 multiple or unspecified; Cannabinoid_Receptor_Agonists (359) = spice-like blends 143, JWH-018 73, dronabinol 17, others, 93 multiple or unspecified.
- Fig. 1b top three per class now: Dissociative Salvinorin A (Salvia), DXM, Ketamine; Empathogen MDMA, MDA, 6-APB; Psychedelic Psilocybin, LSD, DMT; the other classes are unchanged. Labels follow `suggested_display_name` in `fig1b_top3.csv`.

## Caveats

- Counts are by primary `drug_key` only (one class per report); co-used substances are not counted.
- The `pharms_key` flag means the Erowid key is a named pharmaceutical (antidepressants, antipsychotics, muscle relaxants and similar) that `DRUG_CLASS_MAP` does not map; several `Pharms_*` keys are mapped (methylphenidate, propylhexedrine, gabapentin, pregabalin, zolpidem, buprenorphine) and appear in their classes, not here.
- Suggested display names are a first draft; the brackets for compounds (myristicin, scopolamine, muscimol, mitragynine) need a pharmacologist's check.

