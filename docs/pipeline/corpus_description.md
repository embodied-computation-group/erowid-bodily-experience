# Corpus Description and Data Provenance

## Data Source

The corpus consists of 40,409 experience reports from the [Erowid Experience Vaults](https://erowid.org/experiences/), a publicly accessible archive of first-person accounts of psychoactive substance use. Reports are submitted by anonymous contributors and reviewed by Erowid editors before publication.

## Corpus Summary

| Attribute | Value |
|-----------|-------|
| Total reports | 40,409 |
| Total sentences (after tokenization) | 2,099,215 |
| Publication date range | June 13, 1995 -- January 23, 2026 |
| Experience year range | ~1960 -- 2026 (39,744 valid) |
| Unique substance keys | 672 |
| Total words | 37,508,495 |

## Report-Level Statistics

| Metric | Value |
|--------|-------|
| Mean word count | 928 |
| Median word count | 686 |
| Std dev word count | 909 |
| Mean sentences/report | 51.9 |
| Median sentences/report | 38.0 |

## Demographics

| Gender | Count | % |
|--------|-------|---|
| Male | 31,901 | 78.9% |
| Female | 5,969 | 14.8% |
| Not Specified | 2,537 | 6.3% |
| Missing | 2 | <0.1% |

Counts sum to 40,409 including the 2 reports with no gender field (`registry/numbers.json`: `corpus.gender_counts`).

Polydrug reports (>1 substance): 15,696 (38.8%). The mean number of unique dosed substances is 1.62 per report across the whole corpus (`registry/numbers.json`: `corpus.mean_dose_substances_per_report`); within polydrug reports alone the mean is 2.63.

## Top Substances

| Substance Key | Reports |
|---------------|---------|
| Mushrooms | 2,654 |
| Cannabis | 2,642 |
| Salvia divinorum | 2,095 |
| LSD | 1,996 |
| MDMA | 1,728 |
| DMT | 1,033 |
| Benzodiazepines | 985 |
| Alcohol | 887 |
| Cocaine | 749 |
| DXM | 727 |

## Comparison with Noah et al. (2024)

This project's methodology is adapted from Noah et al. (2024), who analyzed Erowid reports for visual experiences.

| Attribute | Noah et al. | This project |
|-----------|-------------|--------------|
| Reports | 39,586 | 40,409 |
| Sentences | 2,246,254 | 2,099,215 |
| Substances with >= 100 reports | 103 | -- |

The report count difference (823 reports) reflects different inclusion criteria:

- **Noah et al.** restricted to reports published between June 13, 1995 and May 22, 2023, required substances with at least 100 distinct reports, and excluded polydrug reports.
- **This project** includes a broader publication date range (through January 2026), retains polydrug reports, and does not require a minimum report count per substance. Non-drug categories (dreams, meditation, etc.) are flagged via `NONDRUG_KEYS` rather than excluded.

The sentence count difference (~147K fewer sentences despite more reports) likely reflects differences in tokenization method and filtering criteria.

## Drug Class Taxonomy

Drug class is a property of the report, assigned once per report by `classify_reports()` in `src/pipeline/pipeline_config.py`. `src/pipeline/build_report_classes.py` writes the result to `data/processed/report_classes.parquet` (`exp_id`, `drug_key`, `drug_class`, `class_rule`, no text), and every class-level analysis joins that table on `exp_id` (`apply_report_classes()`). Each report receives one of the eight analysed classes, `Other`, or `Excluded`:

1. **Map.** The report's primary `drug_key` (lowercased) is looked up in `DRUG_CLASS_MAP` (140 entries). Keys absent from the map, including the non-drug keys listed below, fall to `Other`.
2. **Excluded vaults.** Reports under the generic Pharmaceuticals and Inhalants vaults (`EXCLUDED_KEYS`) are `Excluded`.
3. **Harmala rule.** Harmala alkaloid and *Banisteriopsis caapi* reports (`HARMALA_KEYS`) are Psychedelic only if the dose chart or the Erowid substance title names a qualifying psychedelic co-substance (`HARMALA_DOSE_QUALIFIERS`, `HARMALA_TITLE_PATTERN`); all other reports under these keys are `Excluded`.
4. **Manual exclusions.** Reports listed in `MANUAL_EXCLUDED_EXP_IDS` are `Excluded`.

Precedence: manual exclusion > excluded vault > harmala rule > non-drug key > map. The rule that set each class is recorded in `class_rule` (`map`, `nondrug`, `excluded_key`, `harmala_cosubstance_kept`, `harmala_excluded`, `manual_excluded`). `Other` is a residual, not one of the eight analysed classes; `Excluded` reports enter no analysis that uses drug class.

| Class | Basis (examples of mapped keys) |
|-------|-------|
| Psychedelic | Serotonergic psychedelics (LSD and other lysergamides, psilocybin mushrooms, DMT, 5-MeO-DMT, mescaline and mescaline cacti, 2C-x, DOx, NBOMes, substituted tryptamines, ayahuasca), iboga alkaloids; harmala sources only under the harmala rule |
| Dissociative | NMDA antagonists (DXM, ketamine, PCP and other arylcyclohexylamines, nitrous oxide) and *Salvia divinorum* (kappa-opioid agonist) |
| Empathogen | MDMA, MDA, 6-APB, 5-MAPB, MDAI |
| Stimulant | Dopaminergic/noradrenergic agents (cocaine and coca, amphetamines, methamphetamine, methylphenidate, modafinil, ephedrine, piperazines) and synthetic cathinones (mephedrone and isomers, methylone, bk-MBDB, MDPV), khat. Caffeine and tobacco are not in the map (Other) |
| Depressant | GABAergic and related agents (alcohol, benzodiazepines, GHB, GBL, 1,4-butanediol, barbiturates, kava, phenibut, gabapentin, pregabalin, zolpidem, zopiclone, carisoprodol) |
| Cannabinoid | CB1/CB2 agonists (cannabis, synthetic cannabinoid receptor agonists) |
| Opioid | Mu-opioid agonists (heroin, kratom, codeine, morphine, hydrocodone, hydromorphone, methadone, buprenorphine, tapentadol) |
| Deliriant | Anticholinergic agents (datura, brugmansia, belladonna, diphenhydramine, dimenhydrinate, chlorpheniramine, benzydamine), nutmeg, and *Amanita muscaria* (muscimol, a GABA-A agonist) |
| Other | Keys absent from the map, including the non-drug keys (not analysed as a class) |
| Excluded | Pharmaceuticals and Inhalants vaults, harmala reports without a qualifying co-substance, manual exclusions (enter no class analysis) |

## Non-Drug Report Categories

The following 16 non-drug `drug_key` values are flagged via `exclude_nondrug` but retained in the dataset for optional filtering:

dreams, meditation, yoga, breathwork/pranayama, breathing, sleep deprivation, fever, endogenous, humor, fasting, floatation tank, OBE, devices, animals, guiding, drug testing.

These account for 32,816 sentences (1.56% of corpus).

## Metadata Schema (`reports.parquet`)

22 columns:

| Column | Type | Description |
|--------|------|-------------|
| `exp_id` | string | Unique experience identifier |
| `drug_key` | string | Primary substance key (mixed case) |
| `title` | string | Report title |
| `substance` | string | Substance name as displayed |
| `published` | string | Publication date |
| `exp_year` | string | Year the experience occurred |
| `year` | string | Year (derived) |
| `age` | string | Reported age or "Not Given" |
| `gender` | string | Male, Female, or Not Specified |
| `body_weight` | string | Reported body weight |
| `text` | string | Full report text (HTML-cleaned) |
| `drugs` | string | List of all drugs mentioned |
| `categories` | string | Experience categories (e.g., "First Times", "Bad Trips") |
| `primary_substance_normalized` | string | Standardized primary substance name |
| `dose_substances_unique` | string | Unique substances in dosing info |
| `n_dose_substances_unique` | int64 | Count of unique dose substances |
| `is_polydrug` | bool | Whether multiple substances were used |
| `co_substances` | string | Co-administered substances |
| `dose_substances` | string | Substances in dose table |
| `dose_methods` | string | Administration routes (oral, smoked, etc.) |
| `dose_amounts` | string | Dose quantities |
| `dose_forms` | string | Drug forms (powder, tablet, etc.) |
