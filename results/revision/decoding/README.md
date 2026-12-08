# Decoding variants: eight-class target and substance-name masking

Sensitivity analysis. It addresses two objections to the mainline fine-grained decoding (13 groups: psilocybin, LSD, DMT and chemotype groups split from the psychedelics). First, that target mixes single drugs with classes. Second, bodily sentences may name the drug, so decoding might pick up names rather than sensations. The eight-class variant is the main-text result (Fig. 3c-d) and the 13-group decoding is in the supplement.

**Numbers to quote come from `registry/numbers.json`, section `decoding_eight_class`** (13-group keys: section `decoding`). Values below are rounded copies of those keys.

## Command

Run from the repository root (about 2.5 minutes):

```powershell
.venv/Scripts/python.exe src/analysis/revision/decoding_variants.py
```

Code: `src/analysis/revision/decoding_variants.py`. It imports feature builders, estimators and constants from `src/analysis/intero_decoding.py`. That file is unchanged and its `main()` was not run.

Inputs (read only):
- `results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet`
- `results/topic_analysis/pos-repr/llm_reduced/topic_summary.csv`
- `data/processed/classified_sentences.parquet` (score summaries over all sentences of a report)
- `results/decoding/config.json` and `results/decoding/metrics/*.csv` (the mainline row is copied from these, not rerun)

## Method

Everything matches the mainline pipeline except the target:
- Exclusions: non-drug reports are excluded, and each report needs at least one sentence in an interoceptive domain. Classes need at least 300 reports; all eight pass.
- Feature sets: the same five (domains, topics, domains+topics, score summaries, scores+topics).
- Estimators: the same three (logistic regression, random forest, gradient boosting).
- Split and CV: 80/20 stratified split with seed 42, and 5-fold stratified CV on the training part.

Within each feature set, the estimator with the best mean training-CV macro-F1 is chosen. The feature set is then chosen by the same CV score. The test set is evaluated **once per variant**, for the selected feature set and estimator only. Chance is the stratified dummy classifier's training-CV macro-F1.

The mainline row in `summary.csv` (`mainline_fine`) is copied from `results/decoding/`, not rerun; the registry checks it equals `decoding.*`. The script asserts that its score summaries equal those from `intero_decoding.build_intero_prob_features`.

**Variants**
- `eight_class`: the target is the canonical eight-class `drug_class` already in the parquet. Other is dropped.
- `eight_class_masked`: every interoceptive sentence whose text contains a substance name is removed in memory. Domain and topic proportions and score summaries are then rebuilt from the remaining sentences, and the report filters are reapplied. Topic assignments are the existing ones; nothing is refit.
- `eight_class_masked_set_unmasked` (control): unmasked features on exactly the masked report set. This compares masked and unmasked features on the same reports.

**Name list** (`name_vocabulary.csv`, 2,112 normalised names). Sources:
- the keys of `DRUG_CLASS_MAP` and every `drug_key` in the parquet, both whole and split into tokens
- the `substance` and `dose_substances_unique` fields, split at `&`, `/`, `,`, brackets and ` - `, and kept as phrases
- common forms and slang (mdma, lsd, acid, shroom(s), weed, coke, meth, benzo, molly, and so on)
- the class words themselves (psychedelic, opiate, stimulant, and so on)

A candidate name is dropped if it is shorter than three characters or contains a stop word. The stop list covers function words, forms, routes, vehicles, places and body or experience words; for example, "sweating", "pulse" and "breathing" occur as Erowid substance labels for non-drug reports. Matching is case-insensitive and works on word n-grams, so that "2C-B", "2CB" and "2c b" all match. Plural forms are accepted. "acid" is not counted after words such as "stomach", "lactic" or "amino", or before "reflux".

## Results

`summary.csv` (registry keys in brackets):

| Variant | Reports | Classes | Chance F1 | CV macro-F1 (mean ± sd) | Test macro-F1 | Balanced acc. | Test F1 / chance | Selected |
|---|---|---|---|---|---|---|---|---|
| Mainline fine-grained (supplement) | 21,039 | 13 | 0.077 | 0.234 ± 0.008 | 0.232 | 0.269 | 3.03 | scores+topics, LR |
| Eight classes | 21,134 | 8 | 0.124 | 0.302 ± 0.007 | 0.305 | 0.350 | 2.46 | scores+topics, LR |
| Eight classes, name-masked | 20,813 | 8 | 0.125 | 0.304 ± 0.010 | 0.308 | 0.339 | 2.47 | scores+topics, GB |
| Control: unmasked, masked report set | 20,813 | 8 | 0.125 | 0.304 ± 0.005 | 0.303 | 0.336 | 2.43 | scores+topics, GB |

**Eight classes** (`decoding_eight_class.*`). Drug class is decodable from interoceptive content with the eight analysed classes: test macro-F1 0.305 against stratified chance 0.124 (2.46 times; CV 0.302, 2.43 times), accuracy 0.352, and balanced accuracy 0.350 against 0.125 (2.80 times). The selected model is the mainline one (score summaries plus topics, logistic regression); gradient boosting on the same set is within CV noise (0.298 vs 0.302).

Relative to chance the eight-class result is weaker than the 13-group one (2.46 vs 3.03 times for test macro-F1). Part of the fine-grained signal comes from separating psychedelic substances that the eight-class scheme pools: Psychedelic holds 9,148 of the 21,134 eight-class reports.

Per-class test F1 (`per_class_f1.csv`): Psychedelic 0.48, Dissociative 0.37, Opioid 0.34, Deliriant 0.31, Stimulant 0.30, Empathogen 0.24, Cannabinoid 0.23, Depressant 0.17.

Largest off-diagonal cells of the row-normalised test confusion matrix (`confusion_rownorm_eight_class.csv`): Depressant predicted as Opioid (0.21), Depressant as Deliriant (0.19), Empathogen as Psychedelic (0.19), Depressant as Stimulant (0.18), Cannabinoid as Psychedelic (0.17). Opioid is most often confused with Depressant (0.14) and Stimulant with Empathogen (0.11).

**Removing substance names does not change decoding.** The name matcher flagged 15,223 of the 153,852 interoceptive sentences in the eight-class sample (9.9%). Only 2,055 of them (3.2% of 63,646) were in an interoceptive domain; the rest were in outlier or non-interoceptive topics. 8,670 reports lost at least one sentence, and 321 (1.5%) lost all their domain sentences and dropped out. Removal was highest for opioids (14.0% of sentences), depressants (13.4%) and stimulants (12.5%) (`mask_removal_summary.csv`).

Masked minus same-report control: CV macro-F1 -0.001, test macro-F1 +0.005, test balanced accuracy +0.003 (`decoding_eight_class.masking_change_vs_control`). The selected feature set is unchanged; the selected estimator is gradient boosting in both masked-set variants (it has flipped between LR and GB from run to run as the data changed slightly; the two are within CV noise). Decoding therefore rests on what the sentences describe about the body, not on substance names.

The names matched most often, by number of sentences (full list in `name_match_counts.csv`): mdma 746, alcohol 684, acid 605, mushroom 528, weed 509, cigarette 478, opiate 428, cannabis 420, psychedelic 378, salvia 370, then dxm 332, lsd 312 and marijuana 308.

## Files

- `summary.csv`: the four rows above, with extra columns (test N, test accuracy, balanced accuracy / uniform chance).
- `class_counts.csv`: reports per class, unmasked and masked.
- `cv_results_<variant>.csv`: CV macro-F1, accuracy and balanced accuracy for every feature set × estimator, plus the dummy baselines.
- `classification_report_<variant>.csv`, `per_class_f1.csv`: test metrics for each class.
- `confusion_counts_<variant>.csv`, `confusion_rownorm_<variant>.csv`: test confusion matrices in display order.
- `mask_removal_summary.csv`: sentences and reports removed by masking, per class.
- `name_vocabulary.csv`: the normalised name list and the source of each name.
- `name_match_counts.csv`: sentences matched per name (counts only).
- `figures/confusion_<variant>`, `figures/cv_comparison_<variant>`, `figures/class_f1_<variant>` (PNG and PDF): mainline-style figures from `intero_decoding.fig_confusion`, `fig_cv_comparison` and `fig_class_f1`.
- `run_info.json`: command, settings, vocabulary size and run time.

No sentence text, title or quoted content is written to any output.

## Caveats

- Masking is lexical. Names that are misspelled beyond the variants in the Erowid substance fields, or slang left out on purpose, can survive: single letters such as "e", "x" and "k", "speed" (to protect "my heart started to speed up"), and "pot". The stop list errs towards keeping body sentences, so masking is somewhat conservative, not exhaustive.
- Per the brief, only interoceptive sentences are masked. The score summaries still include non-interoceptive sentences that name a drug. Those sentences contribute only their interoceptive probability, never their words.
- Topic assignments come from the unmasked BERTopic model. Masking removes sentences but does not refit topics.
- Each variant uses a single 80/20 split, with no confidence intervals on the test values. CV standard deviations (0.005 to 0.010) are of the same size as the masked-versus-control differences.
- The eight-class N (21,134) is not the 13-group N (21,039, which also drops Ibogaine below 300 reports) and is not one of the three `drug_class` populations. State which population when quoting.
- Quote from `registry/numbers.json` (`decoding_eight_class`), not from this README.
