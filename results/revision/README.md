# Sensitivity and robustness analyses

Local-only sensitivity and robustness analyses of the main results. Each folder has its
own README with the
exact command, inputs, findings and caveats. Scripts live in `src/analysis/revision/`; each
reproduces the mainline tables it varies (asserted) before computing the variant. No mainline
file, `registry/numbers.json` or anything under `results/` outside this folder was changed.
No API calls, no refits, no raw Erowid text in any output.

**Every folder here uses the final drug-class taxonomy**; its class Ns match `numbers.json`.

**Quote numbers from `registry/numbers.json`, not from these READMEs.** The
registry has a section per analysis (`decoding_eight_class`, `difficulty_sensitivity`,
`length_adjustment`, `covariates`, `reference_profiles`, `denominator_sensitivity`,
`nondrug_reference`, `cardiac_contrasts`), each cross-checked against these output files and
against the mainline values, so a stale output fails the registry run.

| Folder | Question | Answer |
|---|---|---|
| `difficulty_sensitivity/` | Is the cardiac-difficulty result circular because Health Problems and Overdose tags are bodily? | No. Removing reports whose only difficult tags are those two drops 1,452 of 7,863 Difficult reports; cardiac d stays positive in all 8 classes under every rule (pooled d 0.27 to 0.30; cannabinoid 0.60 to 0.63; stimulant 0.45 to 0.47). Depressant is the only class whose q crosses 0.05 between rules. Mixed-excluded rule also done. |
| `reference_profiles/` | Pooled-mean deviations hide shared effects; psychedelics are a large share of the pool | Psychedelics are 42.5% of the pool. The pooled and unweighted reference vectors differ by at most 0.54 pp per domain, so no cell moves more than that; no class changes its top domain and no cell of 0.5 pp or more flips sign. Psychedelic is the least distinctive class under every reference (RMS 0.86 pooled, 1.14 unweighted) but not flat. Leave-one-out is a pure rescaling. |
| `nondrug_reference/` | A no-drug reference from the excluded dream and meditation reports | Topic assignment blocked: the saved BERTopic models were serialised without UMAP and HDBSCAN. Rate only: non-drug reports (624) 9.40% pooled, above Psychedelic (8.06%) and Dissociative (8.78%), below the other six classes. |
| `length_outliers_subacute/` | Are class rates driven by report length; do psychedelic sentences become outliers; are the fatigue increments subacute content? | Length dilutes the rate (doubling length multiplies it by 0.87) but psychedelics stay lowest after adjustment (8.99%; Dissociative 9.04% with overlapping CI); headline domain d values move by at most 0.007. Psychedelic sentences are outliers at OR 1.03. Removing subacute-tagged reports attenuates stimulant and empathogen fatigue (d 0.15 to 0.14; 0.15 to 0.12) without removing it; no cell with \|d\| >= 0.10 flips. |
| `covariates/` | Gender, route, year and class-adjusted social setting | Gender effects small; the raw female cardiac excess vanishes with class control; cardiac difficulty effect present in both genders, interaction n.s. Route: cannabinoid respiratory flips sign (+2.8 to -2.2 pp) and dissociative respiratory (+5.0 to -0.5 pp, salvia is smoked); all cardiac cells stable. Cannabis cardiac difficulty contrast holds for oral (d 0.54) and smoked (0.64). It shrinks over publication year (d 0.74 to 0.41). Social setting: 6 of 8 differences survive adjustment; pain and hunger drop out. |
| `decoding/` | Decoding mixes drugs and classes; could names in bodily sentences drive it? | Eight-class decoding (main text): test macro-F1 0.305 vs chance 0.124 (2.46x), weaker relative to chance than the 13-group decoding (3.03x) because named psychedelics are pooled. Masking substance names (15,223 sentences) changes macro-F1 by under 0.005 against the same-report control. Largest confusions: depressant as opioid, deliriant or stimulant; empathogen and cannabinoid as psychedelic. |
| `substance_table/` | Full substance-to-class table; Other composition; Fig. 1b names | 140 mapped keys cover 33,679 eight-class reports; Other 5,807; Excluded 923. |
| `cardiac_appraisal4/` | Does the Fig. 5 appraisal result hold when "unpleasant" is offered beside "threatening"? | Script `cardiac_appraisal4_sensitivity.py`. Registry section `cardiac_appraisal4`. Pooled threat 41% (three-level) vs 32% (four-level strict) vs 48% (threatening + unpleasant); Positive-to-Difficult rise holds in all three; dissociative loses FDR only under the strict definition. |
| `denominator_sensitivity/` | Why are non-interoceptive topics in the denominator? | Both denominators agree (r 0.97 over 80 cells); 6 of 8 classes keep their top domain (Empathogen pain -> thermoregulatory, Depressant vestibular -> fatigue); headline cells keep their sign. Depressants change character: low everywhere under mainline, a fatigue-hunger profile under the interoceptive-only denominator, because they have the fewest domain sentences. Difficulty rank order unchanged; no cardiac cell changes significance. |

## Cardiac sentence coding run and Fig. 5

`cardiac_subcoding/cardiac_codes.parquet` is the tracked, text-free export of the completed
cardiac subcoding run (design and prompt: `src/analysis/revision/paid_runs/stage_cardiac.py` and `prompts.py`). One row
per request (8,068): `exp_id, sentence_id, drug_class, topic, direction, appraisal, not_cardiac,
parse_status`. No sentence text and no raw model output. It is built from the gitignored staging
folder (`data/processed/paid_run_staging/cardiac/parsed.parquet` + `manifest.parquet`), so only
the export step needs that folder; the figure reads the tracked export.

Fig. 5 ("What the heart says") draws from it: (a) method schematic with an illustrative (not corpus)
example and the code definitions, (b) direction x appraisal composition, (c) per-class
increased-rate share versus threatening-appraisal share, (d) threatening share in positive versus
difficult reports per class (mainline difficult-dominant rule, Fisher exact, BH-FDR over the
classes with at least 30 sentences per group). Outputs go to `figures/fig5_cardiac.*`
with the CSV and legend sidecars. Their numbers are in `numbers.json` (section `cardiac`;
fig5_cardiac.py asserts against it).

Two further sidecars back the reading of panel c (threat is not a proxy for acceleration) and are
not drawn: `fig5_cardiac_appraisal_model.csv` (sentence-level logistic regression of threatening vs
other appraisal on drug class + direction, reference Psychedelic and increased, cluster-robust SEs by
report; Wald block tests for class, direction and a class x direction interaction model) and
`fig5_cardiac_increased_only.csv` (threatening share per class among increased-rate sentences, Wilson
95% CI).

`cardiac_subcoding/positive_contrast.csv` (`cardiac_positive_contrast.py`)
compares classes inside one difficulty group: Cannabinoid vs Stimulant and Cannabinoid vs the
other seven analysed classes pooled, within Positive and within Difficult reports. Fisher's exact
test plus a logistic regression with standard errors clustered by report; counts asserted against
the Fig. 5d sidecar. Registry section `cardiac_contrasts`.

```bash
.venv/Scripts/python.exe src/analysis/revision/cardiac_subcoding_export.py   # staging -> tracked export
.venv/Scripts/python.exe src/visualization/manuscript/fig5_cardiac.py         # figure, CSVs, legend
.venv/Scripts/python.exe src/analysis/revision/cardiac_positive_contrast.py   # class contrasts within difficulty groups
```
