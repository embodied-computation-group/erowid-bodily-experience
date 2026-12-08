# results/mediation

Outputs of `src/analysis/mediation/mediation.R` (method and limits: `src/analysis/mediation/README.md`). Regenerate, do not edit. Numbers quoted in the paper go through `compute_manuscript_numbers.py`.

All CIs are nonparametric bootstrap percentile 95% CIs (1,000 draws, iseed 42, 8 snow workers). Probit effects are on the latent-response scale; model 4 is in probability units. Exposure and mediators are z-scored on the analysed sample (n = 11,953 reports).

| File | Contents |
|---|---|
| `summary.json` | primary model: n, Difficult/Positive Ns, per-class Ns, a, b, c, indirect, total, proportion mediated, dCan, Cannabinoid via cardiac and via cardiac and anxiety (est, se, CI, p); key quantities of every check; versions; run times |
| `model_primary_summary.txt` | lavaan summary of the primary WLSMV fit, then its bootstrap CIs |
| `model1_primary_anxiety_probit.csv` | 1, primary: cardiac -> anxiety -> Difficult, probit, class-adjusted |
| `model2_paranoia_probit.csv` | 2, paranoia as the single mediator |
| `model3_parallel_probit.csv` | 3, anxiety and paranoia in parallel (exploratory model A) |
| `model4_linear_probability.csv` | 4, primary as a linear probability model (ML) |
| `model5_cannabinoid_only.csv` | 5, Cannabinoid reports only |
| `model6_groups_cannabinoid_vs_stimulant.csv` | 6, Cannabinoid vs Stimulant: group-specific paths and effects, and their differences |
| `model6_groups_equal_paths_test.csv` | 6, scaled chi-square difference test, a, b, c equal across the two groups |
| `model7_direction_forward_vs_reverse.csv` | 7, forward (= model 1) and reverse (anxiety -> cardiac -> Difficult) models; both saturated |

CSV columns: `label, est, se, ci.lower, ci.upper, pvalue, ci_type, model, n, lhs, op, rhs, group, n_boot`. Unlabelled paths (class dummies) are labelled `lhs~rhs`; `se` is the bootstrap SD; `n_boot` is the number of successful draws.
