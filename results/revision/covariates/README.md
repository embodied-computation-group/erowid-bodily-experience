# Covariate checks (gender, route, year, social setting)

**Numbers to quote come from `registry/numbers.json`, section `covariates`.** Values below are rounded copies. The taxonomy change moved salvia to Dissociative, which changes the dissociative route mix and its respiratory result.

**Command** (repo root, about 20 s):

```bash
.venv/Scripts/python.exe src/analysis/revision/covariates.py
```

**Inputs:** `results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet` (text columns are never loaded), `.../topic_summary.csv` (topic top-words, used only for labels), `figures/fig3_deviations_pp.csv`, `fig3_cohens_d.csv` and `fig4_social_domain_means.csv` (unadjusted mainline references). `data/reports.parquet` was not needed: every topic-population report is in the sentence table.

**Definitions.** These match the mainline. A domain share is the number of a report's sentences in that domain divided by its sentences with topic != -1. Length is log(number of topic-assigned sentences). Difficulty and social groups use the mainline rules (`_assign_difficulty` and `_assign_social`). Every OLS model uses HC3 robust SEs. Adjusted means are average marginal predictions: each report keeps its own covariates and the group of interest is set to each level in turn. FDR is Benjamini-Hochberg over the ten domains.

**Population check before modelling** (`00_group_size_check.csv`, asserted in code): all reproduced exactly. Topic population 29,040 (Excluded reports dropped); eight classes 25,424; difficult 7,863 / positive 5,260; alone 9,059 / small group 9,800 / large/public 1,675. The unadjusted class deviations reproduce `fig3_deviations_pp.csv` and the unadjusted setting means reproduce `fig4_social_domain_means.csv`. Both checks are asserted.

**Route coding.** The route is the first entry of `dose_methods`, grouped as follows: oral; smoked/vaporized/inhaled; insufflated; injected (IV, IM, plus SC, n = 10); other/unknown (sublingual, buccal, rectal, transdermal, ocular, vaginal, none). The full mapping is in `B1_first_method_to_route_map.csv`.

---

## A. Gender

**A1. Split per class** (`A1_gender_by_class.csv`). In the eight-class population, 78.8% of reports are male, 15.7% female and 5.5% unspecified, so women write 16.6% of reports with a stated gender. The female share is highest for empathogens (33.0% of M+F) and stimulants (23.5%), and lowest for dissociatives (12.3%), psychedelics (13.4%) and deliriants (15.8%).

**A2. Domain shares by gender** (`A2_domain_by_gender.csv`; 3,990 F vs 20,039 M, eight classes). Two domains differ at q < 0.05. Women have more pain (+2.12 pp, d = 0.10, q < 0.001) and more cardiac content (+1.20 pp, d = 0.07, q < 0.001). All effects are small (|d| <= 0.10). Adding class dummies and length removes the cardiac difference (+0.56 pp, q = 0.26), so it reflects the over-representation of women among stimulant and empathogen reports. Pain survives (+1.69 pp, q < 0.001). Per topic (`A2_top10_topics_by_gender.csv`, ten largest interoceptive topics), four differ at q < 0.05, again with small effects. Women have more T0 heart rate (d = 0.07) and T5 pain (d = 0.06). Men have more T10 smoke/lungs/pipe (d = -0.06) and T1 nausea (d = -0.05).

**A3. Gender x difficulty on cardiac** (`A3_*`; n = 12,475 M/F reports in the difficulty population, all nine classes; OLS cardiac ~ difficult x female + class + log length). Difficult reports carry more cardiac content in both genders: +4.83 pp in men (95% CI 4.11 to 5.55) and +6.25 pp in women (4.74 to 7.77). The interaction is +1.43 pp (CI -0.23 to 3.09, p = 0.092), not significant. Raw d (difficult minus positive) is 0.28 in men and 0.35 in women. Gender does not explain the cardiac difficulty effect, and the effect does not differ reliably by gender.

## B. Route of administration

**B1. Route per class** (`B1_route_by_class.csv`, % of reports). Oral is the most common route overall (63.3%). The classes differ sharply:

| | oral | smoked/vap/inh | insufflated | injected | other |
|---|---|---|---|---|---|
| Cannabinoid | 34.7 | **60.1** | 1.7 | 0.1 | 3.4 |
| Dissociative | 25.0 | **55.0** | 11.2 | 3.0 | 5.8 |
| Stimulant | 45.7 | 11.0 | **29.9** | 3.7 | 9.6 |
| Psychedelic | 74.0 | 12.2 | 5.4 | 0.8 | 7.5 |
| Opioid | 59.3 | 4.5 | 13.5 | **9.2** | 13.4 |
| Empathogen / Deliriant / Depressant | 85.3 to 92.4 | 3.6 to 4.0 | 0.4 to 4.3 | 0.3 to 1.0 | 2.8 to 6.0 |

Dissociative is mostly smoked because it includes salvia.

**B2. Route-adjusted class profiles** (`B2_route_adjusted_class_profiles.csv`, wide table `B2_route_adjusted_deviations_pp_wide.csv`, figure `B2_route_adjusted_vs_unadjusted.*`). Each domain is modelled as share ~ class + route + log length, eight classes. Adjusted class margins are expressed as pp deviations from their N-weighted mean, the same centring as fig3. A length-only model is included as a stepping stone; length alone moves no cell by more than 0.40 pp. Route matters for one domain:

- **Respiratory is route-driven** (route F = 283, the largest of any domain). With route adjusted, **cannabinoid respiratory changes sign, from +2.82 to -2.18 pp, and dissociative respiratory from +5.01 to -0.54 pp**. Their unadjusted excess is smoking. The other respiratory cells move toward zero: stimulant +2.65 -> +1.16, empathogen -3.96 -> -1.19, depressant -3.11 -> -0.36, deliriant -4.93 -> -1.63, opioid -2.44 -> -1.15; psychedelic goes from -0.38 to +1.02.
- **GI**: dissociative -5.09 -> -3.26 pp and deliriant +6.46 -> +5.21 pp. Both keep their sign and stay the largest GI deviations.
- **Every cardiac cell is stable** (shift <= 0.54 pp). Stimulant cardiac goes from +6.94 to +6.80 pp and cannabinoid cardiac from +5.78 to +5.32 pp. Outside respiratory and GI, the largest headline-cell shift is 1.03 pp (dissociative hunger/thirst, -2.65 -> -1.62), with no sign changes.
- Flag tally over the 39 headline cells (fig3 |d| >= 0.10): 10 flagged (shift > 1 pp or sign change). Seven are respiratory, two GI, one hunger/thirst; two (cannabinoid and dissociative respiratory) change sign. Seven sign changes occur among non-headline cells, all under 1.4 pp; five are cannabinoid.

**B3. Cannabis route and difficulty on cardiac** (`B3_*`; cannabinoid reports in the difficulty population, oral vs smoked/vap/inh, n = 1,288). The cardiac difficulty contrast is large for both routes. Oral: d = 0.54 (0.34 to 0.74). Smoked: d = 0.64 (0.48 to 0.79). OLS (cardiac ~ difficult x smoked + log length) gives a difficult effect of +12.1 pp oral and +16.7 pp smoked. The interaction is +4.7 pp (CI -0.1 to 9.4, p = 0.055). Smoked difficult reports lean slightly more cardiac, but the cannabis cardiac-difficulty link does not depend on route.

## C. Year (cannabis, brief)

(`C_*`; cannabinoid reports in the difficulty population. Publication year comes from `published`. The `year` column is the year of the experience, run as a sensitivity check.) The difficulty contrast holds in every publication-year tertile but shrinks over time:

| Publication years | n diff / pos | cardiac difficult | cardiac positive | d |
|---|---|---|---|---|
| 2000 to 2007 | 332 / 131 | 22.8% | 2.3% | 0.74 |
| 2008 to 2018 | 353 / 100 | 20.3% | 3.0% | 0.63 |
| 2019 to 2026 | 276 / 153 | 15.2% | 5.7% | 0.41 |

OLS cardiac ~ difficult x year (decades, centred at 2010; n = 1,345, no length term, as specified) gives a difficult effect of +17.7 pp at 2010 and an interaction of -6.6 pp per decade (CI -9.7 to -3.5, p < 0.001). Positive reports gain about +2.2 pp per decade. Experience year gives the same picture (interaction -5.3 pp per decade, p = 0.001). The contrast is present and significant in the most recent tertile, but about half the size it was in the 2000s.

## D. Social setting, adjusted

(`D_social_setting_adjusted.csv`, figure `D_social_adjusted_vs_unadjusted.*`; n = 20,534. Each domain is modelled as share ~ setting + class (nine, including Other) + route + log length. Adjusted setting means have 95% CIs. The robust joint F-test for setting is FDR-corrected over ten domains.) To separate the effect of the covariates from the switch to robust SEs, the unadjusted HC3 test is also reported.

**Six of the eight mainline setting differences survive adjustment:**

| Domain | mainline q | adjusted F, q | survives | pattern after adjustment |
|---|---|---|---|---|
| Somatosensory | < 0.001 | 3.82, 0.036 | yes | small group highest; range 1.35 -> 0.87 pp |
| Pain | 0.034 | 1.40, 0.25 | **no** | the robust unadjusted test already gives q = 0.057 |
| Cardiac | 0.012 | 4.29, 0.027 | yes | alone highest, large/public lowest; range 1.10 -> 0.99 pp |
| Respiratory | < 0.001 | 5.47, 0.018 | yes, weakened | range 3.72 -> 1.53 pp; the small-group peak disappears (alone now highest); large/public still lowest |
| Thermoregulatory | < 0.001 | 4.93, 0.018 | yes | rises with group size; range 1.86 -> 1.17 pp |
| Fatigue | < 0.001 | 7.16, 0.008 | yes | large/public highest, small group lowest; range 2.27 -> 1.37 pp |
| Vestibular | 0.020 | 5.07, 0.018 | yes | large/public highest, alone lowest |
| Hunger/thirst | < 0.001 | 2.31, 0.11 | **no** | |

GI (mainline q = 0.33) reaches adjusted q = 0.059; urogenital stays non-significant.

An earlier (pre-taxonomy) exploratory decomposition, not saved and not rerun, attributed most of the respiratory shrinkage to route (small groups smoke more) and the large/public excess in thermoregulation and hunger to class (empathogens are over-represented in large/public reports).

---

## Caveats

- Route is the first listed dose method, which can belong to a co-substance in polydrug reports. Sublingual and buccal are coded "other", following the brief, even though many blotter-LSD reports use sublingual.
- Cannabis is 60% smoked and dissociatives 55%, so their route-adjusted margins assume a route mix these classes rarely have. Read the respiratory sign changes as "the respiratory excess is the smoking route", not as these classes being low in respiratory content.
- Gender is self-reported in Erowid metadata, and women are a minority (16%), so female-specific CIs are about twice as wide.
- Every model is OLS on report-level proportions with HC3 SEs, which fits the mainline's mean-share framing. No zero-inflated or fractional model was fitted.
- The topic labels in `A2_top10_topics_by_gender.csv` are BERTopic top words, not report text. No output contains sentence, title or report text (the export helper refuses those columns).
