# Difficulty contrast: sensitivity to the group definition

Sensitivity analysis. Asks whether the cardiac result in Fig. 4a/b survives two restrictions of the difficult/positive grouping. The first drops the medical tags (Health Problems, Overdose). The second drops reports that carry both a difficult tag and a positive tag.

**Numbers to quote come from `registry/numbers.json`, section `difficulty_sensitivity`** (pooled Fig. 4a d per domain: `difficulty_domains.pooled_cohens_d`). Values below are rounded copies.

## Command

```bash
.venv/Scripts/python.exe src/analysis/revision/difficulty_sensitivity.py
```

Runtime is about 1 minute. The script stops before running any variant if the mainline reproduction fails.

## Inputs

- `results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet`. Read through the mainline `load_data()` in `src/visualization/difficulty_domain_deepdive.py`, which is imported unchanged.
- `src/core/style.py::DIFFICULTY_CATS`, `MIN_N`, palettes and orders.
- `registry/numbers.json` (`difficulty` keys), used for cross-checks only. Nothing is written to it.

Population: the 29,040 topic-population reports inside the taxonomy (Excluded reports dropped). A report's domain share is its sentences in that domain divided by all of its topic-assigned sentences, non-interoceptive topics included. Pooled contrasts include Other. Within-class contrasts cover the eight analysed classes. Statistics: two-sided Welch t-tests, pooled-SD Cohen's d with the repo's approximate CI, and BH-FDR. The FDR family is the 10 domains for pooled contrasts and all 80 class-by-domain cells for within-class contrasts (each rule is corrected separately). Cells with n < 30 in either group are not tested; no cell fell below that under any rule.

## Rules

| Rule | Difficult | Positive | Dropped |
|---|---|---|---|
| mainline | any of 5 difficult tags | any of 3 positive tags, no difficult tag | none (mixed go to difficult) |
| A_psych | Difficult Experiences, Bad Trips or Train Wrecks & Trip Disasters | as mainline | reports whose only difficult tags are Health Problems/Overdose (dropped even if they also carry a positive tag) |
| B_nomixed | mainline tags, no positive tag | as mainline | reports with both a difficult and a positive tag |
| C_both | psychological tags, no positive tag | as mainline | both of the above |

## Mainline reproduction (all checks pass)

- Labels match `load_data().difficulty` for every report.
- 7,863 difficult and 5,260 positive reports (`difficulty.n_per_group_mainline`).
- Cardiac mean share 9.94% vs 4.29% (`difficulty_domains.mean_share_*`).
- Within-class cardiac d equals Fig. 4b: cannabinoid 0.602, stimulant 0.458, depressant 0.158 (q = 0.061).
- 755 mixed reports. Variant B gives 7,108 / 5,260, matching `difficulty.n_per_group_mixed_excluded`.

## Findings

**The cardiac result holds under every restriction.** Under all four rules the pooled cardiac d stays between 0.27 and 0.30, every class has a positive cardiac d, and seven or eight of the eight classes survive FDR.

| Rule | n difficult | n positive | Cardiac % (D vs P) | Pooled cardiac d [95% CI] | Classes d > 0 | Classes FDR-sig | Class d range | Cells sig / 80 |
|---|---|---|---|---|---|---|---|---|
| mainline | 7,863 | 5,260 | 9.94 vs 4.29 | 0.289 [0.254, 0.324] | 8/8 | 7 | 0.16–0.60 | 26 |
| A_psych | 6,411 | 5,260 | 9.39 vs 4.29 | 0.273 [0.236, 0.310] | 8/8 | 8 | 0.18–0.60 | 23 |
| B_nomixed | 7,108 | 5,260 | 10.24 vs 4.29 | 0.303 [0.268, 0.339] | 8/8 | 7 | 0.14–0.63 | 27 |
| C_both | 5,767 | 5,260 | 9.68 vs 4.29 | 0.288 [0.250, 0.326] | 8/8 | 7 | 0.17–0.63 | 22 |

- **Variant A** removes 1,452 reports (18.5% of the mainline difficult group). 111 of them also carried a positive tag. The share removed is highest in stimulant (39%), opioid (36%), empathogen (30%) and depressant (27%) reports, and lowest in psychedelic (10%) reports. The pooled cardiac d falls by 0.016 (0.289 to 0.273) and the cardiac shift from 5.7 to 5.1 percentage points. Within classes, cardiac d changes by at most 0.03: empathogen goes from 0.24 to 0.21 (q = 0.048) and depressant from 0.16 to 0.19. Depressant now survives FDR (q = 0.043), so 8 of 8 classes are significant.
- **Variant B** removes the 755 mixed reports, 427 of them psychedelic. The cardiac effect gets slightly stronger: pooled d 0.303, cannabinoid d 0.63. Depressant stays non-significant (d = 0.145, q = 0.10).
- **Variant C** leaves 5,767 difficult reports (26.7% removed). Pooled cardiac d is 0.288, essentially the mainline value. All classes are positive and 7 survive FDR; depressant is the exception (d = 0.17, q = 0.088).
- Per-class cardiac d and q under each rule are in `cardiac_d_by_class_and_rule.csv`. Stimulant d is 0.45–0.47 under every rule. Cannabinoid d is 0.60–0.63 and remains the largest effect under every rule.
- The other domains change little. Pooled GI d is 0.16–0.18 and pain d is 0.09–0.12. Somatosensory d is −0.08 to −0.12, and shrinks when the medical tags are dropped. Thermoregulatory d moves from −0.02 to about 0 under A and C.

## Files

| File | Content |
|---|---|
| `summary.csv` | One row per rule: Ns, cardiac means, pooled cardiac d/CI/q, classes positive/significant, class d range, cells significant |
| `pooled_domain_contrast_all_rules.csv` | Pooled means with 95% CI, shift, d with CI, p and q for 10 domains × 4 rules |
| `within_class_d_all_rules.csv` | 8 classes × 10 domains × 4 rules: Ns, means, d with CI, p, q |
| `within_class_matrix_<rule>.csv` | Wide 8 × 10 d and q matrix per rule, in display order |
| `cardiac_d_by_class_and_rule.csv` | Cardiac d and q per class under each rule |
| `group_counts_by_rule.csv` | n difficult / positive per class (plus Other and ALL) per rule |
| `reports_removed_by_rule.csv` | Reports removed relative to mainline per class, split by reason |
| `fig_cardiac_d_by_rule.png/.pdf` | Cardiac d with 95% CI per class (display order) and pooled, four rules side by side; open marker means q ≥ 0.05 |
| `fig_heatmap_within_class_A_psych.png/.pdf` | Variant A within-class d heatmap in the style of Fig. 4b |
| `fig_heatmap_within_class_mainline.png/.pdf` | Same layout for the mainline rule, for side-by-side comparison |

No output contains report text, titles or tag lists. The script asserts that no table has a `sentence`, `title`, `text` or `categories` column.

## Caveats

- The pooled cardiac d here (0.289) is the **domain-level** contrast behind Fig. 4a (`difficulty_domains.pooled_cohens_d.cardiac`). It is not the heart-rate topic (T0) contrast (`effect_sizes.heart_rate_difficult_vs_positive`, d = 0.282).
- Variant A keeps the positive group unchanged. The 111 reports tagged medical-only plus positive are dropped rather than moved to positive, as the brief specifies.
- The FDR family size (80 cells) is the same under every rule, but the p-values change with the groups. A cell moving across q = 0.05 (depressant: 0.061 to 0.043 to 0.100 to 0.088) is a threshold effect, not a change in direction.
- The CIs on d use the normal approximation in `_cohens_d_ci`. Group means use a normal-approximation CI on per-report shares, as in Fig. 4a.
- Groups are not adjusted for drug class, route or dose. The pooled contrast includes Other, and the class mix differs between groups (psychedelics make up 48% of the positive group).
