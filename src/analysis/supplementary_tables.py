"""Render Supplementary Tables 1-6 from the numbers registry.

Every value is read from `registry/numbers.json` through `N()`, which records
the registry keys each table uses; nothing is typed by hand.  Each table is
returned as a markdown block (title line, one or more pipe tables, legend).

Usage (repo root, project venv):
    .venv/Scripts/python.exe src/analysis/supplementary_tables.py
    .venv/Scripts/python.exe src/analysis/supplementary_tables.py --out DIR

Writes supplementary_table_1.md ... supplementary_table_6.md to
results/supplementary_tables/ (or DIR).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import DOMAIN_LABELS, DRUG_CLASS_ORDER, DRUG_CLASS_ORDER_ALL  # noqa: E402

NUMBERS_JSON = _root / "registry" / "numbers.json"
DEFAULT_OUT = _root / "results" / "supplementary_tables"

MINUS = "−"
EN = "–"

# --------------------------------------------------------------------------
# numbers registry access (records every key used, per item)
# --------------------------------------------------------------------------

_NUM = json.loads(NUMBERS_JSON.read_text(encoding="utf-8"))
KEYS_USED: dict[str, list[str]] = {}
_current_item = ["-"]


def N(path: str):
    """Value of a numbers.json entry, e.g. N('covariates.social_n_model')."""
    section, key = path.split(".", 1)
    entry = _NUM[section][key]
    used = KEYS_USED.setdefault(_current_item[0], [])
    if path not in used:
        used.append(path)
    return entry["value"]


def item(name: str) -> None:
    _current_item[0] = name


# --------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------

def signed(x: float, nd: int) -> str:
    s = f"{abs(x):.{nd}f}"
    if round(x, nd) == 0:
        return s
    return (MINUS if x < 0 else "+") + s


def num(x: float, nd: int) -> str:
    s = f"{abs(x):.{nd}f}"
    return (MINUS + s) if x < 0 and round(x, nd) != 0 else s


def d2(x: float) -> str:
    return num(x, 2)


def pct(share: float) -> str:
    """A 0-1 share as a percentage, one decimal."""
    return num(100 * share, 1)


def ci(lo: float, hi: float, f=d2) -> str:
    """Interval; written with 'to' when a bound is negative (no '-0.2--0.1')."""
    a, b = f(lo), f(hi)
    if a.startswith(MINUS) or b.startswith(MINUS):
        return f"{a} to {b}"
    return f"{a}{EN}{b}"


def est_ci(e: dict, f=d2) -> str:
    return f"{f(e['est'])} ({ci(e['ci'][0], e['ci'][1], f)})"


def intc(n: int) -> str:
    return f"{int(n):,}"


def pval(p: float) -> str:
    """P or q value: two significant digits; scientific below 0.001."""
    if p == 0:
        return "< 0.001"          # z-test p that underflowed to zero
    if p >= 0.001:
        r = float(f"{p:.2g}")
        return f"{r:.{max(2, 1 - math.floor(math.log10(r)))}f}"
    mant, exp = f"{p:.1e}".split("e")
    return f"{mant} × 10^{MINUS}{int(exp[1:])}^"


def dom(key: str) -> str:
    return DOMAIN_LABELS[key].lower()


def join_and(items: list[str]) -> str:
    """'a, b and c'; serial comma when an item itself contains 'and'."""
    if len(items) <= 2:
        return " and ".join(items)
    serial = "," if any(" and " in i for i in items) else ""
    return ", ".join(items[:-1]) + f"{serial} and " + items[-1]


def md_table(header: list[str], rows: list[list[str]], widths: list[int],
             align: list[str] | None = None) -> str:
    """Pipe table with relative column widths (separator longer than 72 chars,
    so pandoc wraps cells and honours the dash proportions)."""
    align = align or ["l"] + ["r"] * (len(header) - 1)
    total = 110
    seps = []
    for w, a in zip(widths, align):
        n = max(3, round(total * w / sum(widths)))
        if a == "l":
            seps.append(":" + "-" * (n - 1))
        elif a == "r":
            seps.append("-" * (n - 1) + ":")
        else:
            seps.append(":" + "-" * (n - 2) + ":")
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(seps) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def table_block(number: int, title: str, parts: list[tuple[str, str]], legend: str) -> str:
    """Title line, one or more (panel label, table) pairs, legend paragraph."""
    out = [f"## Supplementary Table {number}. {title}", ""]
    for label, tab in parts:
        if label:
            out += [f"**{label}**", ""]
        out += [tab, ""]
    out += [legend.strip(), ""]
    return "\n".join(out)


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------

TYPOLOGY_LABELS = {
    "general_drug_effect": "General drug effect without a bodily signal",
    "other_person_measurement_knowledge": "Another person's body, a measurement or medical knowledge",
    "other_sense_motor_body_image": "Other senses, motor control or body image",
    "behaviour_event": "Bodily event or behaviour (e.g. vomiting, sleep) without a felt sensation",
    "emotion_metaphor": "Emotion or metaphor",
    "borderline": "Borderline",
}

TOPIC_STATUS_LABELS = [
    ("interoceptive_topic", "Interoceptive topic"),
    ("non_interoceptive_topic", "Non-interoceptive topic"),
    ("outlier", "Clustering outlier"),
    ("non_interoceptive_or_outlier", "Non-interoceptive topic or outlier"),
    ("all_classifier_positive", "All classifier-positive"),
]


def gen_table1() -> str:
    item("Supplementary Table 1")
    counts = N("human_validation.error_typology_counts")
    shares = N("human_validation.error_typology_shares")
    counts_i = N("human_validation.error_typology_counts_interoceptive_topic")
    shares_i = N("human_validation.error_typology_shares_interoceptive_topic")
    n_all, n_int = sum(counts.values()), sum(counts_i.values())
    rows = [[TYPOLOGY_LABELS[k], f"{counts[k]} ({pct(shares[k])})",
             f"{counts_i[k]} ({pct(shares_i[k])})"] for k in TYPOLOGY_LABELS]
    rows.append(["Total", f"{n_all} (100.0)", f"{n_int} (100.0)"])
    tab_a = md_table(["Error category", f"All errors, *n* (%)",
                      "In interoceptive topics, *n* (%)"], rows, [5, 2, 2])

    prec = N("human_validation.precision_by_topic_status")
    assert prec["all_classifier_positive"]["n"] - prec["all_classifier_positive"]["n_human_pos"] == n_all
    assert prec["interoceptive_topic"]["n"] - prec["interoceptive_topic"]["n_human_pos"] == n_int
    rows_b = []
    for key, label in TOPIC_STATUS_LABELS:
        r = prec[key]
        rows_b.append([label, intc(r["n"]), intc(r["n_human_pos"]),
                       est_ci(r["precision"]), est_ci(r["precision_weighted"])])
    tab_b = md_table(["Topic status of the sentence", "*n*", "Human-positive, *n*",
                      "Precision (95% CI)", "Design-weighted precision (95% CI)"],
                     rows_b, [4, 1, 2, 3, 3])

    fisher = N("human_validation.precision_topic_status_fisher")
    legend = (
        f"**a**, Classifier-positive sentences (score ≥ {N('classification.threshold'):.2f}) that the adjudicated human label "
        f"judged not interoceptive (*n* = {n_all}), by error category, overall and among those "
        f"that topic curation retained in interoceptive topics (*n* = {n_int}). Categories were "
        f"assigned in a first pass with an AI assistant and are descriptive. **b**, Precision "
        f"(share judged interoceptive by the raters) of classifier-positive sentences by their "
        f"status in the reduced topic model. Design weights scale each sampling stratum to its "
        f"corpus size; 95% CIs are percentile bootstrap intervals with items resampled within "
        f"strata. Interoceptive topics versus the rest: odds ratio "
        f"{d2(fisher['odds_ratio'])}, Fisher's exact *P* = {pval(fisher['p'])} (unweighted counts)."
    )
    return table_block(1, "Classifier errors against human labels",
                       [("a", tab_a), ("b", tab_b)], legend)


def gen_table2() -> str:
    item("Supplementary Table 2")
    n_sent = N("drug_class.n_sentences_per_class")
    n_int = N("drug_class.n_interoceptive_sentences_per_class")
    raw = N("length_adjustment.raw_rate_pct_by_class")
    adj = N("length_adjustment.adjusted_rate_pct_by_class")
    adj_ci = N("length_adjustment.adjusted_rate_ci_pct_by_class")
    rows = []
    for c in DRUG_CLASS_ORDER:
        rows.append([c, intc(n_sent[c]), intc(n_int[c]), num(raw[c], 1),
                     f"{num(adj[c], 1)} ({ci(*adj_ci[c], lambda v: num(v, 1))})"])
    tab = md_table(["Drug class", "Sentences, *n*", "Interoceptive, *n*", "Raw rate (%)",
                    "Length-adjusted rate, % (95% CI)"], rows, [3, 2, 2, 2, 4])
    coef = N("length_adjustment.nb_log_length_coefficient")
    legend = (
        f"Raw rate: interoceptive share of each class's analysis-ready sentences. "
        f"Length-adjusted rate: negative binomial regression of each report's interoceptive "
        f"sentence count with the log of its sentence count as exposure, centred log report "
        f"length as a covariate and one coefficient per class, evaluated at the mean report "
        f"length of {num(N('length_adjustment.reference_length_sentences'), 1)} sentences "
        f"(*n* = {intc(N('length_adjustment.n_reports'))} reports); 95% CIs from the model. "
        f"Longer reports had lower rates: each doubling of length multiplied the expected rate "
        f"by {N('length_adjustment.rate_multiplier_per_doubling'):.2f} "
        f"(log-length coefficient {num(coef['est'], 3)}, 95% CI {ci(*coef['ci'], lambda v: num(v, 3))}). "
        f"Raw and adjusted class rates were rank-correlated at Spearman "
        f"ρ = {N('length_adjustment.rank_raw_vs_adjusted_spearman'):.2f}. The fully local "
        f"pipeline (Qwen3.5-27B labels, Qwen3-Embedding-8B embeddings) ranked the eight classes "
        f"alike (Spearman ρ = {N('robustness.drug_class_rank_correlation_rho'):.2f} with the "
        f"raw rates)."
    )
    return table_block(2, "Interoceptive sentence rates, raw and length-adjusted",
                       [("", tab)], legend)


def gen_table3() -> str:
    item("Supplementary Table 3")
    route = N("covariates.route_pct_by_class")
    resp = N("covariates.respiratory_deviation_pp")
    card = N("covariates.cardiac_deviation_pp")
    rows = []
    for c in DRUG_CLASS_ORDER:
        rows.append([c, num(route[c]["oral"], 1), num(route[c]["smoked_vaporized_inhaled"], 1),
                     signed(resp[c]["unadjusted"], 1), signed(resp[c]["route_adjusted"], 1),
                     signed(card[c]["unadjusted"], 1), signed(card[c]["route_adjusted"], 1)])
    tab_a = md_table(["Drug class", "Oral (%)", "Smoked or inhaled (%)",
                      "Respiratory, unadjusted (pp)", "Respiratory, adjusted (pp)",
                      "Cardiac, unadjusted (pp)", "Cardiac, adjusted (pp)"],
                     rows, [3, 2, 2, 3, 3, 3, 3])

    by_route = N("covariates.cannabis_cardiac_d_by_route")
    by_year = N("covariates.cannabis_cardiac_d_by_publication_tertile")
    rows_b = []
    for key, label in (("oral", "Oral"), ("smoked", "Smoked or inhaled")):
        r = by_route[key]
        rows_b.append([f"Route: {label.lower()}", intc(r["n_difficult"]), intc(r["n_positive"]),
                       f"{d2(r['d'])} ({ci(*r['ci'])})", pval(r["p"])])
    for key in ("T1", "T2", "T3"):
        r = by_year[key]
        y0, y1 = r["years"]
        rows_b.append([f"Published {y0}{EN}{y1}", intc(r["n_difficult"]), intc(r["n_positive"]),
                       f"{d2(r['d'])} ({ci(*r['ci'])})", pval(r["p"])])
    tab_b = md_table(["Cannabinoid reports", "Difficult, *n*", "Positive, *n*",
                      "*d* (95% CI)", "*P*"], rows_b, [4, 2, 2, 3, 2])

    n_route = sum(by_route[k]["n_difficult"] + by_route[k]["n_positive"] for k in by_route)
    n_year = sum(by_year[k]["n_difficult"] + by_year[k]["n_positive"] for k in by_year)
    ri = N("covariates.cannabis_cardiac_route_interaction")
    yi = N("covariates.cannabis_cardiac_year_interaction")
    f1 = lambda v: num(v, 1)  # noqa: E731
    # the legend's wording below depends on these
    assert ri["p"] >= 0.05 and all(by_year[k]["p"] < 0.05 for k in by_year)
    assert yi["p"] < 0.05 and yi["est_pp"] < 0
    legend = (
        f"Route is the first listed dose method; the oral and smoked or inhaled columns give "
        f"the share of each class's topic-population reports. **a**, Class deviation from the "
        f"pooled mean in percentage points (pp; as in Fig. 3), before and after adjusting the "
        f"domain share for route (oral, smoked or inhaled, insufflated, injected, other or "
        f"unknown) and log report length. Route explained more variance in the respiratory "
        f"domain than in any other (joint *F* = {num(N('covariates.respiratory_route_F'), 1)}). "
        f"**b**, Cardiac share in difficult minus positive cannabinoid reports (pooled-SD "
        f"Cohen's *d*, Welch's *t*-test), by route and by tertile of Erowid publication year. "
        f"The route difference was not significant (difficult × smoked interaction "
        f"{signed(ri['est_pp'], 1)} pp, 95% CI {ci(*ri['ci_pp'], f1)}, *P* = {pval(ri['p'])}; "
        f"*n* = {intc(n_route)}); the contrast weakened in later years (difficult × year "
        f"{signed(yi['est_pp'], 1)} pp per decade, 95% CI {ci(*yi['ci_pp'], f1)}, "
        f"*P* = {pval(yi['p'])}; *n* = {intc(n_year)}) but remained significant in every tertile."
    )
    return table_block(3, "Route of administration and publication year",
                       [("a", tab_a), ("b", tab_b)], legend)


RULES = [("mainline", "Main definition"), ("A_psych", "A: psychological tags only"),
         ("B_nomixed", "B: mixed reports excluded"), ("C_both", "C: A and B")]


def gen_table4() -> str:
    item("Supplementary Table 4")
    d_by = N("difficulty_sensitivity.cardiac_d_by_class_by_rule")
    q_by = N("difficulty_sensitivity.cardiac_q_by_class_by_rule")
    n_by = N("difficulty_sensitivity.n_per_group_by_rule")
    pooled = N("difficulty_sensitivity.pooled_cardiac_d_by_rule")
    n_sig = N("difficulty_sensitivity.n_classes_cardiac_fdr_significant_by_rule")
    rows = []
    for c in DRUG_CLASS_ORDER:
        rows.append([c] + [f"{d2(d_by[r][c])} ({pval(q_by[r][c])})" for r, _ in RULES])
    rows.append(["All classes, *d* (95% CI)"]
                + [f"{d2(pooled[r]['d'])} ({ci(*pooled[r]['ci'])})" for r, _ in RULES])
    rows.append(["Difficult / positive reports, *n*"]
                + [f"{intc(n_by[r]['Difficult'])} / {intc(n_by[r]['Positive'])}" for r, _ in RULES])
    rows.append(["Classes with *q* < 0.05"]
                + [f"{n_sig[r]} of {len(DRUG_CLASS_ORDER)}" for r, _ in RULES])
    tab = md_table(["Drug class"] + [lab for _, lab in RULES], rows, [4, 3, 3, 3, 3])
    removed = N("difficulty_sensitivity.n_difficult_removed_by_rule")
    n_cells = len(DRUG_CLASS_ORDER) * len(DOMAIN_LABELS)
    rm = "; ".join(f"{r[0]}, {intc(removed[r]['n'])} ({num(removed[r]['pct_of_mainline_difficult'], 1)}%)"
                   for r, _ in RULES[1:])
    legend = (
        f"Cells give the cardiac-share difference between difficult and positive reports as "
        f"pooled-SD Cohen's *d*, with the Benjamini–Hochberg *q* over the {n_cells} class-by-domain "
        f"comparisons of each definition in parentheses. Main definition: a report with any "
        f"difficult tag is difficult, otherwise a report with a positive tag is positive. "
        f"A: reports whose only difficult tags are Health Problems or Overdose are dropped. "
        f"B: reports carrying both a difficult and a positive tag are dropped. C: both "
        f"restrictions. Difficult reports removed relative to the main definition: {rm}. "
        f"Report counts include the Other class, which enters the pooled estimate but has no "
        f"row of its own."
    )
    return table_block(4, "Sensitivity of the cardiac difficulty contrast to the difficulty definition",
                       [("", tab)], legend)


def gen_table5() -> str:
    item("Supplementary Table 5")
    f3 = lambda v: num(v, 3)  # noqa: E731
    fp = lambda v: num(100 * v, 1)  # noqa: E731

    def row(model: str, qty: str, key: str, f=f3) -> list[str]:
        e = N(f"mediation.{key}")
        return [model, qty, est_ci(e, f), pval(e["p"])]

    n_class = N("mediation.n_per_class")
    rows = [
        row(f"Primary: anxiety (*n* = {intc(N('mediation.n'))})", "a, cardiac → anxiety", "primary_a"),
        row("", "b, anxiety → difficult", "primary_b"),
        row("", "c′, direct effect", "primary_c_direct"),
        row("", "Indirect effect, a × b", "primary_indirect"),
        row("", "Total effect", "primary_total"),
        row("", "Proportion mediated (%)", "primary_prop_mediated", fp),
        row("", "Cannabinoid → cardiac", "primary_dcan"),
        row("", "Cannabinoid effect via cardiac, direct", "primary_cannabinoid_via_cardiac"),
        row("", "Cannabinoid effect via cardiac and anxiety", "primary_cannabinoid_via_cardiac_anxiety"),
        row("Paranoia as mediator", "Indirect effect", "paranoia_indirect"),
        row("", "Proportion mediated (%)", "paranoia_prop_mediated", fp),
        row("Anxiety and paranoia in parallel", "Total indirect effect", "parallel_indirect"),
        row("", "Indirect via anxiety", "parallel_indirect_anxiety"),
        row("", "Indirect via paranoia", "parallel_indirect_paranoia"),
        row("", "Proportion mediated (%)", "parallel_prop_mediated", fp),
        row("Linear probability model", "c′, direct effect", "lpm_direct"),
        row("", "Indirect effect", "lpm_indirect"),
        row("", "Total effect", "lpm_total"),
        row("", "Proportion mediated (%)", "lpm_prop_mediated", fp),
        row(f"Cannabinoid reports only (*n* = {intc(N('mediation.cannabinoid_only_n'))})",
            "a, cardiac → anxiety", "cannabinoid_only_a"),
        row("", "b, anxiety → difficult", "cannabinoid_only_b"),
        row("", "c′, direct effect", "cannabinoid_only_c_direct"),
        row("", "Indirect effect", "cannabinoid_only_indirect"),
        row("", "Total effect", "cannabinoid_only_total"),
        row("", "Proportion mediated (%)", "cannabinoid_only_prop_mediated", fp),
        row("Reverse order: anxiety → cardiac → difficult", "Indirect effect", "reverse_indirect"),
        row("", "Proportion mediated (%)", "reverse_prop_mediated", fp),
    ]
    tab_a = md_table(["Model", "Path", "Estimate (95% CI)", "*P*"], rows, [5, 5, 3, 2],
                     align=["l", "l", "r", "r"])

    gn = N("mediation.groups_n")
    rows_b = []
    for key, label, f in (("groups_a", "a, cardiac → anxiety", f3),
                          ("groups_b", "b, anxiety → difficult", f3),
                          ("groups_c_direct", "c′, direct effect", f3),
                          ("groups_indirect", "Indirect effect", f3),
                          ("groups_total", "Total effect", f3),
                          ("groups_prop_mediated", "Proportion mediated (%)", fp)):
        g = N(f"mediation.{key}")
        rows_b.append([label, est_ci(g["Cannabinoid"], f), est_ci(g["Stimulant"], f),
                       est_ci(g["difference"], f), pval(g["difference"]["p"])])
    tab_b = md_table(["Path", f"Cannabinoid (*n* = {intc(gn['Cannabinoid'])})",
                      f"Stimulant (*n* = {intc(gn['Stimulant'])})", "Difference (95% CI)",
                      "*P*, difference"], rows_b, [3, 3, 3, 4, 2])

    eq = N("mediation.groups_equal_paths_test")
    assert eq["p"] < 0.05  # legend says equality worsened fit
    share = N("mediation.groups_share_difficult")
    legend = (
        f"Probit models of the difficult (versus positive) tag on the cardiac share with a "
        f"report-level rating as mediator and drug class as covariate (reference: psychedelic), "
        f"in reports from the eight classes (*n* = {intc(N('mediation.n'))}: "
        f"{intc(N('mediation.n_difficult'))} difficult, {intc(N('mediation.n_positive'))} "
        f"positive; {intc(n_class['Cannabinoid'])} cannabinoid). Cardiac share and ratings are "
        f"*z*-scored, so paths are on the latent-response scale per standard deviation; the "
        f"linear probability model gives probability units. 95% CIs are bootstrap percentile "
        f"intervals ({intc(N('mediation.n_bootstrap_draws'))} draws); *P* from *z* tests with "
        f"the bootstrap standard error. **a**, Primary model and single-model checks. Forward "
        f"and reverse orderings are both saturated, so model fit cannot choose between them. "
        f"**b**, Two-group model, cannabinoid versus stimulant reports (difficult shares "
        f"{pct(share['Cannabinoid'])}% and {pct(share['Stimulant'])}%). Constraining a, b and "
        f"c′ to be equal across groups worsened fit (scaled χ² = {num(eq['chi2'], 2)}, "
        f"d.f. = {eq['df']}, *P* = {pval(eq['p'])})."
    )
    return table_block(5, "Mediation model and checks", [("a", tab_a), ("b", tab_b)], legend)


APPRAISAL_DEFS = [("three_level", "Threatening, three-level"),
                  ("four_level_strict", "Threatening, four-level"),
                  ("four_level_negative", "Threatening or unpleasant, four-level")]


def gen_table6() -> str:
    item("Supplementary Table 6")
    pooled = N("cardiac_appraisal4.pooled_threatening_share")
    pooled_ci = N("cardiac_appraisal4.pooled_threatening_share_ci")
    by_class = {k: N(f"cardiac_appraisal4.threatening_share_by_class_{k}") for k, _ in APPRAISAL_DEFS}
    pos_diff = N("cardiac_appraisal4.pooled_positive_to_difficult")
    pos_diff_p = N("cardiac_appraisal4.pooled_positive_to_difficult_p")
    n_tested = N("cardiac_appraisal4.n_classes_tested")
    sig = N("cardiac_appraisal4.classes_fdr_significant")

    rows = [["All classes (95% CI)"] + [f"{pct(pooled[k])} ({ci(*pooled_ci[k], pct)})"
                                         for k, _ in APPRAISAL_DEFS]]
    for c in DRUG_CLASS_ORDER_ALL:
        rows.append([c] + [pct(by_class[k][c]) for k, _ in APPRAISAL_DEFS])
    rows.append(["Positive-tagged reports"] + [pct(pos_diff[k][0]) for k, _ in APPRAISAL_DEFS])
    rows.append(["Difficult-tagged reports"] + [pct(pos_diff[k][1]) for k, _ in APPRAISAL_DEFS])
    rows.append(["Positive vs difficult, *P*"] + [pval(pos_diff_p[k]) for k, _ in APPRAISAL_DEFS])
    rows.append(["Classes with *q* < 0.05"] + [f"{len(sig[k])} of {n_tested[k]}"
                                                for k, _ in APPRAISAL_DEFS])
    tab_a = md_table(["Drug class"] + [lab + " (%)" for _, lab in APPRAISAL_DEFS],
                     rows, [4, 3, 3, 3])

    ors = {k: N(f"cardiac_appraisal4.or_vs_psychedelic_{k}") for k, _ in APPRAISAL_DEFS}
    can_ci = N("cardiac_appraisal4.cannabinoid_or_ci_vs_psychedelic")
    can_or = N("cardiac_appraisal4.cannabinoid_or_vs_psychedelic")
    rows_b = []
    for c in DRUG_CLASS_ORDER_ALL:
        if c == "Psychedelic":
            rows_b.append([c] + ["1 (reference)"] * len(APPRAISAL_DEFS))
            continue
        cells = []
        for k, _ in APPRAISAL_DEFS:
            if c == "Cannabinoid":
                assert abs(can_or[k] - ors[k][c]) < 1e-9
                cells.append(f"{d2(ors[k][c])} ({ci(*can_ci[k])})")
            else:
                cells.append(d2(ors[k][c]))
        rows_b.append([c] + cells)
    tab_b = md_table(["Drug class"] + [lab for _, lab in APPRAISAL_DEFS], rows_b, [4, 3, 3, 3])

    common = N("cardiac_appraisal4.n_common_sentences")
    thr = N("cardiac_appraisal4.threatening_recoded_unpleasant")
    neu = N("cardiac_appraisal4.neutral_recoded_unpleasant")
    not_sig = [c.lower() for c in sig["three_level"] if c not in sig["four_level_strict"]]
    dq = N("cardiac_appraisal4.dissociative_positive_vs_difficult_q")
    assert not_sig == ["dissociative"], not_sig  # the legend quotes the dissociative q
    legend = (
        f"The cardiac sentences of Fig. 5 were recoded with a four-level appraisal "
        f"(threatening, unpleasant, neutral, positive; prompt in Supplementary Note 2). Shares "
        f"are computed on the {intc(common)} sentences from "
        f"{intc(N('cardiac_appraisal4.n_common_reports'))} reports coded as cardiac in both "
        f"runs, so the three-level values differ slightly from Fig. 5. In the four-level run, "
        f"{pct(thr['share_of_three_level'])}% of sentences first coded threatening and "
        f"{pct(neu['share_of_three_level'])}% of those first coded neutral were coded "
        f"unpleasant. **a**, Threatening share by class (all classes: Wilson 95% CI) and in "
        f"positive- and difficult-tagged reports (Fisher's exact test; per-class tests in "
        f"classes with enough sentences in both groups, Benjamini–Hochberg corrected). Under the "
        f"strict four-level definition the {join_and(not_sig)} contrast fell short "
        f"(*q* = {pval(dq['four_level_strict'])}). **b**, Odds ratios of a threatening "
        f"appraisal relative to psychedelic reports from logistic regression on class and "
        f"direction of change, with standard errors clustered by report; 95% CI shown for "
        f"cannabinoid reports."
    )
    return table_block(6, "Four-level cardiac appraisal", [("a", tab_a), ("b", tab_b)], legend)


TABLES = {1: gen_table1, 2: gen_table2, 3: gen_table3,
          4: gen_table4, 5: gen_table5, 6: gen_table6}


def write_tables(out_dir: Path) -> list[Path]:
    """Write supplementary_table_<n>.md for n = 1..6 into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for n, gen in TABLES.items():
        p = out_dir / f"supplementary_table_{n}.md"
        p.write_text(gen().rstrip("\n") + "\n", encoding="utf-8", newline="\n")
        paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render Supplementary Tables 1-6 from the numbers registry.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="output directory (default results/supplementary_tables)")
    args = ap.parse_args(argv)
    paths = write_tables(args.out)
    print(f"wrote {len(paths)} tables to {Path(args.out).resolve()}")
    for p in paths:
        print(f"  {p.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
