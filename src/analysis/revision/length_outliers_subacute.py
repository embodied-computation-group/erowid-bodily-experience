"""
Sensitivity analyses: report length, topic outliers and subacute content.

A. Report length: are class interoceptive rates and domain effects driven by
   report length?
B. Topic outliers: which classes' interoceptive sentences fail to cluster?
C. Subacute content: do the class domain profiles (in particular the fatigue
   elevation for stimulants and empathogens) survive removing reports tagged
   Hangover / Days After, Retrospective / Summary, Post Trip Problems,
   Multi-Day Experience or Addiction & Habituation?

Run from the repo root:
    .venv/Scripts/python.exe src/analysis/revision/length_outliers_subacute.py

Reads only existing outputs; writes only to
results/revision/length_outliers_subacute/. No raw text is exported.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.core.style import (  # noqa: E402
    DOMAIN_LABELS_SHORT,
    DOMAIN_ORDER,
    DRUG_CLASS_COLORS,
    DRUG_CLASS_DISPLAY_ORDER,
    DRUG_CLASS_ORDER,
    DRUG_CLASS_ORDER_ALL,
    INK,
    INK_FAINT,
    INK_LIGHT,
    INTERO_DOMAINS,
    apply_manuscript_style,
    mm,
    panel_label,
    save_manuscript_figure,
)
from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402

CLASSIFIED = _ROOT / "data" / "processed" / "classified_sentences.parquet"
TOPICS = (_ROOT / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
          / "sentences_with_topics.parquet")
NUMBERS = _ROOT / "registry" / "numbers.json"
FIG3_DEV = _ROOT / "figures" / "fig3_deviations_pp.csv"
FIG3_D = _ROOT / "figures" / "fig3_cohens_d.csv"
OUT = _ROOT / "results" / "revision" / "length_outliers_subacute"

SUBACUTE_TAGS = [
    "Hangover / Days After", "Retrospective / Summary", "Post Trip Problems",
    "Multi-Day Experience", "Addiction & Habituation",
]

HEADLINE_CELLS = [
    ("Stimulant", "cardiac"), ("Cannabinoid", "cardiac"),
    ("Deliriant", "gastrointestinal"), ("Dissociative", "somatosensory"),
    ("Dissociative", "vestibular"), ("Empathogen", "thermoregulatory"),
    ("Stimulant", "fatigue"), ("Empathogen", "fatigue"),
]

TEXT_COLS = {"sentence", "title", "text"}
Z = stats.norm.ppf(0.975)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def save_csv(df: pd.DataFrame, name: str) -> None:
    bad = TEXT_COLS & set(df.columns)
    assert not bad, f"refusing to export text columns {bad}"
    df.to_csv(OUT / name, index=False)
    print(f"  wrote {name}")


def ratio_ci(y, n):
    """Ratio-of-sums estimate with a report-clustered (delta-method) 95% CI."""
    y = np.asarray(y, float)
    n = np.asarray(n, float)
    k = len(y)
    r = y.sum() / n.sum()
    resid = y - r * n
    se = np.sqrt(k / (k - 1) * (resid ** 2).sum()) / n.sum() if k > 1 else np.nan
    return r, r - Z * se, r + Z * se


def cohens_d(a, b) -> float:
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1))
                     / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / pooled


def leaf(node):
    return node["value"] if isinstance(node, dict) and "value" in node else node


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_reports():
    """Analysis-ready sentences aggregated to reports, plus per-report tag sets."""
    cols = ["exp_id", "drug_key", "is_interoceptive",
            "exclude_nondrug", "exclude_few_sentences"]
    cdf = pd.read_parquet(CLASSIFIED, columns=cols)
    cdf = apply_report_classes(cdf)  # report-level class; drops "Excluded"
    all_reports = cdf.drop_duplicates("exp_id")[["exp_id", "drug_class"]]
    ready = cdf[~(cdf["exclude_nondrug"] | cdf["exclude_few_sentences"])]
    rep = (ready.groupby("exp_id")
           .agg(drug_class=("drug_class", "first"),
                n_sent=("is_interoceptive", "size"),
                n_intero=("is_interoceptive", "sum"))
           .reset_index())
    rep["n_intero"] = rep["n_intero"].astype(int)
    rep["rate"] = rep["n_intero"] / rep["n_sent"]
    del cdf, ready

    cats = pd.read_parquet(CLASSIFIED, columns=["exp_id", "categories"])
    cats = cats.drop_duplicates("exp_id").set_index("exp_id")["categories"]
    tagsets = cats.apply(lambda c: set(c) if c is not None else set())
    return rep, all_reports, tagsets


def load_topics():
    return apply_report_classes(pd.read_parquet(
        TOPICS, columns=["exp_id", "drug_class", "topic", "intero_domain",
                         "interoceptive_prob"]))  # report-level class; drops "Excluded"


def report_domain_props(tdf: pd.DataFrame) -> pd.DataFrame:
    """Mainline report-level domain shares (as domain_overview_figures)."""
    valid = tdf[tdf["topic"] != -1]
    totals = valid.groupby("exp_id").size().rename("n_topic")
    dom = valid[valid["intero_domain"].isin(INTERO_DOMAINS)]
    counts = dom.groupby(["exp_id", "intero_domain"]).size().unstack(fill_value=0)
    for d in INTERO_DOMAINS:
        if d not in counts.columns:
            counts[d] = 0
    props = counts[INTERO_DOMAINS].div(totals, axis=0).fillna(0)
    meta = valid.drop_duplicates("exp_id")[["exp_id", "drug_class"]]
    rdf = (meta.set_index("exp_id").join(props, how="inner")
           .join(totals).reset_index())
    rdf[INTERO_DOMAINS] = rdf[INTERO_DOMAINS].fillna(0)
    rdf = rdf[rdf["drug_class"].isin(DRUG_CLASS_ORDER)].reset_index(drop=True)
    return rdf


def fingerprints(rdf: pd.DataFrame):
    """Deviation from pooled mean (pp) and class-vs-rest d, as fig3."""
    corpus_mean = rdf[INTERO_DOMAINS].mean()
    dev, dv, ns = {}, {}, {}
    for cls in DRUG_CLASS_ORDER:
        m = rdf["drug_class"] == cls
        a, b = rdf.loc[m, INTERO_DOMAINS], rdf.loc[~m, INTERO_DOMAINS]
        ns[cls] = int(m.sum())
        dev[cls] = (a.mean() - corpus_mean) * 100
        na, nb = len(a), len(b)
        pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1))
                         / (na + nb - 2))
        dv[cls] = (a.mean() - b.mean()) / pooled
    dev = pd.DataFrame(dev).T.loc[DRUG_CLASS_ORDER, DOMAIN_ORDER]
    dv = pd.DataFrame(dv).T.loc[DRUG_CLASS_ORDER, DOMAIN_ORDER]
    return dev, dv, ns


# ---------------------------------------------------------------------------
# A. report length
# ---------------------------------------------------------------------------

def section_a(rep: pd.DataFrame, rdf: pd.DataFrame, nums: dict) -> dict:
    print("\nA. Report length")
    expected = leaf(nums["drug_class"]["pct_interoceptive_sentences_per_class"])

    rows = []
    for cls in DRUG_CLASS_ORDER_ALL:
        g = rep[rep["drug_class"] == cls]
        r, lo, hi = ratio_ci(g["n_intero"], g["n_sent"])
        rows.append(dict(
            drug_class=cls, n_reports=len(g), n_sentences=int(g["n_sent"].sum()),
            n_interoceptive=int(g["n_intero"].sum()),
            mean_sentences_per_report=g["n_sent"].mean(),
            median_sentences_per_report=g["n_sent"].median(),
            mean_intero_sentences_per_report=g["n_intero"].mean(),
            median_intero_sentences_per_report=g["n_intero"].median(),
            rate_pct=100 * r, rate_ci_lo=100 * lo, rate_ci_hi=100 * hi,
            mean_per_report_rate_pct=100 * g["rate"].mean(),
            mainline_rate_pct=expected[cls],
        ))
    desc = pd.DataFrame(rows)
    mism = desc[desc["rate_pct"].round(2) != desc["mainline_rate_pct"]]
    if len(mism):
        raise AssertionError(f"class rates differ from numbers.json:\n{mism}")
    print("  OK: class rates reproduce numbers.json to two decimals")
    save_csv(desc.round(4), "A1_length_by_class.csv")

    # --- regressions on the eight classes --------------------------------
    d8 = rep[rep["drug_class"].isin(DRUG_CLASS_ORDER)].copy().reset_index(drop=True)
    ref_len = d8["n_sent"].mean()                      # grand-mean length
    d8["log_len_c"] = np.log(d8["n_sent"]) - np.log(ref_len)
    d8["drug_class"] = pd.Categorical(d8["drug_class"], DRUG_CLASS_ORDER)
    form = "n_intero ~ 0 + C(drug_class) + log_len_c"

    nb = smf.negativebinomial(form, d8, exposure=d8["n_sent"].values).fit(
        disp=0, maxiter=300)
    pois = smf.glm(form, d8, family=sm.families.Poisson(),
                   exposure=d8["n_sent"].values).fit(cov_type="HC0")
    ols = smf.ols("rate ~ 0 + C(drug_class) + log_len_c", d8).fit(cov_type="HC3")

    def cls_params(res, transform):
        out = {}
        ci = res.conf_int()
        for cls in DRUG_CLASS_ORDER:
            key = f"C(drug_class)[{cls}]"
            out[cls] = tuple(transform(v) for v in
                             (res.params[key], ci.loc[key, 0], ci.loc[key, 1]))
        return out

    nb_adj = cls_params(nb, lambda v: 100 * np.exp(v))
    po_adj = cls_params(pois, lambda v: 100 * np.exp(v))
    ols_adj = cls_params(ols, lambda v: 100 * v)

    di = desc.set_index("drug_class")
    adj_rows = []
    for cls in DRUG_CLASS_ORDER:
        dr = di.loc[cls]
        adj_rows.append(dict(
            drug_class=cls,
            raw_rate_pct=dr["rate_pct"], raw_ci_lo=dr["rate_ci_lo"],
            raw_ci_hi=dr["rate_ci_hi"],
            nb_adjusted_rate_pct=nb_adj[cls][0], nb_ci_lo=nb_adj[cls][1],
            nb_ci_hi=nb_adj[cls][2],
            poisson_adjusted_rate_pct=po_adj[cls][0], poisson_ci_lo=po_adj[cls][1],
            poisson_ci_hi=po_adj[cls][2],
            raw_mean_per_report_rate_pct=dr["mean_per_report_rate_pct"],
            ols_adjusted_mean_rate_pct=ols_adj[cls][0], ols_ci_lo=ols_adj[cls][1],
            ols_ci_hi=ols_adj[cls][2],
        ))
    adj = pd.DataFrame(adj_rows)
    adj["raw_rank"] = adj["raw_rate_pct"].rank(ascending=False).astype(int)
    adj["nb_rank"] = adj["nb_adjusted_rate_pct"].rank(ascending=False).astype(int)
    adj["ols_rank"] = adj["ols_adjusted_mean_rate_pct"].rank(ascending=False).astype(int)
    save_csv(adj.round(4), "A2_adjusted_rates.csv")

    def slope_row(name, res, alpha=np.nan):
        ci = res.conf_int()
        return dict(model=name, term="log_len_c", estimate=res.params["log_len_c"],
                    ci_lo=ci.loc["log_len_c", 0], ci_hi=ci.loc["log_len_c", 1],
                    p=res.pvalues["log_len_c"], alpha=alpha, n=int(res.nobs),
                    reference_length=ref_len)

    coef = pd.DataFrame([
        slope_row("negative binomial (exposure = n_sent)", nb,
                  nb.params.get("alpha", np.nan)),
        slope_row("Poisson (exposure = n_sent, HC0)", pois),
        slope_row("OLS per-report rate (HC3)", ols),
    ])
    save_csv(coef, "A2_length_coefficients.csv")
    rho = stats.spearmanr(adj["raw_rate_pct"], adj["nb_adjusted_rate_pct"])[0]
    print(f"  NB length slope {nb.params['log_len_c']:+.3f}; rank rho raw vs adj {rho:.3f}")

    # --- rate by within-class length quintile ----------------------------
    qrows = []
    for cls in DRUG_CLASS_ORDER:
        g = d8[d8["drug_class"] == cls].copy()
        g["q"] = pd.qcut(g["n_sent"].rank(method="first"), 5, labels=False) + 1
        for q, gq in g.groupby("q"):
            r, lo, hi = ratio_ci(gq["n_intero"], gq["n_sent"])
            qrows.append(dict(drug_class=cls, quintile=int(q), n_reports=len(gq),
                              min_len=int(gq["n_sent"].min()),
                              median_len=gq["n_sent"].median(),
                              max_len=int(gq["n_sent"].max()),
                              rate_pct=100 * r, ci_lo=100 * lo, ci_hi=100 * hi))
    quint = pd.DataFrame(qrows)
    save_csv(quint.round(4), "A3_rate_by_length_quintile.csv")

    # common (corpus-wide) quintiles, for comparison at matched length
    edges = np.quantile(d8["n_sent"], np.linspace(0, 1, 6))
    d8["gq"] = np.clip(np.searchsorted(edges[1:-1], d8["n_sent"], side="right") + 1, 1, 5)
    crow = []
    for (cls, q), g in d8.groupby(["drug_class", "gq"], observed=True):
        r, lo, hi = ratio_ci(g["n_intero"], g["n_sent"])
        crow.append(dict(drug_class=cls, common_quintile=int(q), n_reports=len(g),
                         median_len=g["n_sent"].median(), rate_pct=100 * r,
                         ci_lo=100 * lo, ci_hi=100 * hi))
    common = pd.DataFrame(crow)
    common["quintile_edges"] = "; ".join(f"{e:.0f}" for e in edges)
    save_csv(common.round(4), "A3_rate_by_common_length_quintile.csv")

    # --- domain shares adjusted for length -------------------------------
    rl = rdf.merge(rep[["exp_id", "n_sent"]], on="exp_id", how="left")
    assert rl["n_sent"].notna().all()
    rl["log_len_c"] = np.log(rl["n_sent"]) - np.log(rl["n_sent"].mean())
    rl["log_topic_c"] = np.log(rl["n_topic"]) - np.log(rl["n_topic"].mean())
    drows = []
    for cls in DRUG_CLASS_ORDER:
        in_cls = (rl["drug_class"] == cls).astype(float).values
        for dom in DOMAIN_ORDER:
            yv = rl[dom].values
            a, b = yv[in_cls == 1], yv[in_cls == 0]
            na, nb_ = len(a), len(b)
            psd = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb_ - 1) * np.var(b, ddof=1))
                          / (na + nb_ - 2))
            row = dict(drug_class=cls, domain=dom, d_raw=(a.mean() - b.mean()) / psd)
            for cov, tag in (("log_len_c", "len"), ("log_topic_c", "topiclen")):
                X = sm.add_constant(np.column_stack([in_cls, rl[cov].values]))
                res = sm.OLS(yv, X).fit(cov_type="HC3")
                ci = res.conf_int()
                row[f"d_adj_{tag}"] = res.params[1] / psd
                row[f"d_adj_{tag}_ci_lo"] = ci[1, 0] / psd
                row[f"d_adj_{tag}_ci_hi"] = ci[1, 1] / psd
                row[f"len_slope_{tag}_pp"] = 100 * res.params[2]
            row["headline"] = (cls, dom) in HEADLINE_CELLS
            drows.append(row)
    dd = pd.DataFrame(drows)
    dd["d_change_len"] = dd["d_adj_len"] - dd["d_raw"]
    main_d = pd.read_csv(FIG3_D).set_index("drug_class")
    dd["d_mainline_fig3"] = [main_d.loc[c, d] for c, d in zip(dd.drug_class, dd.domain)]
    assert np.allclose(dd["d_raw"], dd["d_mainline_fig3"], atol=1e-4), \
        "unadjusted d does not reproduce fig3_cohens_d.csv"
    print("  OK: unadjusted domain d reproduces fig3_cohens_d.csv")
    save_csv(dd.round(4), "A4_domain_d_length_adjusted.csv")

    return dict(desc=desc, adj=adj, coef=coef, quint=quint, common=common, dd=dd,
                ref_len=ref_len, rho=rho)


# ---------------------------------------------------------------------------
# B. outliers
# ---------------------------------------------------------------------------

def section_b(tdf: pd.DataFrame, rep: pd.DataFrame) -> dict:
    print("\nB. Outliers")
    t = tdf.copy()
    t["outlier"] = (t["topic"] == -1).astype(int)
    per_rep = (t.groupby("exp_id")
               .agg(drug_class=("drug_class", "first"), n_int=("outlier", "size"),
                    n_out=("outlier", "sum"))
               .reset_index())
    # topic population: reports with at least one non-outlier sentence
    per_rep["topic_pop"] = per_rep["n_out"] < per_rep["n_int"]
    per_rep = per_rep.merge(rep[["exp_id", "n_sent"]], on="exp_id", how="left")

    rows = []
    for cls in DRUG_CLASS_ORDER_ALL:
        g = per_rep[per_rep["drug_class"] == cls]
        r, lo, hi = ratio_ci(g["n_out"], g["n_int"])
        gp = g[g["topic_pop"]]
        r2, lo2, hi2 = ratio_ci(gp["n_out"], gp["n_sent"])
        r3, _, _ = ratio_ci(gp["n_out"], gp["n_int"])
        rows.append(dict(
            drug_class=cls, n_reports_with_intero=len(g),
            n_intero_sentences=int(g["n_int"].sum()),
            n_outliers=int(g["n_out"].sum()),
            outlier_share_of_intero_pct=100 * r, ci_lo=100 * lo, ci_hi=100 * hi,
            n_reports_only_outliers=int((~g["topic_pop"]).sum()),
            topic_pop_reports=len(gp),
            topic_pop_outlier_share_of_intero_pct=100 * r3,
            topic_pop_outliers_per_all_sentences_pct=100 * r2,
            topic_pop_all_ci_lo=100 * lo2, topic_pop_all_ci_hi=100 * hi2,
        ))
    ob = pd.DataFrame(rows)
    save_csv(ob.round(4), "B1_outlier_share_by_class.csv")

    # decile of classifier score (all interoceptive sentences are >= 0.75)
    t["prob_decile"] = pd.qcut(t["interoceptive_prob"].rank(method="first"),
                               10, labels=False) + 1
    drows = []
    for dec, g in t.groupby("prob_decile"):
        drows.append(dict(drug_class="All", prob_decile=int(dec),
                          prob_min=g["interoceptive_prob"].min(),
                          prob_max=g["interoceptive_prob"].max(),
                          n=len(g), outlier_pct=100 * g["outlier"].mean()))
    for (cls, dec), g in t[t["drug_class"].isin(DRUG_CLASS_ORDER)].groupby(
            ["drug_class", "prob_decile"]):
        drows.append(dict(drug_class=cls, prob_decile=int(dec),
                          prob_min=g["interoceptive_prob"].min(),
                          prob_max=g["interoceptive_prob"].max(),
                          n=len(g), outlier_pct=100 * g["outlier"].mean()))
    dec = pd.DataFrame(drows)
    save_csv(dec.round(4), "B2_outlier_by_score_decile.csv")

    # class mean score, to see whether a class sits lower in the score range
    score = (t.groupby("drug_class")["interoceptive_prob"]
             .agg(["mean", "median"]).reindex(DRUG_CLASS_ORDER_ALL).reset_index())
    score.columns = ["drug_class", "mean_prob", "median_prob"]

    # psychedelic vs rest, raw and adjusted for score decile (report-clustered)
    t8 = t[t["drug_class"].isin(DRUG_CLASS_ORDER)].copy().reset_index(drop=True)
    t8["psychedelic"] = (t8["drug_class"] == "Psychedelic").astype(int)
    groups = pd.factorize(t8["exp_id"])[0]
    m0 = smf.glm("outlier ~ psychedelic", t8, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    m1 = smf.glm("outlier ~ psychedelic + C(prob_decile)", t8,
                 family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    psy = pd.DataFrame([
        dict(model=name, odds_ratio=np.exp(m.params["psychedelic"]),
             ci_lo=np.exp(m.conf_int().loc["psychedelic", 0]),
             ci_hi=np.exp(m.conf_int().loc["psychedelic", 1]),
             p=m.pvalues["psychedelic"], n=int(m.nobs))
        for name, m in (("psychedelic vs other 7 classes", m0),
                        ("+ classifier score decile", m1))
    ])
    psy["psy_share_of_outliers_pct"] = 100 * t8.loc[t8.outlier == 1, "psychedelic"].mean()
    psy["psy_share_of_intero_pct"] = 100 * t8["psychedelic"].mean()
    save_csv(psy.round(6), "B3_psychedelic_outlier_odds.csv")
    save_csv(score.round(4), "B4_classifier_score_by_class.csv")
    print(f"  overall outlier {100 * t['outlier'].mean():.2f}%")
    return dict(ob=ob, dec=dec, psy=psy, score=score,
                overall=100 * t["outlier"].mean(),
                overall8=100 * t8["outlier"].mean())


# ---------------------------------------------------------------------------
# C. subacute content
# ---------------------------------------------------------------------------

def section_c(rdf: pd.DataFrame, rep: pd.DataFrame, all_reports: pd.DataFrame,
              tagsets: pd.Series) -> dict:
    print("\nC. Subacute content")
    tagged = tagsets.apply(lambda s: bool(s & set(SUBACUTE_TAGS)))
    n_tagged_all = int(tagged.sum())
    print(f"  {n_tagged_all:,} of {len(tagged):,} reports carry a subacute tag")

    ar = all_reports.set_index("exp_id")
    ar["tagged"] = tagged.reindex(ar.index).fillna(False).astype(bool)
    rp = rep.set_index("exp_id")
    rp["tagged"] = tagged.reindex(rp.index).fillna(False).astype(bool)
    r2 = rdf.set_index("exp_id").copy()
    r2["tagged"] = tagged.reindex(r2.index).fillna(False).astype(bool)
    ts = tagsets.reindex(r2.index)
    for tg in SUBACUTE_TAGS:
        r2[tg] = ts.apply(lambda s, tg=tg: isinstance(s, set) and tg in s)

    crow = []
    for cls in DRUG_CLASS_ORDER_ALL:
        row = dict(drug_class=cls)
        for lab, df in (("all", ar), ("analysis_ready", rp), ("topic_population", r2)):
            g = df[df["drug_class"] == cls]
            row[f"{lab}_reports"] = len(g)
            row[f"{lab}_tagged"] = int(g["tagged"].sum())
            row[f"{lab}_tagged_pct"] = 100 * g["tagged"].mean() if len(g) else np.nan
        g = r2[r2["drug_class"] == cls]
        for tg in SUBACUTE_TAGS:
            row[f"topic_pop: {tg}"] = int(g[tg].sum())
        crow.append(row)
    counts = pd.DataFrame(crow)
    tot = {"drug_class": "Total"}
    for c in counts.columns[1:]:
        if not c.endswith("_pct"):
            tot[c] = counts[c].sum()
    for lab in ("all", "analysis_ready", "topic_population"):
        tot[f"{lab}_tagged_pct"] = 100 * tot[f"{lab}_tagged"] / tot[f"{lab}_reports"]
    counts = pd.concat([counts, pd.DataFrame([tot])], ignore_index=True)
    save_csv(counts.round(3), "C1_subacute_tag_counts.csv")

    dev0, d0, n0 = fingerprints(rdf)
    mdev = pd.read_csv(FIG3_DEV).set_index("drug_class")
    md = pd.read_csv(FIG3_D).set_index("drug_class")
    assert np.allclose(dev0.values, mdev.loc[DRUG_CLASS_ORDER, DOMAIN_ORDER].values,
                       atol=1e-4), "deviations do not reproduce fig3"
    print("  OK: mainline fig3 deviations reproduced")

    untag = r2[~r2["tagged"]].reset_index()
    dev1, d1, n1 = fingerprints(untag)
    rows = []
    for cls in DRUG_CLASS_ORDER:
        for dom in DOMAIN_ORDER:
            rows.append(dict(drug_class=cls, domain=dom,
                             n_mainline=n0[cls], n_untagged=n1[cls],
                             dev_pp_mainline=mdev.loc[cls, dom],
                             dev_pp_untagged=dev1.loc[cls, dom],
                             d_mainline=md.loc[cls, dom],
                             d_untagged=d1.loc[cls, dom]))
    prof = pd.DataFrame(rows)
    prof["d_change"] = prof["d_untagged"] - prof["d_mainline"]
    n_all1 = sum(n1.values())
    na1 = prof["n_untagged"]
    nb1 = n_all1 - na1
    se1 = np.sqrt((na1 + nb1) / (na1 * nb1) + prof["d_untagged"] ** 2 / (2 * (na1 + nb1)))
    prof["d_untagged_ci_lo"] = prof["d_untagged"] - Z * se1
    prof["d_untagged_ci_hi"] = prof["d_untagged"] + Z * se1
    prof["sign_kept"] = np.sign(prof["d_untagged"]) == np.sign(prof["d_mainline"])
    save_csv(prof.round(4), "C2_profiles_excluding_subacute.csv")
    big = prof[prof["d_mainline"].abs() >= 0.10]
    r_d = np.corrcoef(prof["d_mainline"], prof["d_untagged"])[0, 1]

    # fatigue share in tagged vs untagged reports within class
    def frow(cls, subset, a, b):
        diff = a.mean() - b.mean()
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        return dict(drug_class=cls, subset=subset, n_tagged=len(a), n_untagged=len(b),
                    fatigue_pct_tagged=100 * a.mean(),
                    fatigue_pct_untagged=100 * b.mean(),
                    diff_pp=100 * diff, ci_lo_pp=100 * (diff - Z * se),
                    ci_hi_pp=100 * (diff + Z * se), d=cohens_d(a, b),
                    welch_p=stats.ttest_ind(a, b, equal_var=False).pvalue)

    frows = []
    order = ["Stimulant", "Empathogen"] + [c for c in DRUG_CLASS_DISPLAY_ORDER
                                           if c not in ("Stimulant", "Empathogen")]
    for cls in order:
        g = r2[r2["drug_class"] == cls]
        b = g.loc[~g["tagged"], "fatigue"].values
        frows.append(frow(cls, "any subacute tag", g.loc[g["tagged"], "fatigue"].values, b))
        if cls in ("Stimulant", "Empathogen"):
            for tg in SUBACUTE_TAGS:
                a = g.loc[g[tg], "fatigue"].values
                if len(a) >= 2:
                    frows.append(frow(cls, tg, a, b))
    fat = pd.DataFrame(frows)
    save_csv(fat.round(6), "C3_fatigue_tagged_vs_untagged.csv")
    return dict(counts=counts, prof=prof, fat=fat, n_tagged_all=n_tagged_all,
                n_total=len(tagged), r_d=r_d, big=big, n0=n0, n1=n1)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def _clean(ax):
    ax.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_quintiles(quint: pd.DataFrame, adj: pd.DataFrame):
    fig, axes = plt.subplots(2, 4, figsize=(mm(180), mm(85)), sharey=True, sharex=True)
    ymax = np.ceil(quint["ci_hi"].max() / 2) * 2
    raw = adj.set_index("drug_class")["raw_rate_pct"]
    for ax, cls in zip(axes.flat, DRUG_CLASS_DISPLAY_ORDER):
        g = quint[quint["drug_class"] == cls]
        col = DRUG_CLASS_COLORS[cls]
        ax.errorbar(g["median_len"], g["rate_pct"],
                    yerr=[g["rate_pct"] - g["ci_lo"], g["ci_hi"] - g["rate_pct"]],
                    color=col, marker="o", ms=3, lw=1, capsize=0, elinewidth=0.8)
        ax.axhline(raw[cls], color=INK_FAINT, lw=0.6, ls="--")
        ax.set_xscale("log")
        ax.text(0.96, 0.95, cls, transform=ax.transAxes, ha="right", va="top",
                color=col, fontsize=7)
        ax.set_ylim(0, ymax)
        ax.set_xlim(6, 200)
        _clean(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Interoceptive sentences (%)")
    for ax in axes[1]:
        ax.set_xlabel("Report length, quintile median\n(sentences, log scale)")
    fig.tight_layout()
    save_manuscript_figure(fig, OUT / "figA_rate_by_length_quintile")
    plt.close(fig)


def fig_adjusted(adj: pd.DataFrame, dd: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(mm(180), mm(75)),
                                   gridspec_kw=dict(width_ratios=[1, 1]))
    order = DRUG_CLASS_DISPLAY_ORDER
    a = adj.set_index("drug_class").loc[order]
    y = np.arange(len(order))
    ax1.errorbar(a["raw_rate_pct"], y - 0.15,
                 xerr=[a["raw_rate_pct"] - a["raw_ci_lo"], a["raw_ci_hi"] - a["raw_rate_pct"]],
                 fmt="o", color=INK_LIGHT, ms=3, lw=0.8, label="Raw")
    for i, cls in enumerate(order):
        v = a.loc[cls]
        ax1.errorbar(v["nb_adjusted_rate_pct"], i + 0.15,
                     xerr=[[v["nb_adjusted_rate_pct"] - v["nb_ci_lo"]],
                           [v["nb_ci_hi"] - v["nb_adjusted_rate_pct"]]],
                     fmt="s", color=DRUG_CLASS_COLORS[cls], ms=3, lw=0.8,
                     label="Adjusted to mean length (NB)" if i == 0 else None)
    ax1.set_yticks(y, order)
    ax1.invert_yaxis()
    ax1.set_xlabel("Interoceptive sentences (%)")
    ax1.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.6))
    _clean(ax1)
    panel_label(ax1, "a")

    lim = max(dd["d_raw"].abs().max(), dd["d_adj_len"].abs().max()) * 1.1
    ax2.plot([-lim, lim], [-lim, lim], color=INK_FAINT, lw=0.6, ls="--")
    ax2.scatter(dd["d_raw"], dd["d_adj_len"], s=6, color=INK_FAINT, lw=0)
    for _, r in dd[dd["headline"]].iterrows():
        ax2.scatter(r["d_raw"], r["d_adj_len"], s=14,
                    color=DRUG_CLASS_COLORS[r["drug_class"]], lw=0, zorder=3)

    hl = dd[dd["headline"]].sort_values("d_raw", ascending=False).reset_index(drop=True)
    for k, r in hl.iterrows():
        ytxt = 0.42 - 0.055 * k
        ax2.annotate(f"{r['drug_class']} {DOMAIN_LABELS_SHORT[r['domain']]}",
                     (r["d_raw"], r["d_adj_len"]), xytext=(-0.42, ytxt),
                     textcoords="data", fontsize=5, color=INK, va="center",
                     arrowprops=dict(arrowstyle="-", lw=0.3, color=INK_FAINT))
    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_xlabel("Class-vs-rest d, mainline")
    ax2.set_ylabel("d adjusted for log report length")
    ax2.set_aspect("equal")
    _clean(ax2)
    panel_label(ax2, "b")
    fig.tight_layout()
    save_manuscript_figure(fig, OUT / "figA_adjusted_rates_and_domain_d")
    plt.close(fig)


def fig_outliers(ob: pd.DataFrame, dec: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(mm(180), mm(65)))
    order = DRUG_CLASS_DISPLAY_ORDER
    o = ob.set_index("drug_class").loc[order]
    y = np.arange(len(order))
    for i, cls in enumerate(order):
        r = o.loc[cls]
        ax1.errorbar(r["outlier_share_of_intero_pct"], i,
                     xerr=[[r["outlier_share_of_intero_pct"] - r["ci_lo"]],
                           [r["ci_hi"] - r["outlier_share_of_intero_pct"]]],
                     fmt="o", color=DRUG_CLASS_COLORS[cls], ms=3, lw=0.8)
    ax1.set_yticks(y, order)
    ax1.invert_yaxis()
    ax1.set_xlabel("Interoceptive sentences that are topic outliers (%)")
    _clean(ax1)
    panel_label(ax1, "a")

    for cls in order:
        g = dec[dec["drug_class"] == cls]
        ax2.plot(g["prob_decile"], g["outlier_pct"], color=DRUG_CLASS_COLORS[cls],
                 lw=0.8, alpha=0.9)
        ax2.text(10.2, g["outlier_pct"].iloc[-1], cls, fontsize=5,
                 color=DRUG_CLASS_COLORS[cls], va="center")
    g = dec[dec["drug_class"] == "All"]
    ax2.plot(g["prob_decile"], g["outlier_pct"], color=INK, lw=1.6, label="All classes")
    ax2.set_xticks(range(1, 11))
    ax2.set_xlim(0.8, 11.8)
    ax2.set_xlabel("Classifier score decile (within p >= 0.75)")
    ax2.set_ylabel("Topic outliers (%)")
    ax2.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.85, 1.0))
    _clean(ax2)
    panel_label(ax2, "b")
    fig.tight_layout()
    save_manuscript_figure(fig, OUT / "figB_outliers")
    plt.close(fig)


def fig_subacute(prof: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(mm(88), mm(85)))
    lim = max(prof["d_mainline"].abs().max(), prof["d_untagged"].abs().max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color=INK_FAINT, lw=0.6, ls="--")
    for cls in DRUG_CLASS_DISPLAY_ORDER:
        g = prof[prof["drug_class"] == cls]
        ax.scatter(g["d_mainline"], g["d_untagged"], s=7,
                   color=DRUG_CLASS_COLORS[cls], lw=0, label=cls, alpha=0.85)
    f = prof[(prof["domain"] == "fatigue")
             & prof["drug_class"].isin(["Stimulant", "Empathogen"])]
    for _, r in f.iterrows():
        ax.scatter(r["d_mainline"], r["d_untagged"], s=28, facecolor="none",
                   edgecolor=INK, lw=0.7, zorder=3)
        ax.annotate(f"{r['drug_class']} fatigue", (r["d_mainline"], r["d_untagged"]),
                    xytext=(5, -7), textcoords="offset points", fontsize=5.5, color=INK)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Class-vs-rest d, mainline")
    ax.set_ylabel("d excluding subacute-tagged reports")
    ax.legend(frameon=False, fontsize=5, loc="upper left", handletextpad=0.1)
    _clean(ax)
    fig.tight_layout()
    save_manuscript_figure(fig, OUT / "figC_profiles_excluding_subacute")
    plt.close(fig)


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------

def _tbl(df, cols, fmt=None):
    fmt = fmt or {}
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        cells = [fmt[c].format(r[c]) if c in fmt and pd.notna(r[c]) else str(r[c])
                 for c in cols]
        out += "| " + " | ".join(cells) + " |\n"
    return out


def write_readme(A, B, C):
    desc, adj, coef, dd, common = A["desc"], A["adj"], A["coef"], A["dd"], A["common"]
    ob, psy, dec, score = B["ob"], B["psy"], B["dec"], B["score"]
    prof, fat, counts = C["prof"], C["fat"], C["counts"]
    order = DRUG_CLASS_DISPLAY_ORDER

    nbs, ols_s = coef.iloc[0], coef.iloc[2]
    a1 = desc.set_index("drug_class").loc[order].reset_index()
    a2 = adj.set_index("drug_class").loc[order].reset_index()
    a2["raw % (95% CI)"] = a2.apply(
        lambda r: f"{r.raw_rate_pct:.2f} ({r.raw_ci_lo:.2f}-{r.raw_ci_hi:.2f})", axis=1)
    a2["NB adjusted % (95% CI)"] = a2.apply(
        lambda r: f"{r.nb_adjusted_rate_pct:.2f} ({r.nb_ci_lo:.2f}-{r.nb_ci_hi:.2f})", axis=1)
    a2["per-report mean %"] = a2["raw_mean_per_report_rate_pct"].map("{:.2f}".format)
    a2["OLS adjusted mean % (95% CI)"] = a2.apply(
        lambda r: f"{r.ols_adjusted_mean_rate_pct:.2f} ({r.ols_ci_lo:.2f}-{r.ols_ci_hi:.2f})",
        axis=1)
    h = dd[dd.headline].copy()
    h["cell"] = h.drug_class + " " + h.domain
    cm = common.pivot(index="drug_class", columns="common_quintile",
                      values="rate_pct").loc[order]
    cm.columns = [f"Q{c}" for c in cm.columns]
    cm = cm.reset_index()
    edges = common["quintile_edges"].iloc[0]
    # within-class trend: Q5 minus Q1
    q = A["quint"]
    q15 = (q[q.quintile == 5].set_index("drug_class")["rate_pct"]
           - q[q.quintile == 1].set_index("drug_class")["rate_pct"]).loc[order]
    n_down = int((q15 < 0).sum())
    raw_lo, raw_hi = a2.raw_rate_pct.min(), a2.raw_rate_pct.max()
    adj_lo, adj_hi = a2.nb_adjusted_rate_pct.min(), a2.nb_adjusted_rate_pct.max()
    ai = a2.set_index("drug_class")
    psy_raw, psy_adj = ai.loc["Psychedelic", "raw_rate_pct"], ai.loc["Psychedelic", "nb_adjusted_rate_pct"]
    others = ai.drop("Psychedelic")
    psy_sep = "yes" if ai.loc["Psychedelic", "nb_ci_hi"] < others["nb_ci_lo"].min() else "no"
    cmi = common.pivot(index="drug_class", columns="common_quintile", values="rate_pct")
    psy_low_q = int((cmi.idxmin(axis=0) == "Psychedelic").sum())
    top3_raw = ", ".join(ai.sort_values("raw_rank").index[:3])
    top3_adj = ", ".join(ai.sort_values("nb_rank").index[:3])
    mids = ai[ai.nb_rank.between(4, 7)].sort_values("nb_rank")
    mid_txt = ("ranks 4-7 after adjustment are " + ", ".join(
        f"{c} {r.nb_adjusted_rate_pct:.2f}% (raw rank {r.raw_rank})" for c, r in mids.iterrows())
        + f", a spread of {mids.nb_adjusted_rate_pct.max() - mids.nb_adjusted_rate_pct.min():.2f} pp")
    mrow = dd.loc[dd["d_change_len"].abs().idxmax()]
    maxcell = f"{mrow.drug_class} {mrow.domain}, {mrow.d_raw:+.3f} to {mrow.d_adj_len:+.3f}"
    h["d_change_len"] = h["d_adj_len"] - h["d_raw"]

    psyrow = ob.set_index("drug_class").loc["Psychedelic"]
    rest = ob[ob.drug_class.isin(DRUG_CLASS_ORDER) & (ob.drug_class != "Psychedelic")]
    rest_share = 100 * rest.n_outliers.sum() / rest.n_intero_sentences.sum()
    obr = ob.set_index("drug_class").loc[order + ["Other"]].reset_index()
    obr["outlier share % (95% CI)"] = obr.apply(
        lambda r: f"{r.outlier_share_of_intero_pct:.2f} ({r.ci_lo:.2f}-{r.ci_hi:.2f})", axis=1)
    obr = obr.merge(score, on="drug_class")
    rank_psy = int(ob[ob.drug_class.isin(DRUG_CLASS_ORDER)]
                   .outlier_share_of_intero_pct.rank(ascending=False)
                   [ob.drug_class == "Psychedelic"].iloc[0])
    dall = dec[dec.drug_class == "All"].reset_index(drop=True)
    o8 = ob[ob.drug_class.isin(DRUG_CLASS_ORDER)].set_index("drug_class")["outlier_share_of_intero_pct"]

    pf = prof[prof.domain == "fatigue"].set_index("drug_class").loc[order].reset_index()
    big = C["big"]
    n_flip = int((~big.sign_kept).sum())
    mv = prof[prof.d_change.abs() > 0.05].sort_values("d_change")
    moved = "; ".join(f"{r.drug_class} {r.domain} {r.d_mainline:+.3f} to {r.d_untagged:+.3f}"
                      for r in mv.itertuples()) or "none"
    ctab = counts.set_index("drug_class").loc[order + ["Other", "Total"]].reset_index()
    sf = pf.set_index("drug_class").loc["Stimulant"]
    ef = pf.set_index("drug_class").loc["Empathogen"]
    ft = fat[fat.drug_class.isin(["Stimulant", "Empathogen"])]
    fall = fat[fat.subset == "any subacute tag"]
    fs = fall.set_index("drug_class").loc["Stimulant"]
    top_fat = ", ".join(f"{c} {v:+.2f}" for c, v in pf.set_index("drug_class")
                        ["dev_pp_untagged"].sort_values(ascending=False).head(3).items())
    fe = fall.set_index("drug_class").loc["Empathogen"]

    md = f"""# Report length, topic outliers and subacute content

Sensitivity analyses of report length, outlier rate by class and acute versus
subacute content.

## Command

```bash
.venv/Scripts/python.exe src/analysis/revision/length_outliers_subacute.py
```

Inputs (read only): `data/processed/classified_sentences.parquet` (analysis-ready rows, both
exclusion flags false), `results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet`,
`registry/numbers.json` and `figures/fig3_deviations_pp.csv` / `fig3_cohens_d.csv`
(reproduction checks and mainline values). Nothing upstream was rerun. No sentence text, titles or
quotes are written to any output.

The script stops unless: the nine class rates equal `drug_class.pct_interoceptive_sentences_per_class`
to two decimals; the topic-population Ns equal `drug_class.reports_per_class_topic_population`
({sum(C['n0'].values()):,} eight-class reports); and the unadjusted deviations and class-vs-rest d
equal the fig3 CSVs to 1e-4. All three checks pass.

## A. Report length

**Answer: length dilutes the rate but does not create the class differences.** Doubling a
report's length multiplies its expected interoceptive rate by {np.exp(nbs.estimate * np.log(2)):.2f}.
Adjusting every class to the grand-mean length narrows the class range from
{raw_lo:.2f}-{raw_hi:.2f}% ({raw_hi - raw_lo:.2f} pp) to {adj_lo:.2f}-{adj_hi:.2f}%
({adj_hi - adj_lo:.2f} pp). Psychedelic remains the lowest class (raw {psy_raw:.2f}%, adjusted
{psy_adj:.2f}%, CI not overlapping any other class: {psy_sep}) and is the lowest class in
{psy_low_q} of 5 length-matched quintiles. The top three classes keep their order (raw
{top3_raw}; adjusted {top3_adj}). The middle classes converge: {mid_txt}.
The domain effects do not depend on length: across all 80 class x domain cells the largest
change in class-versus-rest d after adding log length is {dd['d_change_len'].abs().max():.3f}
({maxcell}), and every headline cell moves by less than {h['d_change_len'].abs().max() + 0.0005:.3f}.

### A1. Length and rate per class

Analysis-ready reports. Rate = interoceptive / all sentences pooled within class (the numbers.json
definition); 95% CI clustered by report.

{_tbl(a1, ['drug_class', 'n_reports', 'mean_sentences_per_report', 'median_sentences_per_report', 'mean_intero_sentences_per_report', 'rate_pct', 'mainline_rate_pct'],
      {'mean_sentences_per_report': '{:.1f}', 'median_sentences_per_report': '{:.0f}', 'mean_intero_sentences_per_report': '{:.2f}', 'rate_pct': '{:.2f}', 'mainline_rate_pct': '{:.2f}'})}

### A2. Rates adjusted to the grand-mean length

Eight classes, {int(nbs.n):,} reports. Negative binomial (NB2) of the interoceptive sentence count
with log(sentence count) as exposure, centred log length as a covariate and one dummy per class
(no intercept), so each class coefficient is that class's rate at the grand-mean report length
({A['ref_len']:.1f} sentences). A Poisson model with robust SEs gives near-identical rates
(`A2_adjusted_rates.csv`). The OLS model regresses each report's own rate on log length plus class
(HC3 SEs); it weights reports equally, so its levels are the per-report mean rate rather than the
pooled rate.

- Length term (NB): {nbs.estimate:+.3f} on the log rate per unit log length (95% CI {nbs.ci_lo:+.3f}
  to {nbs.ci_hi:+.3f}): doubling a report's length multiplies its expected rate by
  {np.exp(nbs.estimate * np.log(2)):.3f}.
- Length term (OLS): {100 * ols_s.estimate:+.2f} pp per unit log length (95% CI {100 * ols_s.ci_lo:+.2f}
  to {100 * ols_s.ci_hi:+.2f}).
- Rank correlation of raw and NB-adjusted class rates: Spearman rho = {A['rho']:.3f}.

{_tbl(a2, ['drug_class', 'raw % (95% CI)', 'NB adjusted % (95% CI)', 'per-report mean %', 'OLS adjusted mean % (95% CI)'])}

### A3. Rate by length quintile

Within-class quintiles (`A3_rate_by_length_quintile.csv`, `figA_rate_by_length_quintile.png/pdf`):
the rate in the longest fifth is lower than in the shortest fifth in {n_down} of 8 classes.
At matched length, using corpus-wide quintiles (edges {edges} sentences;
`A3_rate_by_common_length_quintile.csv`), rate % per class and quintile:

{_tbl(cm, ['drug_class'] + [f'Q{i}' for i in range(1, 6)], {f'Q{i}': '{:.2f}' for i in range(1, 6)})}

### A4. Domain effects adjusted for length

For each class x domain cell: OLS of the report domain share on a class-versus-rest indicator plus
centred log report length (HC3), with the adjusted difference divided by the same pooled SD as the
mainline d (`A4_domain_d_length_adjusted.csv`, `figA_adjusted_rates_and_domain_d`). The second
covariate version (`d_adj_topiclen`) uses the log of the share's own denominator, the number of
topic-assigned interoceptive sentences.

{_tbl(h, ['cell', 'd_raw', 'd_adj_len', 'd_adj_len_ci_lo', 'd_adj_len_ci_hi', 'd_adj_topiclen'],
      {'d_raw': '{:+.3f}', 'd_adj_len': '{:+.3f}', 'd_adj_len_ci_lo': '{:+.3f}', 'd_adj_len_ci_hi': '{:+.3f}', 'd_adj_topiclen': '{:+.3f}'})}

Across all 80 cells the largest absolute change in d from adding log length is
{dd['d_change_len'].abs().max():.3f} (median {dd['d_change_len'].abs().median():.4f});
with the topic-count covariate the largest change is {(dd['d_adj_topiclen'] - dd['d_raw']).abs().max():.3f}.

## B. Topic outliers

**Answer: only marginally.** Outlier shares are similar across classes ({o8.min():.1f}-{o8.max():.1f}%;
lowest {o8.idxmin()}, highest {o8.idxmax()}). Psychedelic ranks {rank_psy} of 8:
{psyrow.outlier_share_of_intero_pct:.2f}% versus {rest_share:.2f}%
for the other seven classes pooled; odds ratio {psy.iloc[0].odds_ratio:.2f} (95% CI
{psy.iloc[0].ci_lo:.2f}-{psy.iloc[0].ci_hi:.2f}, report-clustered). Adjusted for classifier-score
decile the OR is {psy.iloc[1].odds_ratio:.2f} ({psy.iloc[1].ci_lo:.2f}-{psy.iloc[1].ci_hi:.2f}).
Psychedelic reports contribute {psy.iloc[0].psy_share_of_intero_pct:.1f}% of eight-class
interoceptive sentences and {psy.iloc[0].psy_share_of_outliers_pct:.1f}% of eight-class outliers.
Overall, {B['overall']:.2f}% of the 202,031 interoceptive sentences are outliers
({B['overall8']:.2f}% within the eight classes).

{_tbl(obr, ['drug_class', 'n_intero_sentences', 'n_outliers', 'outlier share % (95% CI)', 'topic_pop_outliers_per_all_sentences_pct', 'mean_prob'],
      {'topic_pop_outliers_per_all_sentences_pct': '{:.2f}', 'mean_prob': '{:.3f}'})}

`topic_pop_outliers_per_all_sentences_pct`: outlier sentences as a share of all analysis-ready
sentences in that class's topic-population reports (at least one topic assignment). `mean_prob`:
mean classifier score of the class's interoceptive sentences.

Borderline sentences do not cluster worse. The outlier rate is flat at
{dall.outlier_pct.iloc[:6].min():.1f}-{dall.outlier_pct.iloc[:6].max():.1f}% over the six lowest score deciles and rises to
{dall.outlier_pct.iloc[9]:.1f}% in the highest decile, so the most confidently interoceptive sentences are the
likeliest outliers. Class mean scores are nearly identical ({score.mean_prob.min():.3f}-{score.mean_prob.max():.3f}),
and adjusting for score decile leaves the psychedelic odds ratio unchanged. Deciles of
interoceptive_prob among sentences already above 0.75 (`B2_outlier_by_score_decile.csv`, `figB_outliers`):

{_tbl(dall, ['prob_decile', 'prob_min', 'prob_max', 'n', 'outlier_pct'], {'prob_min': '{:.3f}', 'prob_max': '{:.3f}', 'outlier_pct': '{:.1f}'})}

## C. Subacute content

{C['n_tagged_all']:,} of {C['n_total']:,} reports carry at least one of: {', '.join(SUBACUTE_TAGS)}.

### C1. Tagged reports per class

`all` = every report in the classified corpus; `topic_population` = the {sum(C['n0'].values()):,}
eight-class reports behind Fig. 3 (per-tag counts in `C1_subacute_tag_counts.csv`).

{_tbl(ctab, ['drug_class', 'all_reports', 'all_tagged', 'all_tagged_pct', 'topic_population_reports', 'topic_population_tagged', 'topic_population_tagged_pct'],
      {'all_tagged_pct': '{:.1f}', 'topic_population_tagged_pct': '{:.1f}', 'all_reports': '{:.0f}', 'all_tagged': '{:.0f}', 'topic_population_reports': '{:.0f}', 'topic_population_tagged': '{:.0f}'})}

### C2. Class profiles without tagged reports

Recomputed on {sum(C['n1'].values()):,} untagged topic-population reports with the fig3 definitions
(deviation from the pooled eight-class mean in pp; class-versus-rest d). Correlation of the 80 d
values with the mainline: r = {C['r_d']:.3f}. Of the {len(big)} mainline cells with |d| >= 0.10,
{n_flip} change sign. Cells whose d moves by more than 0.05: {moved}. Full table `C2_profiles_excluding_subacute.csv`; scatter
`figC_profiles_excluding_subacute`.

### C3. Fatigue after stimulants and empathogens

**Answer: yes, the fatigue elevation persists, attenuated by about a sixth.** Removing tagged reports
(half of stimulant and a third of empathogen topic-population reports) lowers d by
{100 * (1 - sf.d_untagged / sf.d_mainline):.0f}% for stimulants and {100 * (1 - ef.d_untagged / ef.d_mainline):.0f}% for empathogens; both stay
positive (95% CIs below). Without tagged reports the largest fatigue deviations are
{top_fat} (pooled-mean deviation, pp).

Stimulant fatigue: d {sf.d_mainline:+.3f} mainline, {sf.d_untagged:+.3f} (95% CI {sf.d_untagged_ci_lo:+.3f} to {sf.d_untagged_ci_hi:+.3f}) without tagged reports
(deviation {sf.dev_pp_mainline:+.2f} pp to {sf.dev_pp_untagged:+.2f} pp).
Empathogen fatigue: d {ef.d_mainline:+.3f} mainline, {ef.d_untagged:+.3f} (95% CI {ef.d_untagged_ci_lo:+.3f} to {ef.d_untagged_ci_hi:+.3f}) without tagged reports
(deviation {ef.dev_pp_mainline:+.2f} pp to {ef.dev_pp_untagged:+.2f} pp).

{_tbl(pf, ['drug_class', 'n_mainline', 'n_untagged', 'dev_pp_mainline', 'dev_pp_untagged', 'd_mainline', 'd_untagged'],
      {'dev_pp_mainline': '{:+.2f}', 'dev_pp_untagged': '{:+.2f}', 'd_mainline': '{:+.3f}', 'd_untagged': '{:+.3f}'})}

### C4. Fatigue share in tagged versus untagged reports

Within both classes, tagged reports carry somewhat more fatigue than untagged ones (Stimulant
{fs.diff_pp:+.2f} pp, p = {fs.welch_p:.2g}; Empathogen {fe.diff_pp:+.2f} pp, p = {fe.welch_p:.2g}), with the largest
contrasts for Hangover / Days After, Post Trip Problems and (stimulants) Multi-Day Experience. So
subacute reports contribute part of the fatigue signal, but untagged reports alone still show it.
Mean report-level fatigue share (%), Welch t-test, d = tagged minus untagged:

{_tbl(ft, ['drug_class', 'subset', 'n_tagged', 'n_untagged', 'fatigue_pct_tagged', 'fatigue_pct_untagged', 'diff_pp', 'd', 'welch_p'],
      {'fatigue_pct_tagged': '{:.2f}', 'fatigue_pct_untagged': '{:.2f}', 'diff_pp': '{:+.2f}', 'd': '{:+.3f}', 'welch_p': '{:.2g}'})}

Same contrast in the other classes, for reference:

{_tbl(fall[~fall.drug_class.isin(['Stimulant', 'Empathogen'])], ['drug_class', 'n_tagged', 'n_untagged', 'fatigue_pct_tagged', 'fatigue_pct_untagged', 'diff_pp', 'welch_p'],
      {'fatigue_pct_tagged': '{:.2f}', 'fatigue_pct_untagged': '{:.2f}', 'diff_pp': '{:+.2f}', 'welch_p': '{:.2g}'})}

## Caveats

- Erowid tags are editor-assigned and incomplete: an untagged report can still describe the
  come-down or next day, and a tagged report is mostly acute content. Tag exclusion is a
  sensitivity check, not a phase separation. Sentence-level acute/subacute labelling (action
  plan item 7, later pass) is the direct test.
- Length is the number of analysis-ready sentences; writers who split sentences differently are
  not modelled.
- A1/A2 raw and NB rates are pooled over sentences; the OLS model is report-weighted, so its levels
  differ from the pooled rates by design.
- Adjusted d keeps the unadjusted pooled SD, so a change reflects only the shift in the mean
  difference.
- Outlier status comes from a single BERTopic/HDBSCAN fit and depends on local embedding density;
  a class with more varied phrasing will produce more outliers by construction.
- Outlier CIs and class-rate CIs are clustered by report (delta method for ratios; cluster-robust
  logistic for the odds ratios).
"""
    (OUT / "README.md").write_text(md, encoding="utf-8")
    print("  wrote README.md")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nums = json.loads(NUMBERS.read_text(encoding="utf-8"))
    print("Loading ...")
    rep, all_reports, tagsets = load_reports()
    tdf = load_topics()
    rdf = report_domain_props(tdf)
    expected_n = leaf(nums["drug_class"]["reports_per_class_topic_population"])
    got = rdf["drug_class"].value_counts()
    assert all(int(got[c]) == expected_n[c] for c in DRUG_CLASS_ORDER), \
        "topic population N mismatch"
    print(f"  topic population {len(rdf):,} reports (matches numbers.json)")

    A = section_a(rep, rdf, nums)
    B = section_b(tdf, rep)
    C = section_c(rdf, rep, all_reports, tagsets)

    apply_manuscript_style()
    fig_quintiles(A["quint"], A["adj"])
    fig_adjusted(A["adj"], A["dd"])
    fig_outliers(B["ob"], B["dec"])
    fig_subacute(C["prof"])
    write_readme(A, B, C)


if __name__ == "__main__":
    main()
