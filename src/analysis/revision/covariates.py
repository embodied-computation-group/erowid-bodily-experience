"""Covariate checks (sensitivity analyses).

A. Gender: split per class, domain shares by gender, gender x difficulty on cardiac.
B. Route of administration: distribution, route-adjusted class profiles,
   cannabis route x difficulty on cardiac.
C. Publication year: cannabis cardiac difficulty contrast by year tertile.
D. Social setting adjusted for class, route and report length.

Run from the repo root:
    .venv/Scripts/python.exe src/analysis/revision/covariates.py

Writes CSVs and figures to results/revision/covariates/. No raw Erowid text is
read beyond what pandas loads; the sentence/title/text columns are never loaded.
All OLS models use HC3 robust standard errors.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy import stats as sp_stats
from statsmodels.stats.multitest import multipletests

_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_root))

from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402
from src.core.style import (  # noqa: E402
    DIFFICULTY_CATS,
    DOMAIN_LABELS_SHORT,
    DOMAIN_ORDER,
    DRUG_CLASS_COLORS,
    DRUG_CLASS_DISPLAY_ORDER,
    DRUG_CLASS_ORDER,
    INK,
    INK_FAINT,
    INK_LIGHT,
    SOCIAL_CATS,
    SOCIAL_COLORS,
    apply_manuscript_style,
    mm,
    panel_label,
    save_manuscript_figure,
)

INPUT = _root / "results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet"
TOPIC_SUMMARY = _root / "results/topic_analysis/pos-repr/llm_reduced/topic_summary.csv"
FIG3_DEV = _root / "figures/fig3_deviations_pp.csv"
FIG4_SOCIAL = _root / "figures/fig4_social_domain_means.csv"
FIG3_D = _root / "figures/fig3_cohens_d.csv"
OUT = _root / "results/revision/covariates"

# Columns read from the sentence table; text columns are deliberately absent.
READ_COLS = ["exp_id", "topic", "intero_domain", "drug_class", "gender",
             "published", "year", "categories", "dose_methods"]
FORBIDDEN = {"sentence", "title", "text"}

SOCIAL_GROUPS = list(SOCIAL_CATS)
SOCIAL_KEYS = {g: g.lower().replace("/", "_").replace(" ", "_") for g in SOCIAL_GROUPS}
ROUTES = ["oral", "smoked/vaporized/inhaled", "insufflated", "injected", "other/unknown"]
ROUTE_MAP = {
    "oral": "oral",
    "smoked": "smoked/vaporized/inhaled",
    "vaporized": "smoked/vaporized/inhaled",
    "inhaled": "smoked/vaporized/inhaled",
    "insufflated": "insufflated",
    "IV": "injected",
    "IM": "injected",
    "SC": "injected",
}
HEADLINE_D = 0.10          # fig3 annotates cells with |d| >= 0.10
_NUMBERS_JSON = _root / "registry" / "numbers.json"


def _manuscript_number(dotted: str):
    """One value from registry/numbers.json (populations are asserted against
    it rather than typed here, so a taxonomy change cannot leave them stale)."""
    import json
    node = json.loads((_NUMBERS_JSON).read_text(encoding="utf-8"))
    for part in dotted.split("."):
        node = node[part]
    return node["value"]


# Expected populations, from numbers.json (topic population minus "Excluded").
EXPECT_DIFF = _manuscript_number("difficulty.n_per_group_mainline")
EXPECT_SOCIAL = _manuscript_number("social.n_per_group")
EXPECT_POP = sum(_manuscript_number("drug_class.reports_per_class_topic_population").values())
EXPECT_POP8 = _manuscript_number("drug_class.eight_class_report_sums")["c"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def d_ci(d, n1, n2):
    se = np.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))
    return d - 1.96 * se, d + 1.96 * se


def fdr(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def mean_ci(x):
    x = np.asarray(x, float)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(len(x))
    return m, m - 1.96 * se, m + 1.96 * se, len(x)


def ols(formula, data):
    return smf.ols(formula, data=data).fit(cov_type="HC3")


def margins(res, data, var, levels):
    """Average predicted value with `var` set to each level (other covariates as
    observed).  Returns {level: (estimate, se, a-vector)}."""
    di = res.model.data.design_info
    V = res.cov_params().values
    b = res.params.values
    out = {}
    for lv in levels:
        d2 = data.copy()
        d2[var] = lv
        X = np.asarray(patsy.build_design_matrices([di], d2)[0])
        a = X.mean(axis=0)
        out[lv] = (float(a @ b), float(np.sqrt(a @ V @ a)), a)
    return out


def wald_terms(res, prefix):
    """Robust joint F-test that all coefficients whose name starts with prefix are 0."""
    names = list(res.params.index)
    idx = [i for i, n in enumerate(names) if n.startswith(prefix)]
    R = np.zeros((len(idx), len(names)))
    for r, i in enumerate(idx):
        R[r, i] = 1.0
    w = res.wald_test(R, use_f=True, scalar=True)
    return float(w.statistic), float(w.pvalue), len(idx)


def lincom(res, weights: dict):
    names = list(res.params.index)
    a = np.zeros(len(names))
    for k, v in weights.items():
        a[names.index(k)] = v
    est = float(a @ res.params.values)
    se = float(np.sqrt(a @ res.cov_params().values @ a))
    z = est / se
    return est, se, est - 1.96 * se, est + 1.96 * se, float(2 * sp_stats.norm.sf(abs(z)))


def safe_csv(df: pd.DataFrame, name: str):
    bad = FORBIDDEN & set(df.columns)
    assert not bad, f"refusing to write text columns {bad}"
    df.to_csv(OUT / name, index=False)
    print(f"  wrote {name}")


def parse_cats(c):
    if c is None:
        return set()
    if isinstance(c, str):
        return {x.strip() for x in c.split(",")}
    return set(c)


def year4(v):
    if v is None:
        return np.nan
    s = str(v).strip()
    if len(s) >= 4 and s[:4].isdigit():
        return float(s[:4])
    return np.nan


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load():
    sdf = apply_report_classes(pd.read_parquet(INPUT, columns=READ_COLS))  # drops "Excluded"
    valid = sdf[sdf["topic"] != -1]
    n_valid = valid.groupby("exp_id").size().rename("n_topic")

    dom = (valid[valid["intero_domain"].isin(DOMAIN_ORDER)]
           .groupby(["exp_id", "intero_domain"]).size().unstack(fill_value=0))
    for d in DOMAIN_ORDER:
        if d not in dom.columns:
            dom[d] = 0
    dom = dom[DOMAIN_ORDER]

    # ten largest interoceptive topics (by non-outlier sentence count)
    tcount = (valid[valid["intero_domain"].isin(DOMAIN_ORDER)]
              .groupby(["topic", "intero_domain"]).size()
              .sort_values(ascending=False))
    top10 = [(int(t), d) for (t, d) in tcount.index[:10]]
    tc = (valid[valid["topic"].isin([t for t, _ in top10])]
          .groupby(["exp_id", "topic"]).size().unstack(fill_value=0))
    tc.columns = [f"topic_{int(c)}" for c in tc.columns]

    meta = valid.drop_duplicates("exp_id").set_index("exp_id")[
        ["drug_class", "gender", "published", "year", "categories", "dose_methods"]]
    rdf = meta.join(n_valid).join(dom, how="left").join(tc, how="left").fillna(
        {c: 0 for c in list(DOMAIN_ORDER) + list(tc.columns)})
    for c in DOMAIN_ORDER:
        rdf[c] = rdf[c] / rdf["n_topic"]
    for c in tc.columns:
        rdf[c] = rdf[c] / rdf["n_topic"]
    rdf["log_n"] = np.log(rdf["n_topic"])

    # groups
    dset, pset = set(DIFFICULTY_CATS["Difficult"]), set(DIFFICULTY_CATS["Positive"])
    cats = rdf["categories"].map(parse_cats)
    rdf["difficulty"] = [("Difficult" if c & dset else "Positive" if c & pset else None)
                         for c in cats]
    soc = []
    for c in cats:
        found = None
        for g, m in SOCIAL_CATS.items():
            if c & set(m):
                found = g
                break
        soc.append(found)
    rdf["social"] = soc

    def route(m):
        if m is None or len(m) == 0:
            return "other/unknown"
        return ROUTE_MAP.get(str(m[0]), "other/unknown")
    rdf["route"] = rdf["dose_methods"].map(route)
    rdf["first_method"] = rdf["dose_methods"].map(
        lambda m: "none" if m is None or len(m) == 0 else str(m[0]))
    rdf["pub_year"] = rdf["published"].map(year4)
    rdf["exp_year"] = rdf["year"].map(year4)
    rdf = rdf.drop(columns=["categories", "dose_methods", "published", "year"])
    rdf = rdf.reset_index()

    topic_names = pd.read_csv(TOPIC_SUMMARY).set_index("topic_id")
    labels = {}
    for t, d in top10:
        words = str(topic_names.loc[t, "top_words"]).split(", ")[:3]
        labels[t] = (f"T{t}: " + ", ".join(words), d)
    return rdf, labels


def check_groups(rdf):
    print("Group-size checks:")
    n = len(rdf)
    n8 = int(rdf["drug_class"].isin(DRUG_CLASS_ORDER).sum())
    rows = [("topic population", n, EXPECT_POP), ("eight-class population", n8, EXPECT_POP8)]
    for g, e in EXPECT_DIFF.items():
        rows.append((f"difficulty {g}", int((rdf["difficulty"] == g).sum()), e))
    for g, e in EXPECT_SOCIAL.items():
        rows.append((f"social {g}", int((rdf["social"] == g).sum()), e))
    out = pd.DataFrame(rows, columns=["group", "computed", "mainline"])
    out["match"] = out["computed"] == out["mainline"]
    print(out.to_string(index=False))
    assert out["match"].all(), "mainline group sizes not reproduced"
    safe_csv(out, "00_group_size_check.csv")


# ---------------------------------------------------------------------------
# A. Gender
# ---------------------------------------------------------------------------

def part_a(rdf, labels):
    print("\nA. Gender")
    # A1 split per class
    rows = []
    for cls in DRUG_CLASS_DISPLAY_ORDER + ["Other", "All eight classes", "All"]:
        if cls == "All eight classes":
            sub = rdf[rdf["drug_class"].isin(DRUG_CLASS_ORDER)]
        elif cls == "All":
            sub = rdf
        else:
            sub = rdf[rdf["drug_class"] == cls]
        g = sub["gender"].fillna("Not Specified")
        rec = {"drug_class": cls, "n_reports": len(sub)}
        for k in ["Male", "Female", "Not Specified"]:
            rec[f"n_{k.lower().replace(' ', '_')}"] = int((g == k).sum())
            rec[f"pct_{k.lower().replace(' ', '_')}"] = round(100 * (g == k).mean(), 2)
        mf = rec["n_male"] + rec["n_female"]
        rec["pct_female_of_mf"] = round(100 * rec["n_female"] / mf, 2)
        rows.append(rec)
    a1 = pd.DataFrame(rows)
    safe_csv(a1, "A1_gender_by_class.csv")

    # A2 domain shares by gender, eight classes
    p8 = rdf[rdf["drug_class"].isin(DRUG_CLASS_ORDER) & rdf["gender"].isin(["Male", "Female"])]
    rows = []
    for d in DOMAIN_ORDER:
        f = p8.loc[p8["gender"] == "Female", d]
        m = p8.loc[p8["gender"] == "Male", d]
        dd = cohens_d(f, m)
        lo, hi = d_ci(dd, len(f), len(m))
        rows.append({"domain": d, "domain_label": DOMAIN_LABELS_SHORT[d],
                     "mean_female": f.mean(), "mean_male": m.mean(),
                     "diff_pp": 100 * (f.mean() - m.mean()),
                     "d_female_minus_male": dd, "d_ci_lo": lo, "d_ci_hi": hi,
                     "p_welch": sp_stats.ttest_ind(f, m, equal_var=False).pvalue,
                     "n_female": len(f), "n_male": len(m)})
    a2 = pd.DataFrame(rows)
    a2["q_fdr"] = fdr(a2["p_welch"])
    # class-adjusted version of the same contrast (gender coefficient, class dummies + log n)
    adj = []
    for d in DOMAIN_ORDER:
        res = ols(f"{d} ~ C(gender, Treatment('Male')) + C(drug_class) + log_n", p8)
        k = "C(gender, Treatment('Male'))[T.Female]"
        adj.append((100 * res.params[k], 100 * res.bse[k], res.pvalues[k]))
    a2["adj_diff_pp"] = [x[0] for x in adj]
    a2["adj_diff_se_pp"] = [x[1] for x in adj]
    a2["adj_p"] = [x[2] for x in adj]
    a2["adj_q_fdr"] = fdr(a2["adj_p"])
    safe_csv(a2, "A2_domain_by_gender.csv")

    rows = []
    for t, (lab, dom) in labels.items():
        c = f"topic_{t}"
        f = p8.loc[p8["gender"] == "Female", c]
        m = p8.loc[p8["gender"] == "Male", c]
        dd = cohens_d(f, m)
        lo, hi = d_ci(dd, len(f), len(m))
        rows.append({"topic_id": t, "topic_label": lab, "domain": dom,
                     "mean_female": f.mean(), "mean_male": m.mean(),
                     "d_female_minus_male": dd, "d_ci_lo": lo, "d_ci_hi": hi,
                     "p_welch": sp_stats.ttest_ind(f, m, equal_var=False).pvalue,
                     "n_female": len(f), "n_male": len(m)})
    a2t = pd.DataFrame(rows)
    a2t["q_fdr"] = fdr(a2t["p_welch"])
    safe_csv(a2t, "A2_top10_topics_by_gender.csv")

    # A3 gender x difficulty on cardiac (all classes in the difficulty population)
    pdg = rdf[rdf["difficulty"].notna() & rdf["gender"].isin(["Male", "Female"])].copy()
    pdg["difficult"] = (pdg["difficulty"] == "Difficult").astype(int)
    pdg["female"] = (pdg["gender"] == "Female").astype(int)
    res = ols("cardiac ~ difficult * female + C(drug_class) + log_n", pdg)
    rows = []
    for name, w in [("difficult effect, male", {"difficult": 1}),
                    ("difficult effect, female", {"difficult": 1, "difficult:female": 1}),
                    ("female effect, positive reports", {"female": 1}),
                    ("difficult x female interaction", {"difficult:female": 1})]:
        est, se, lo, hi, p = lincom(res, w)
        rows.append({"term": name, "estimate_pp": 100 * est, "se_pp": 100 * se,
                     "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi, "p": p})
    a3 = pd.DataFrame(rows)
    a3["n_reports"] = int(res.nobs)
    # raw cells and d within gender
    cells = []
    for g in ["Male", "Female"]:
        sub = pdg[pdg["gender"] == g]
        a = sub.loc[sub["difficult"] == 1, "cardiac"]
        b = sub.loc[sub["difficult"] == 0, "cardiac"]
        dd = cohens_d(a, b)
        lo, hi = d_ci(dd, len(a), len(b))
        cells.append({"gender": g, "n_difficult": len(a), "n_positive": len(b),
                      "cardiac_difficult_pct": 100 * a.mean(),
                      "cardiac_positive_pct": 100 * b.mean(),
                      "d_difficult_minus_positive": dd, "d_ci_lo": lo, "d_ci_hi": hi,
                      "p_welch": sp_stats.ttest_ind(a, b, equal_var=False).pvalue})
    safe_csv(a3, "A3_cardiac_gender_x_difficulty_ols.csv")
    safe_csv(pd.DataFrame(cells), "A3_cardiac_difficulty_by_gender_cells.csv")
    return a1, a2, a2t, a3, pd.DataFrame(cells)


# ---------------------------------------------------------------------------
# B. Route
# ---------------------------------------------------------------------------

def part_b(rdf):
    print("\nB. Route")
    rows = []
    for cls in DRUG_CLASS_DISPLAY_ORDER + ["Other", "All"]:
        sub = rdf if cls == "All" else rdf[rdf["drug_class"] == cls]
        rec = {"drug_class": cls, "n_reports": len(sub)}
        for r in ROUTES:
            rec[f"n_{r}"] = int((sub["route"] == r).sum())
        for r in ROUTES:
            rec[f"pct_{r}"] = round(100 * (sub["route"] == r).mean(), 2)
        rows.append(rec)
    b1 = pd.DataFrame(rows)
    safe_csv(b1, "B1_route_by_class.csv")
    fm = rdf.groupby(["first_method", "route"]).size().rename("n_reports").reset_index()
    safe_csv(fm.sort_values("n_reports", ascending=False), "B1_first_method_to_route_map.csv")

    # B2 route-adjusted class profiles (eight classes)
    p8 = rdf[rdf["drug_class"].isin(DRUG_CLASS_ORDER)].copy()
    w = p8["drug_class"].value_counts().reindex(DRUG_CLASS_ORDER) / len(p8)
    ref_dev = pd.read_csv(FIG3_DEV).set_index("drug_class")
    ref_d = pd.read_csv(FIG3_D).set_index("drug_class")
    rows = []
    for d in DOMAIN_ORDER:
        pooled = p8[d].mean()
        unadj = {c: 100 * (p8.loc[p8["drug_class"] == c, d].mean() - pooled)
                 for c in DRUG_CLASS_ORDER}
        fits = {
            "length_only": ols(f"{d} ~ C(drug_class) + log_n", p8),
            "route_length": ols(f"{d} ~ C(drug_class) + C(route, Treatment('oral')) + log_n", p8),
        }
        mg = {k: margins(r, p8, "drug_class", DRUG_CLASS_ORDER) for k, r in fits.items()}
        route_F, route_p, _ = wald_terms(fits["route_length"], "C(route")
        for c in DRUG_CLASS_ORDER:
            rec = {"drug_class": c, "domain": d, "domain_label": DOMAIN_LABELS_SHORT[d],
                   "unadj_dev_pp": unadj[c], "mainline_fig3_dev_pp": ref_dev.loc[c, d],
                   "mainline_fig3_d": ref_d.loc[c, d]}
            for k, m in mg.items():
                ref = sum(w[cc] * m[cc][0] for cc in DRUG_CLASS_ORDER)
                a = m[c][2] - sum(w[cc] * m[cc][2] for cc in DRUG_CLASS_ORDER)
                V = fits[k].cov_params().values
                se = float(np.sqrt(a @ V @ a))
                rec[f"adj_{k}_dev_pp"] = 100 * (m[c][0] - ref)
                rec[f"adj_{k}_se_pp"] = 100 * se
            rec["route_F"] = route_F
            rec["route_p"] = route_p
            rows.append(rec)
    b2 = pd.DataFrame(rows)
    b2["shift_pp"] = b2["adj_route_length_dev_pp"] - b2["unadj_dev_pp"]
    b2["headline"] = b2["mainline_fig3_d"].abs() >= HEADLINE_D
    b2["sign_change"] = np.sign(b2["adj_route_length_dev_pp"]) != np.sign(b2["unadj_dev_pp"])
    b2["moves_gt_1pp"] = b2["shift_pp"].abs() > 1.0
    b2["flag"] = b2["headline"] & (b2["sign_change"] | b2["moves_gt_1pp"])
    b2["unadj_matches_fig3"] = (b2["unadj_dev_pp"] - b2["mainline_fig3_dev_pp"]).abs() < 1e-3
    assert b2["unadj_matches_fig3"].all(), "unadjusted deviations do not reproduce fig3"
    safe_csv(b2, "B2_route_adjusted_class_profiles.csv")
    wide = b2.pivot(index="drug_class", columns="domain", values="adj_route_length_dev_pp")
    wide = wide.loc[DRUG_CLASS_DISPLAY_ORDER, DOMAIN_ORDER].round(3).reset_index()
    safe_csv(wide, "B2_route_adjusted_deviations_pp_wide.csv")

    # B3 cannabis route x difficulty
    cb = rdf[(rdf["drug_class"] == "Cannabinoid") & rdf["difficulty"].notna()
             & rdf["route"].isin(["oral", "smoked/vaporized/inhaled"])].copy()
    cb["difficult"] = (cb["difficulty"] == "Difficult").astype(int)
    cb["smoked"] = (cb["route"] == "smoked/vaporized/inhaled").astype(int)
    rows = []
    for r in ["oral", "smoked/vaporized/inhaled"]:
        for g in ["Difficult", "Positive"]:
            v = cb.loc[(cb["route"] == r) & (cb["difficulty"] == g), "cardiac"]
            m, lo, hi, n = mean_ci(v)
            rows.append({"route": r, "difficulty": g, "n": n, "cardiac_pct": 100 * m,
                         "ci_lo_pct": 100 * lo, "ci_hi_pct": 100 * hi})
    b3c = pd.DataFrame(rows)
    rows = []
    for r in ["oral", "smoked/vaporized/inhaled"]:
        a = cb.loc[(cb["route"] == r) & (cb["difficult"] == 1), "cardiac"]
        b = cb.loc[(cb["route"] == r) & (cb["difficult"] == 0), "cardiac"]
        dd = cohens_d(a, b)
        lo, hi = d_ci(dd, len(a), len(b))
        rows.append({"route": r, "n_difficult": len(a), "n_positive": len(b),
                     "d_difficult_minus_positive": dd, "d_ci_lo": lo, "d_ci_hi": hi,
                     "p_welch": sp_stats.ttest_ind(a, b, equal_var=False).pvalue})
    b3d = pd.DataFrame(rows)
    # route share among all cannabinoid reports (not just difficulty pop)
    res = ols("cardiac ~ difficult * smoked + log_n", cb)
    rows = []
    for name, wts in [("difficult effect, oral", {"difficult": 1}),
                      ("difficult effect, smoked/vaporized", {"difficult": 1, "difficult:smoked": 1}),
                      ("smoked vs oral, positive reports", {"smoked": 1}),
                      ("difficult x smoked interaction", {"difficult:smoked": 1})]:
        est, se, lo, hi, p = lincom(res, wts)
        rows.append({"term": name, "estimate_pp": 100 * est, "se_pp": 100 * se,
                     "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi, "p": p})
    b3o = pd.DataFrame(rows)
    b3o["n_reports"] = int(res.nobs)
    safe_csv(b3c, "B3_cannabis_cardiac_route_x_difficulty_cells.csv")
    safe_csv(b3d, "B3_cannabis_cardiac_d_by_route.csv")
    safe_csv(b3o, "B3_cannabis_cardiac_route_x_difficulty_ols.csv")
    return b1, b2, b3c, b3d, b3o


# ---------------------------------------------------------------------------
# C. Year (cannabis)
# ---------------------------------------------------------------------------

def part_c(rdf):
    print("\nC. Year")
    out_cells, out_ols = [], []
    for ycol, label in [("pub_year", "publication year"), ("exp_year", "experience year")]:
        cb = rdf[(rdf["drug_class"] == "Cannabinoid") & rdf["difficulty"].notna()
                 & rdf[ycol].between(1950, 2026)].copy()
        cb["difficult"] = (cb["difficulty"] == "Difficult").astype(int)
        cb["tertile"] = pd.qcut(cb[ycol], 3, labels=["T1", "T2", "T3"], duplicates="drop")
        for t, sub in cb.groupby("tertile", observed=True):
            a = sub.loc[sub["difficult"] == 1, "cardiac"]
            b = sub.loc[sub["difficult"] == 0, "cardiac"]
            dd = cohens_d(a, b)
            lo, hi = d_ci(dd, len(a), len(b))
            out_cells.append({
                "year_variable": label, "tertile": str(t),
                "year_min": int(sub[ycol].min()), "year_max": int(sub[ycol].max()),
                "n_difficult": len(a), "n_positive": len(b),
                "cardiac_all_pct": 100 * sub["cardiac"].mean(),
                "cardiac_difficult_pct": 100 * a.mean(),
                "cardiac_positive_pct": 100 * b.mean(),
                "d_difficult_minus_positive": dd, "d_ci_lo": lo, "d_ci_hi": hi,
                "p_welch": sp_stats.ttest_ind(a, b, equal_var=False).pvalue})
        cb["year_dec"] = (cb[ycol] - 2010) / 10.0
        res = ols("cardiac ~ difficult * year_dec", cb)
        for name, wts in [("difficult effect at 2010", {"difficult": 1}),
                          ("year (per decade), positive reports", {"year_dec": 1}),
                          ("difficult x year (per decade)", {"difficult:year_dec": 1})]:
            est, se, lo, hi, p = lincom(res, wts)
            out_ols.append({"year_variable": label, "term": name,
                            "estimate_pp": 100 * est, "se_pp": 100 * se,
                            "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi, "p": p,
                            "n_reports": int(res.nobs)})
    c1, c2 = pd.DataFrame(out_cells), pd.DataFrame(out_ols)
    safe_csv(c1, "C_cannabis_cardiac_by_year_tertile.csv")
    safe_csv(c2, "C_cannabis_cardiac_difficult_x_year_ols.csv")
    return c1, c2


# ---------------------------------------------------------------------------
# D. Social setting adjusted
# ---------------------------------------------------------------------------

def part_d(rdf):
    print("\nD. Social setting")
    ps = rdf[rdf["social"].notna()].copy()
    ref = pd.read_csv(FIG4_SOCIAL).set_index("domain")
    rows = []
    for d in DOMAIN_ORDER:
        res = ols(f"{d} ~ C(social, Treatment('Alone')) + C(drug_class) "
                  f"+ C(route, Treatment('oral')) + log_n", ps)
        mg = margins(res, ps, "social", SOCIAL_GROUPS)
        F, p, q = wald_terms(res, "C(social")
        # same test without covariates, HC3: separates adjustment from robust SEs
        res0 = ols(f"{d} ~ C(social, Treatment('Alone'))", ps)
        F0, p0, _ = wald_terms(res0, "C(social")
        rec = {"domain": d, "domain_label": DOMAIN_LABELS_SHORT[d]}
        for g in SOCIAL_GROUPS:
            k = SOCIAL_KEYS[g]
            m, lo, hi, n = mean_ci(ps.loc[ps["social"] == g, d])
            rec[f"unadj_mean_{k}"] = m
            rec[f"unadj_ci_lo_{k}"] = lo
            rec[f"unadj_ci_hi_{k}"] = hi
            est, se, _ = mg[g]
            rec[f"adj_mean_{k}"] = est
            rec[f"adj_ci_lo_{k}"] = est - 1.96 * se
            rec[f"adj_ci_hi_{k}"] = est + 1.96 * se
            rec[f"n_{k}"] = n
        rec["mainline_F"] = ref.loc[d, "F"]
        rec["mainline_q"] = ref.loc[d, "q"]
        rec["mainline_significant"] = bool(ref.loc[d, "significant"])
        rec["unadj_robust_F"] = F0
        rec["unadj_robust_p"] = p0
        rec["adj_F"] = F
        rec["adj_df_num"] = q
        rec["adj_p"] = p
        um = [rec[f"unadj_mean_{SOCIAL_KEYS[g]}"] for g in SOCIAL_GROUPS]
        am = [rec[f"adj_mean_{SOCIAL_KEYS[g]}"] for g in SOCIAL_GROUPS]
        rec["unadj_range_pp"] = 100 * (max(um) - min(um))
        rec["adj_range_pp"] = 100 * (max(am) - min(am))
        rec["unadj_highest"] = SOCIAL_GROUPS[int(np.argmax(um))]
        rec["adj_highest"] = SOCIAL_GROUPS[int(np.argmax(am))]
        rec["unadj_lowest"] = SOCIAL_GROUPS[int(np.argmin(um))]
        rec["adj_lowest"] = SOCIAL_GROUPS[int(np.argmin(am))]
        rec["n_model"] = int(res.nobs)
        rows.append(rec)
    dd = pd.DataFrame(rows)
    dd["unadj_robust_q"] = fdr(dd["unadj_robust_p"])
    dd["adj_q"] = fdr(dd["adj_p"])
    dd["adj_significant"] = dd["adj_q"] < 0.05
    dd["unadj_means_match_fig4"] = np.isclose(
        dd["unadj_mean_alone"].values, ref.loc[DOMAIN_ORDER, "mean_alone"].values)
    assert dd["unadj_means_match_fig4"].all()
    dd["survives"] = dd["mainline_significant"] & dd["adj_significant"]
    safe_csv(dd, "D_social_setting_adjusted.csv")
    return dd


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_social(dd):
    import matplotlib.pyplot as plt
    apply_manuscript_style()
    fig, axes = plt.subplots(2, 5, figsize=(mm(183), mm(85)), sharex=True)
    x = np.arange(len(SOCIAL_GROUPS))
    for ax, (_, r) in zip(axes.flat, dd.iterrows()):
        for off, kind, filled in [(-0.12, "unadj", False), (0.12, "adj", True)]:
            for i, g in enumerate(SOCIAL_GROUPS):
                k = SOCIAL_KEYS[g]
                m = 100 * r[f"{kind}_mean_{k}"]
                lo, hi = 100 * r[f"{kind}_ci_lo_{k}"], 100 * r[f"{kind}_ci_hi_{k}"]
                col = SOCIAL_COLORS[g]
                ax.plot([i + off, i + off], [lo, hi], color=col, lw=0.8)
                ax.plot([i + off], [m], marker="o", ms=3.2,
                        mfc=col if filled else "white", mec=col, mew=0.8)
            ys = [100 * r[f"{kind}_mean_{SOCIAL_KEYS[g]}"] for g in SOCIAL_GROUPS]
            ax.plot(x + off, ys, color=INK_LIGHT if filled else INK_FAINT,
                    lw=0.6, ls="-" if filled else "--", zorder=0)
        star = lambda q: "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "n.s."
        ax.set_title(f"{r['domain_label']}\nunadj {star(r['mainline_q'])} | adj {star(r['adj_q'])}",
                     fontsize=6, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(["Alone", "Small\ngroup", "Large/\npublic"])
        ax.set_xlim(-0.5, 2.5)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean share (%)")
    # key inside first panel
    ax0 = axes[0, 0]
    ax0.plot([], [], marker="o", ms=3.2, mfc="white", mec=INK_LIGHT, ls="--",
             color=INK_FAINT, lw=0.6, label="unadjusted")
    ax0.plot([], [], marker="o", ms=3.2, mfc=INK_LIGHT, mec=INK_LIGHT, ls="-",
             color=INK_LIGHT, lw=0.6, label="adjusted")
    ax0.legend(loc="best", frameon=False, fontsize=5, handlelength=1.6)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    save_manuscript_figure(fig, OUT / "D_social_adjusted_vs_unadjusted")
    plt.close(fig)


def fig_route(b2):
    import matplotlib.pyplot as plt
    apply_manuscript_style()
    fig, ax = plt.subplots(figsize=(mm(89), mm(80)))
    lim = 1.1 * max(b2["unadj_dev_pp"].abs().max(), b2["adj_route_length_dev_pp"].abs().max())
    ax.plot([-lim, lim], [-lim, lim], color=INK_FAINT, lw=0.6, zorder=0)
    ax.axhline(0, color=INK_FAINT, lw=0.4, zorder=0)
    ax.axvline(0, color=INK_FAINT, lw=0.4, zorder=0)
    for c in DRUG_CLASS_DISPLAY_ORDER:
        s = b2[b2["drug_class"] == c]
        ax.scatter(s["unadj_dev_pp"], s["adj_route_length_dev_pp"], s=9,
                   color=DRUG_CLASS_COLORS[c], edgecolor="white", linewidth=0.3, label=c)
    for _, r in b2[b2["flag"]].iterrows():
        ax.annotate(f"{r['drug_class'][:4]} {r['domain_label']}",
                    (r["unadj_dev_pp"], r["adj_route_length_dev_pp"]),
                    xytext=(3, -3), textcoords="offset points", fontsize=5, color=INK)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Unadjusted deviation from pooled mean (pp)")
    ax.set_ylabel("Route + length adjusted deviation (pp)")
    ax.legend(loc="upper left", frameon=False, fontsize=5, ncol=2, handletextpad=0.2)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    save_manuscript_figure(fig, OUT / "B2_route_adjusted_vs_unadjusted")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rdf, labels = load()
    check_groups(rdf)
    part_a(rdf, labels)
    _, b2, *_ = part_b(rdf)
    part_c(rdf)
    dd = part_d(rdf)
    fig_route(b2)
    fig_social(dd)
    print("\nDone.")


if __name__ == "__main__":
    main()
