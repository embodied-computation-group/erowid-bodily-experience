"""
Denominator sensitivity of the Fig. 3a fingerprints and the Fig. 4 difficulty contrast.

Mainline (Fig. 3a / Fig. 4): a report's domain share = sentences in that domain /
all its sentences with topic != -1, i.e. the denominator includes the
non-interoceptive topics (substance identity, dose, timing).  Reports in the
topic population with no domain sentence keep all-zero shares.

Alternative: domain share = sentences in that domain / sentences in any of the
ten interoceptive domains.  Shares sum to 1 per report; reports with no
domain sentence have an undefined share and drop out.

Step 1 reproduces figures/fig3_deviations_pp.csv,
fig3_cohens_d.csv, fig4_difficulty_domain_means.csv and
fig4_difficulty_cohens_d.csv exactly (asserted).  Step 2 recomputes the same
tables under the alternative denominator.

Reads metadata columns only (exp_id, topic, intero_domain, drug_class,
categories); writes no text.

Usage:
    .venv/Scripts/python.exe src/analysis/revision/denominator_sensitivity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sp_stats  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402
from src.core.style import (  # noqa: E402
    DIFFICULTY_CATS,
    DIVERGING_CMAP,
    DOMAIN_LABELS_SHORT,
    DOMAIN_ORDER,
    DRUG_CLASS_DISPLAY_ORDER,
    DRUG_CLASS_ORDER,
    INK,
    MIN_N,
    apply_manuscript_style,
    mm,
    save_manuscript_figure,
)

TOPICS_PATH = (_ROOT / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
               / "sentences_with_topics.parquet")
DRAFTS = _ROOT / "figures"
_NUMBERS_JSON = _ROOT / "registry" / "numbers.json"


def _manuscript_number(dotted: str):
    """One value from registry/numbers.json (populations are asserted against
    it rather than typed here, so a taxonomy change cannot leave them stale)."""
    import json
    node = json.loads((_NUMBERS_JSON).read_text(encoding="utf-8"))
    for part in dotted.split("."):
        node = node[part]
    return node["value"]
OUT_DIR = _ROOT / "results" / "revision" / "denominator_sensitivity"

D_THRESHOLD = 0.10       # Fig. 3a annotation threshold (|d| >= 0.10)
VLIM_PP = 7.0            # Fig. 3a colour scale
DOMS = list(DOMAIN_ORDER)
DENOMS = ("mainline", "alternative")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _parse_cats(cats) -> list:
    if cats is None:
        return []
    if isinstance(cats, str):
        return [c.strip() for c in cats.split(",")]
    if hasattr(cats, "__iter__"):
        return list(cats)
    return []


def load_report_table() -> pd.DataFrame:
    """One row per topic-population report: counts per domain, totals, class, difficulty."""
    sdf = pd.read_parquet(TOPICS_PATH, columns=["exp_id", "topic", "intero_domain",
                                                "drug_class", "categories"])
    sdf = apply_report_classes(sdf)  # report-level class; drops "Excluded"
    valid = sdf[sdf["topic"] != -1]
    n_total = valid.groupby("exp_id").size().rename("n_topic_sent")
    dom = valid[valid["intero_domain"].isin(DOMS)]
    counts = (dom.groupby(["exp_id", "intero_domain"]).size()
              .unstack(fill_value=0).reindex(columns=DOMS, fill_value=0))
    meta = valid.drop_duplicates("exp_id").set_index("exp_id")[["drug_class", "categories"]]
    rep = meta.join(n_total).join(counts, how="left")
    rep[DOMS] = rep[DOMS].fillna(0).astype(int)
    rep["n_domain_sent"] = rep[DOMS].sum(axis=1)

    diff_set = set(DIFFICULTY_CATS["Difficult"])
    pos_set = set(DIFFICULTY_CATS["Positive"])
    lab = []
    for cats in rep["categories"]:
        cs = set(_parse_cats(cats))
        lab.append("Difficult" if cs & diff_set else "Positive" if cs & pos_set else None)
    rep["difficulty"] = lab
    rep = rep.drop(columns="categories")
    want = sum(_manuscript_number("drug_class.reports_per_class_topic_population").values())
    assert len(rep) == want, (len(rep), want)
    return rep


def shares(rep: pd.DataFrame, denom: str) -> pd.DataFrame:
    """Per-report domain shares under one denominator (rows dropped if undefined)."""
    if denom == "mainline":
        props = rep[DOMS].div(rep["n_topic_sent"], axis=0)
        keep = rep.index
    else:
        keep = rep.index[rep["n_domain_sent"] > 0]
        props = rep.loc[keep, DOMS].div(rep.loc[keep, "n_domain_sent"], axis=0)
    out = props.copy()
    out["drug_class"] = rep.loc[keep, "drug_class"]
    out["difficulty"] = rep.loc[keep, "difficulty"]
    return out


# ---------------------------------------------------------------------------
# Statistics (identical formulas to fig3_fingerprints.compute_fingerprints and
# difficulty_domain_deepdive._cohens_d / fig4_distress.compute_tables)
# ---------------------------------------------------------------------------

def _cohens_d(g1, g2) -> float:
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return 0.0
    s1, s2 = g1.std(ddof=1), g2.std(ddof=1)
    pooled = np.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
    return 0.0 if pooled == 0 else (g1.mean() - g2.mean()) / pooled


def _fdr(p) -> np.ndarray:
    return multipletests(p, method="fdr_bh")[1]


def fingerprints(sh: pd.DataFrame):
    rdf = sh[sh["drug_class"].isin(DRUG_CLASS_ORDER)]
    pooled_mean = rdf[DOMS].mean()
    dev, dvals, n = {}, {}, {}
    for cls in DRUG_CLASS_ORDER:
        m = rdf["drug_class"] == cls
        a, b = rdf.loc[m, DOMS], rdf.loc[~m, DOMS]
        n[cls] = int(m.sum())
        dev[cls] = (a.mean() - pooled_mean) * 100.0
        na, nb = len(a), len(b)
        sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
        dvals[cls] = (a.mean() - b.mean()) / sp
    dev = pd.DataFrame(dev).T.loc[DRUG_CLASS_ORDER, DOMS]
    dvals = pd.DataFrame(dvals).T.loc[DRUG_CLASS_ORDER, DOMS]
    return dev, dvals, pd.Series(n), pooled_mean


def difficulty_tables(sh: pd.DataFrame):
    df_d = sh[sh["difficulty"].notna()]
    rows = []
    for dom in DOMS:
        g1 = df_d.loc[df_d["difficulty"] == "Difficult", dom]
        g2 = df_d.loc[df_d["difficulty"] == "Positive", dom]
        _, p = sp_stats.ttest_ind(g1, g2, equal_var=False)
        rows.append({"domain": dom, "mean_difficult": g1.mean(), "n_difficult": len(g1),
                     "mean_positive": g2.mean(), "n_positive": len(g2),
                     "shift": g1.mean() - g2.mean(), "d": _cohens_d(g1, g2), "p": p})
    pooled = pd.DataFrame(rows)
    pooled["q"] = _fdr(pooled["p"].values)

    rows = []
    for cls in DRUG_CLASS_ORDER:
        for dom in DOMS:
            g1 = df_d.loc[(df_d["drug_class"] == cls) & (df_d["difficulty"] == "Difficult"), dom]
            g2 = df_d.loc[(df_d["drug_class"] == cls) & (df_d["difficulty"] == "Positive"), dom]
            enough = len(g1) >= MIN_N and len(g2) >= MIN_N
            if enough:
                d = _cohens_d(g1, g2)
                p = sp_stats.ttest_ind(g1, g2, equal_var=False)[1]
            else:
                d, p = np.nan, np.nan
            rows.append({"drug_class": cls, "domain": dom, "n_difficult": len(g1),
                         "n_positive": len(g2), "sufficient_n": enough, "d": d, "p": p})
    by_class = pd.DataFrame(rows)
    ok = by_class["p"].notna()
    by_class["q"] = np.nan
    by_class.loc[ok, "q"] = _fdr(by_class.loc[ok, "p"].values)
    return pooled, by_class


# ---------------------------------------------------------------------------
# Reproduction checks against the manuscript drafts
# ---------------------------------------------------------------------------

def check_mainline(dev, dvals, pooled, by_class) -> list[str]:
    log = []
    gt_dev = pd.read_csv(DRAFTS / "fig3_deviations_pp.csv", index_col=0).loc[DRUG_CLASS_ORDER, DOMS]
    gt_d = pd.read_csv(DRAFTS / "fig3_cohens_d.csv", index_col=0).loc[DRUG_CLASS_ORDER, DOMS]
    e1 = float((dev.round(4) - gt_dev).abs().max().max())
    e2 = float((dvals.round(4) - gt_d).abs().max().max())
    assert e1 < 1e-9 and e2 < 1e-9, (e1, e2)
    log.append(f"fig3_deviations_pp.csv: 80/80 cells identical at the CSV's 4 dp (max |diff| {e1:.1e})")
    log.append(f"fig3_cohens_d.csv: 80/80 cells identical at the CSV's 4 dp (max |diff| {e2:.1e})")

    gm = pd.read_csv(DRAFTS / "fig4_difficulty_domain_means.csv").set_index("domain").loc[DOMS]
    p = pooled.set_index("domain")
    errs = [float((p[c] - gm[c]).abs().max()) for c in
            ("mean_difficult", "mean_positive", "shift")]
    assert max(errs) < 1e-12, errs
    assert (p["n_difficult"] == gm["n_difficult"]).all() and (p["n_positive"] == gm["n_positive"]).all()
    log.append(f"fig4_difficulty_domain_means.csv: means, shift and Ns identical (max |diff| {max(errs):.1e}); "
               f"n Difficult {int(gm['n_difficult'].iloc[0]):,}, Positive {int(gm['n_positive'].iloc[0]):,}")

    gc = pd.read_csv(DRAFTS / "fig4_difficulty_cohens_d.csv").set_index(["drug_class", "domain"])
    bc = by_class.set_index(["drug_class", "domain"]).loc[gc.index]
    assert (bc["n_difficult"] == gc["n_difficult"]).all() and (bc["n_positive"] == gc["n_positive"]).all()
    for c in ("d", "p", "q"):
        a, b = bc[c].values, gc[c].values
        assert np.array_equal(np.isnan(a), np.isnan(b))
        err = float(np.nanmax(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
        assert err < 1e-9, (c, err)
    log.append(f"fig4_difficulty_cohens_d.csv: {len(gc)} class x domain cells identical in n, d, p, q")
    return log


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _text_on(rgba) -> str:
    r, g, b = mcolors.to_rgb(rgba)
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else INK


def make_figure(res: dict, path_stem: Path) -> list:
    apply_manuscript_style()
    rows = list(DRUG_CLASS_DISPLAY_ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(mm(183), mm(90)))
    fig.subplots_adjust(left=0.13, right=0.88, top=0.92, bottom=0.27, wspace=0.55)
    norm = mcolors.Normalize(-VLIM_PP, VLIM_PP)
    titles = {"mainline": "a  Mainline: share of all topic-assigned sentences",
              "alternative": "b  Alternative: share of interoceptive-domain sentences"}
    for ax, den in zip(axes, DENOMS):
        dev = res[den]["dev"].loc[rows, DOMS]
        dv = res[den]["d"].loc[rows, DOMS]
        n = res[den]["n"]
        im = ax.imshow(dev.values, cmap=DIVERGING_CMAP, norm=norm, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(DOMS)):
                if abs(dv.iloc[i, j]) >= D_THRESHOLD:
                    v = dev.iloc[i, j]
                    ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=5,
                            color=_text_on(DIVERGING_CMAP(norm(v))))
        ax.set_xticks(range(len(DOMS)))
        ax.set_xticklabels([DOMAIN_LABELS_SHORT[d] for d in DOMS], rotation=45,
                           ha="right", fontsize=6)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{c} ({n[c]:,})" for c in rows], fontsize=6)
        ax.set_title(titles[den], loc="left", fontsize=7)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    cax = fig.add_axes([0.905, 0.27, 0.012, 0.65])
    cb = fig.colorbar(im, cax=cax, orientation="vertical")
    cb.set_label("Class mean minus pooled mean (pp)", fontsize=6)
    cb.ax.tick_params(labelsize=5, length=2)
    fig.text(0.01, 0.015, f"Numbers shown where class-vs-rest |d| >= {D_THRESHOLD:.2f}; "
             f"colour scale clipped at +/-{VLIM_PP:.0f} pp. Row labels give n reports.",
             fontsize=5, color=INK)
    paths = save_manuscript_figure(fig, path_stem)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rep = load_report_table()
    log = [f"topic population: {len(rep):,} reports; "
           f"{int((rep['n_domain_sent'] > 0).sum()):,} with >= 1 interoceptive-domain sentence"]

    res = {}
    for den in DENOMS:
        sh = shares(rep, den)
        dev, dvals, n, pooled_mean = fingerprints(sh)
        pooled, by_class = difficulty_tables(sh)
        res[den] = {"dev": dev, "d": dvals, "n": n, "pooled_mean": pooled_mean,
                    "diff_pooled": pooled, "diff_class": by_class}
        if den == "mainline":
            want8 = _manuscript_number("drug_class.eight_class_report_sums")["c"]
            assert int(n.sum()) == want8, (int(n.sum()), want8)
            log += check_mainline(dev, dvals, pooled, by_class)

        dev.round(4).rename_axis("drug_class").to_csv(OUT_DIR / f"{den}_deviations_pp.csv")
        dvals.round(4).rename_axis("drug_class").to_csv(OUT_DIR / f"{den}_cohens_d.csv")
        pooled.to_csv(OUT_DIR / f"{den}_difficulty_pooled.csv", index=False)
        by_class.to_csv(OUT_DIR / f"{den}_difficulty_by_class.csv", index=False)

    # --- n per class ---------------------------------------------------------
    rep8 = rep[rep["drug_class"].isin(DRUG_CLASS_ORDER)]
    n_tab = pd.DataFrame({
        "n_mainline": res["mainline"]["n"], "n_alternative": res["alternative"]["n"]})
    n_tab["n_dropped"] = n_tab["n_mainline"] - n_tab["n_alternative"]
    n_tab["pct_dropped"] = (100 * n_tab["n_dropped"] / n_tab["n_mainline"]).round(2)
    n_tab["mean_domain_sent_per_report"] = rep8.groupby("drug_class")["n_domain_sent"].mean().round(3)
    n_tab["mean_domain_fraction_of_topic_sent"] = (
        (rep8["n_domain_sent"] / rep8["n_topic_sent"]).groupby(rep8["drug_class"]).mean().round(4))
    n_tab = n_tab.loc[list(DRUG_CLASS_DISPLAY_ORDER)]
    n_tab.loc["Total (8 classes)"] = [n_tab["n_mainline"].sum(), n_tab["n_alternative"].sum(),
                                      n_tab["n_dropped"].sum(),
                                      round(100 * n_tab["n_dropped"].sum() / n_tab["n_mainline"].sum(), 2),
                                      round(rep8["n_domain_sent"].mean(), 3),
                                      round((rep8["n_domain_sent"] / rep8["n_topic_sent"]).mean(), 4)]
    n_tab.rename_axis("drug_class").to_csv(OUT_DIR / "n_per_class.csv")

    # --- comparison.csv -----------------------------------------------------
    M, A = res["mainline"], res["alternative"]
    rows = []
    for cls in DRUG_CLASS_DISPLAY_ORDER:
        rank_m = M["dev"].loc[cls].rank(ascending=False)
        rank_a = A["dev"].loc[cls].rank(ascending=False)
        for dom in DOMS:
            dm, da = M["dev"].loc[cls, dom], A["dev"].loc[cls, dom]
            em, ea = M["d"].loc[cls, dom], A["d"].loc[cls, dom]
            rows.append({
                "analysis": "fig3a_class_vs_pooled", "drug_class": cls, "domain": dom,
                "n_mainline": int(M["n"][cls]), "n_alternative": int(A["n"][cls]),
                "mainline_value": round(dm, 4), "alternative_value": round(da, 4),
                "value_unit": "deviation_pp",
                "mainline_d": round(em, 4), "alternative_d": round(ea, 4),
                "mainline_annotated": bool(abs(em) >= D_THRESHOLD),
                "alternative_annotated": bool(abs(ea) >= D_THRESHOLD),
                "mainline_rank_in_class": int(rank_m[dom]),
                "alternative_rank_in_class": int(rank_a[dom]),
                "sign_flip_d": bool(np.sign(em) != np.sign(ea)),
                "annotation_change": bool((abs(em) >= D_THRESHOLD) != (abs(ea) >= D_THRESHOLD)),
            })
    if True:  # pooled difficulty contrast
        pm = M["diff_pooled"].set_index("domain")
        pa = A["diff_pooled"].set_index("domain")
        for dom in DOMS:
            rows.append({
                "analysis": "fig4a_difficult_vs_positive_pooled", "drug_class": "All (incl. Other)",
                "domain": dom,
                "n_mainline": f"{int(pm.loc[dom, 'n_difficult'])}/{int(pm.loc[dom, 'n_positive'])}",
                "n_alternative": f"{int(pa.loc[dom, 'n_difficult'])}/{int(pa.loc[dom, 'n_positive'])}",
                "mainline_value": round(100 * pm.loc[dom, "shift"], 4),
                "alternative_value": round(100 * pa.loc[dom, "shift"], 4),
                "value_unit": "difficult_minus_positive_pp",
                "mainline_d": round(pm.loc[dom, "d"], 4), "alternative_d": round(pa.loc[dom, "d"], 4),
                "mainline_q": pm.loc[dom, "q"], "alternative_q": pa.loc[dom, "q"],
                "mainline_mean_difficult_pct": round(100 * pm.loc[dom, "mean_difficult"], 3),
                "mainline_mean_positive_pct": round(100 * pm.loc[dom, "mean_positive"], 3),
                "alternative_mean_difficult_pct": round(100 * pa.loc[dom, "mean_difficult"], 3),
                "alternative_mean_positive_pct": round(100 * pa.loc[dom, "mean_positive"], 3),
                "mainline_rank_in_class": int(pm["shift"].rank(ascending=False)[dom]),
                "alternative_rank_in_class": int(pa["shift"].rank(ascending=False)[dom]),
                "sign_flip_d": bool(np.sign(pm.loc[dom, "d"]) != np.sign(pa.loc[dom, "d"])),
                "significance_change": bool((pm.loc[dom, "q"] < .05) != (pa.loc[dom, "q"] < .05)),
            })
    cm = M["diff_class"].set_index(["drug_class", "domain"])
    ca = A["diff_class"].set_index(["drug_class", "domain"])
    for cls in DRUG_CLASS_DISPLAY_ORDER:
        for dom in DOMS:
            a, b = cm.loc[(cls, dom)], ca.loc[(cls, dom)]
            rows.append({
                "analysis": "fig4b_difficult_vs_positive_by_class", "drug_class": cls, "domain": dom,
                "n_mainline": f"{int(a['n_difficult'])}/{int(a['n_positive'])}",
                "n_alternative": f"{int(b['n_difficult'])}/{int(b['n_positive'])}",
                "value_unit": "cohens_d",
                "mainline_d": round(a["d"], 4) if pd.notna(a["d"]) else np.nan,
                "alternative_d": round(b["d"], 4) if pd.notna(b["d"]) else np.nan,
                "mainline_q": a["q"], "alternative_q": b["q"],
                "sign_flip_d": bool(pd.notna(a["d"]) and pd.notna(b["d"])
                                    and np.sign(a["d"]) != np.sign(b["d"])),
                "significance_change": bool((a["q"] < .05) != (b["q"] < .05)),
            })
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT_DIR / "comparison.csv", index=False)

    figs = make_figure(res, OUT_DIR / "deviation_heatmaps_two_denominators")

    # --- console summary ----------------------------------------------------
    print("\n".join(log))
    print("\nn per class\n", n_tab.to_string())
    f3 = comp[comp["analysis"] == "fig3a_class_vs_pooled"]
    print(f"\nFig3a: d sign flips {int(f3['sign_flip_d'].astype(bool).sum())}/80; "
          f"annotation (|d|>=0.10) changes {int(f3['annotation_change'].astype(bool).sum())}/80; "
          f"annotated main {int(f3['mainline_annotated'].astype(bool).sum())}, alt {int(f3['alternative_annotated'].astype(bool).sum())}")
    print(f3[f3["sign_flip_d"].astype(bool) | f3["annotation_change"].astype(bool)][
        ["drug_class", "domain", "mainline_value", "alternative_value", "mainline_d",
         "alternative_d"]].to_string(index=False))
    print("\nTop domain per class (mainline -> alternative):")
    for cls in DRUG_CLASS_DISPLAY_ORDER:
        print(f"  {cls:<12} {M['dev'].loc[cls].idxmax():<17} {A['dev'].loc[cls].idxmax():<17} "
              f"bottom {M['dev'].loc[cls].idxmin():<17} {A['dev'].loc[cls].idxmin()}")
    f4 = comp[comp["analysis"] == "fig4a_difficult_vs_positive_pooled"]
    print("\nFig4a pooled:\n", f4[["domain", "mainline_value", "alternative_value", "mainline_d",
                                   "alternative_d", "mainline_q", "alternative_q",
                                   "mainline_rank_in_class", "alternative_rank_in_class"]].to_string(index=False))
    f4b = comp[comp["analysis"] == "fig4b_difficult_vs_positive_by_class"]
    print(f"\nFig4b: sign flips {int(f4b['sign_flip_d'].astype(bool).sum())}, significance changes "
          f"{int(f4b['significance_change'].astype(bool).sum())}; sig main {(f4b['mainline_q'] < .05).sum()}, "
          f"alt {(f4b['alternative_q'] < .05).sum()}")
    print(f4b[f4b["sign_flip_d"].astype(bool) | f4b["significance_change"].astype(bool)][
        ["drug_class", "domain", "mainline_d", "alternative_d", "mainline_q", "alternative_q"]].to_string(index=False))
    print("\nfigures:", [str(p) for p in figs])
    print("alt deviation range", float(A["dev"].min().min()), float(A["dev"].max().max()))
    print("pooled means main", (100 * M["pooled_mean"]).round(2).to_dict())
    print("pooled means alt", (100 * A["pooled_mean"]).round(2).to_dict())
    (OUT_DIR / "reproduction_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
