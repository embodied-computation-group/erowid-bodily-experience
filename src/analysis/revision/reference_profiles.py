"""Reference-choice sensitivity of the Fig. 3a interoceptive fingerprints.

Mainline Fig. 3a plots each drug class's mean report-level domain share minus
the pooled mean over all 25,745 reports in the eight analysed classes. Because
psychedelic reports are ~48% of that pool, the pooled reference is pulled
toward the psychedelic profile. This script:

1. reproduces the mainline deviations (pp) and class-vs-rest Cohen's d and
   checks them against figures/fig3_{deviations_pp,cohens_d}.csv;
2. writes absolute mean domain shares per class (%, 95% t-CI, n), plus the
   pooled mean and the unweighted mean of class means;
3. computes deviations against the unweighted mean of the eight class means;
4. computes leave-one-class-out deviations (class mean minus pooled mean of the
   other seven classes' reports);
5. draws the three deviation heatmaps on a common +/-7 pp scale and an
   absolute-share heatmap;
6. writes per-class domain rank orders under each reference and Spearman rho
   between reference variants.

Share definition (identical to load_report_domain_props in
src/visualization/domain_overview_figures.py): a report's share for a domain is
its sentences in that domain divided by all its sentences with topic != -1,
including non-interoceptive topics.

Only exp_id, drug_class, topic and intero_domain are read; no text is loaded.

Run from the repo root:
    .venv/Scripts/python.exe src/analysis/revision/reference_profiles.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402
from src.core.style import (  # noqa: E402
    DIVERGING_CMAP,
    DOMAIN_LABELS_SHORT,
    DOMAIN_ORDER,
    DRUG_CLASS_DISPLAY_ORDER,
    DRUG_CLASS_ORDER,
    INK,
    INTERO_DOMAINS,
    SEQUENTIAL_CMAP,
    apply_manuscript_style,
    mm,
    save_manuscript_figure,
)

INPUT = _ROOT / "results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet"
TRUTH_DEV = _ROOT / "figures/fig3_deviations_pp.csv"
TRUTH_D = _ROOT / "figures/fig3_cohens_d.csv"
OUT = _ROOT / "results/revision/reference_profiles"

VMAX_PP = 7.0
_NUMBERS_JSON = _ROOT / "registry" / "numbers.json"


def _manuscript_number(dotted: str):
    """One value from registry/numbers.json (populations are asserted against
    it rather than typed here, so a taxonomy change cannot leave them stale)."""
    import json
    node = json.loads((_NUMBERS_JSON).read_text(encoding="utf-8"))
    for part in dotted.split("."):
        node = node[part]
    return node["value"]


EXPECTED_N = _manuscript_number("drug_class.eight_class_report_sums")["c"]
TOL = 5e-5  # truth CSVs are rounded to 4 dp
POOLED_ROW = "Pooled (all 8 classes)"
UNW_ROW = "Unweighted mean of 8 class means"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_reports() -> pd.DataFrame:
    """Report-level domain shares (fractions), eight classes, mainline rule."""
    sdf = pd.read_parquet(INPUT, columns=["exp_id", "drug_class", "topic",
                                          "intero_domain"])
    sdf = apply_report_classes(sdf)  # report-level class; drops "Excluded"
    valid = sdf[sdf["topic"] != -1]
    totals = valid.groupby("exp_id").size().rename("total")
    dom = valid[valid["intero_domain"].isin(INTERO_DOMAINS)]
    counts = dom.groupby(["exp_id", "intero_domain"]).size().unstack(fill_value=0)
    for d in INTERO_DOMAINS:
        if d not in counts.columns:
            counts[d] = 0
    props = counts[INTERO_DOMAINS].div(totals, axis=0).fillna(0)
    meta = valid.drop_duplicates("exp_id")[["exp_id", "drug_class"]]
    rdf = meta.set_index("exp_id").join(props, how="inner").reset_index()
    rdf = rdf[rdf["drug_class"].isin(DRUG_CLASS_ORDER)].reset_index(drop=True)
    if len(rdf) != EXPECTED_N:
        raise AssertionError(f"population {len(rdf)} != {EXPECTED_N}")
    return rdf


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def class_means(rdf):
    return rdf.groupby("drug_class")[INTERO_DOMAINS].mean().loc[DRUG_CLASS_ORDER]


def mainline(rdf):
    """Pooled-reference deviations (pp) and class-vs-rest Cohen's d."""
    pooled = rdf[INTERO_DOMAINS].mean()
    dev, dv = {}, {}
    for cls in DRUG_CLASS_ORDER:
        m = rdf["drug_class"] == cls
        a, b = rdf.loc[m, INTERO_DOMAINS], rdf.loc[~m, INTERO_DOMAINS]
        dev[cls] = (a.mean() - pooled) * 100
        na, nb = len(a), len(b)
        sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1))
                     / (na + nb - 2))
        dv[cls] = (a.mean() - b.mean()) / sp
    return (pd.DataFrame(dev).T.loc[DRUG_CLASS_ORDER, INTERO_DOMAINS],
            pd.DataFrame(dv).T.loc[DRUG_CLASS_ORDER, INTERO_DOMAINS])


def check_against_truth(dev, dv):
    for name, ours, path in [("deviations_pp", dev, TRUTH_DEV),
                             ("cohens_d", dv, TRUTH_D)]:
        truth = pd.read_csv(path, index_col="drug_class")
        o = ours.loc[truth.index, truth.columns].round(4)
        diff = float((o - truth).abs().values.max())
        if diff > TOL:
            raise AssertionError(f"{name}: max abs diff {diff} vs {path.name}")
        print(f"  OK: {name} reproduces {path.name} (max |diff| {diff:.1e})")


def absolute_table(rdf):
    """Mean shares (%) with 95% CIs: long table, wide means, wide formatted.

    Class and pooled rows: t-interval on report-level shares. Unweighted row:
    mean of the eight class means, SE = sqrt(sum se_k^2) / 8 (independent
    groups), normal interval.
    """
    rows = []
    groups = [(c, rdf[rdf["drug_class"] == c]) for c in DRUG_CLASS_ORDER]
    groups.append((POOLED_ROW, rdf))
    for name, g in groups:
        n = len(g)
        tcrit = stats.t.ppf(0.975, n - 1)
        for d in INTERO_DOMAINS:
            x = g[d].values * 100
            m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
            rows.append(dict(row=name, domain=d, n_reports=n, mean_pct=m,
                             se_pct=se, ci_low=m - tcrit * se,
                             ci_high=m + tcrit * se))
    tmp = pd.DataFrame(rows)
    cls_rows = tmp[tmp["row"].isin(DRUG_CLASS_ORDER)]
    z = stats.norm.ppf(0.975)
    for d in INTERO_DOMAINS:
        s = cls_rows[cls_rows["domain"] == d]
        m = s["mean_pct"].mean()
        se = np.sqrt((s["se_pct"] ** 2).sum()) / len(s)
        rows.append(dict(row=UNW_ROW, domain=d, n_reports=len(rdf), mean_pct=m,
                         se_pct=se, ci_low=m - z * se, ci_high=m + z * se))
    long = pd.DataFrame(rows)
    order = list(DRUG_CLASS_DISPLAY_ORDER) + [POOLED_ROW, UNW_ROW]
    long["row"] = pd.Categorical(long["row"], order, ordered=True)
    long["domain"] = pd.Categorical(long["domain"], DOMAIN_ORDER, ordered=True)
    long = long.sort_values(["row", "domain"]).reset_index(drop=True)
    long[["mean_pct", "se_pct", "ci_low", "ci_high"]] = \
        long[["mean_pct", "se_pct", "ci_low", "ci_high"]].round(4)

    wide_mean = long.pivot(index="row", columns="domain", values="mean_pct",
                           ).loc[order, DOMAIN_ORDER]
    cell = long.apply(lambda r: f"{r.mean_pct:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]",
                      axis=1)
    wide_fmt = long.assign(cell=cell).pivot(index="row", columns="domain",
                                            values="cell").loc[order, DOMAIN_ORDER]
    nmap = long.drop_duplicates("row").set_index("row")["n_reports"]
    wide_fmt.insert(0, "n_reports", nmap.loc[order].values)
    wide_fmt.columns = [str(c) for c in wide_fmt.columns]
    return long, wide_mean, wide_fmt


def unweighted_dev(cm):
    ref = cm.mean(axis=0)
    return (cm - ref) * 100, ref


def loo_dev(rdf, cm):
    out = {}
    for cls in DRUG_CLASS_ORDER:
        rest = rdf.loc[rdf["drug_class"] != cls, INTERO_DOMAINS].mean()
        out[cls] = (cm.loc[cls] - rest) * 100
    return pd.DataFrame(out).T.loc[DRUG_CLASS_ORDER, INTERO_DOMAINS]


def profile_summary(devs: dict):
    """Per class and reference: magnitude summaries of the deviation vector."""
    rows = []
    for ref, dev in devs.items():
        for cls in DRUG_CLASS_DISPLAY_ORDER:
            v = dev.loc[cls, DOMAIN_ORDER]
            rows.append(dict(drug_class=cls, reference=ref,
                             max_abs_pp=v.abs().max(),
                             rms_pp=np.sqrt((v ** 2).mean()),
                             range_pp=v.max() - v.min(),
                             n_cells_abs_ge_1pp=int((v.abs() >= 1).sum()),
                             top_positive=v.idxmax(), top_positive_pp=v.max(),
                             top_negative=v.idxmin(), top_negative_pp=v.min()))
    out = pd.DataFrame(rows)
    num = out.select_dtypes("float").columns
    out[num] = out[num].round(3)
    return out


def rank_stability(devs: dict):
    p, u, l = devs["pooled"], devs["unweighted"], devs["leave_one_out"]
    rows = []
    for cls in DRUG_CLASS_DISPLAY_ORDER:
        row = {"drug_class": cls}
        for ref, dev in devs.items():
            v = dev.loc[cls, DOMAIN_ORDER].sort_values(ascending=False)
            row[f"rank_order_{ref}"] = " > ".join(v.index)
        row["spearman_pooled_vs_unweighted"] = round(
            float(stats.spearmanr(p.loc[cls], u.loc[cls])[0]), 4)
        row["spearman_pooled_vs_leave_one_out"] = round(
            float(stats.spearmanr(p.loc[cls], l.loc[cls])[0]), 4)
        row["spearman_unweighted_vs_leave_one_out"] = round(
            float(stats.spearmanr(u.loc[cls], l.loc[cls])[0]), 4)
        row["top_domain_pooled"] = p.loc[cls].idxmax()
        row["top_domain_unweighted"] = u.loc[cls].idxmax()
        row["top_domain_leave_one_out"] = l.loc[cls].idxmax()
        row["top_domain_same_all_refs"] = len(
            {d.loc[cls].idxmax() for d in devs.values()}) == 1
        rows.append(row)
    return pd.DataFrame(rows)


def sign_flips(devs: dict, min_abs=0.5):
    """Cells whose sign differs between pooled and another reference, where
    at least one of the two values has |dev| >= min_abs pp."""
    p = devs["pooled"]
    rows = []
    for ref in ("unweighted", "leave_one_out"):
        o = devs[ref]
        for cls in DRUG_CLASS_DISPLAY_ORDER:
            for d in DOMAIN_ORDER:
                a, b = p.loc[cls, d], o.loc[cls, d]
                if np.sign(a) != np.sign(b) and max(abs(a), abs(b)) >= min_abs:
                    rows.append(dict(reference=ref, drug_class=cls, domain=d,
                                     pooled_pp=round(a, 3), other_pp=round(b, 3)))
    return pd.DataFrame(rows, columns=["reference", "drug_class", "domain",
                                       "pooled_pp", "other_pp"])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _heat(ax, mat, cmap, vmin, vmax, fmt, show_y, title):
    im = ax.imshow(mat.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([DOMAIN_LABELS_SHORT[d] for d in mat.columns],
                       rotation=55, ha="right")
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(list(mat.index) if show_y else [])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, color=INK)
    norm = plt.Normalize(vmin, vmax)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            r, g, b, _ = cmap(norm(np.clip(v, vmin, vmax)))
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=5,
                    color="white" if lum < 0.5 else INK)
    return im


def fig_deviations(devs: dict, path_stem):
    titles = {"pooled": "Pooled mean (mainline)",
              "unweighted": "Unweighted mean of class means",
              "leave_one_out": "Leave-one-class-out"}
    fig, axes = plt.subplots(1, 3, figsize=(mm(183), mm(70)),
                             gridspec_kw=dict(wspace=0.06))
    im = None
    for k, (ax, (ref, dev)) in enumerate(zip(axes, devs.items())):
        mat = dev.loc[DRUG_CLASS_DISPLAY_ORDER, DOMAIN_ORDER]
        im = _heat(ax, mat, DIVERGING_CMAP, -VMAX_PP, VMAX_PP, "{:+.1f}",
                   k == 0, titles[ref])
    cb = fig.colorbar(im, ax=list(axes), fraction=0.02, pad=0.01)
    cb.set_label("Deviation from reference (pp)")
    cb.outline.set_visible(False)
    save_manuscript_figure(fig, path_stem)
    plt.close(fig)


def fig_absolute(wide_mean, path_stem):
    mat = wide_mean.rename(index={POOLED_ROW: "Pooled mean",
                                  UNW_ROW: "Unweighted mean"})
    vmax = float(np.ceil(mat.values.max()))
    fig, ax = plt.subplots(figsize=(mm(110), mm(72)))
    im = _heat(ax, mat, SEQUENTIAL_CMAP, 0, vmax, "{:.1f}", True,
               "Mean report-level domain share (%)")
    ax.axhline(len(DRUG_CLASS_DISPLAY_ORDER) - 0.5, color="white", lw=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Share of topic-assigned sentences (%)")
    cb.outline.set_visible(False)
    save_manuscript_figure(fig, path_stem)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    apply_manuscript_style()
    print("Loading report-level domain shares ...")
    rdf = load_reports()
    print(f"  {len(rdf):,} reports")
    class_n = rdf["drug_class"].value_counts().reindex(DRUG_CLASS_ORDER)

    dev_p, dv = mainline(rdf)
    check_against_truth(dev_p, dv)

    cm = class_means(rdf)
    dev_u, ref_u = unweighted_dev(cm)
    dev_l = loo_dev(rdf, cm)
    devs = {"pooled": dev_p, "unweighted": dev_u, "leave_one_out": dev_l}

    refs = pd.DataFrame({"pooled_pct": rdf[INTERO_DOMAINS].mean() * 100,
                         "unweighted_pct": ref_u * 100}).loc[DOMAIN_ORDER]
    refs["pooled_minus_unweighted_pp"] = refs["pooled_pct"] - refs["unweighted_pct"]
    refs.round(4).to_csv(OUT / "reference_vectors.csv", index_label="domain")

    long, wide_mean, wide_fmt = absolute_table(rdf)
    long.to_csv(OUT / "absolute_shares_long.csv", index=False)
    wide_fmt.to_csv(OUT / "absolute_shares_table.csv", index_label="row")

    for ref, dev in devs.items():
        out = dev.loc[DRUG_CLASS_DISPLAY_ORDER, DOMAIN_ORDER].round(4)
        out.insert(0, "n_reports", class_n.loc[DRUG_CLASS_DISPLAY_ORDER].values)
        out.to_csv(OUT / f"deviations_{ref}_pp.csv", index_label="drug_class")
    dv.loc[DRUG_CLASS_DISPLAY_ORDER, DOMAIN_ORDER].round(4).to_csv(
        OUT / "cohens_d_class_vs_rest.csv", index_label="drug_class")

    summ = profile_summary(devs)
    summ.to_csv(OUT / "profile_magnitude.csv", index=False)
    rs = rank_stability(devs)
    rs.to_csv(OUT / "rank_stability.csv", index=False)
    flips = sign_flips(devs)
    flips.to_csv(OUT / "sign_flips.csv", index=False)

    fig_deviations(devs, OUT / "deviation_heatmaps_three_references")
    fig_absolute(wide_mean, OUT / "absolute_shares_heatmap")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\nClass n:\n", class_n.to_string())
    print(f"Psychedelic share of population: "
          f"{class_n['Psychedelic'] / len(rdf):.4f}")
    print("\nReference vectors (%):\n", refs.round(3))
    print("\nAbsolute means (%):\n", wide_mean.round(2))
    print("\nProfile magnitude:\n",
          summ.pivot(index="drug_class", columns="reference",
                     values=["max_abs_pp", "rms_pp", "n_cells_abs_ge_1pp"]))
    print("\nRank stability:\n", rs.drop(columns=[c for c in rs.columns
                                                   if c.startswith("rank_order")]))
    print(rs[["drug_class"] + [c for c in rs.columns
                               if c.startswith("rank_order")]].to_string())
    print(f"\nSign flips (|dev| >= 0.5 pp): {len(flips)}\n", flips.to_string())
    for ref, dev in devs.items():
        print(f"\n{ref}:\n", dev.loc[DRUG_CLASS_DISPLAY_ORDER, DOMAIN_ORDER].round(2))
    print(f"\nRange pooled {dev_p.values.min():+.2f}..{dev_p.values.max():+.2f}; "
          f"unweighted {dev_u.values.min():+.2f}..{dev_u.values.max():+.2f}; "
          f"LOO {dev_l.values.min():+.2f}..{dev_l.values.max():+.2f}")
    print(f"\nWrote outputs to {OUT}")


if __name__ == "__main__":
    main()
