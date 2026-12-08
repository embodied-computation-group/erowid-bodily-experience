"""Sensitivity of the difficulty contrast (Fig. 4a/b) to the group definition.

Reproduces the mainline difficult-vs-positive contrast exactly, then re-runs it
under three restricted group rules:

  mainline   difficult = any of {Difficult Experiences, Bad Trips, Train Wrecks
             & Trip Disasters, Health Problems, Overdose}; positive = any of
             {Glowing Experiences, Mystical Experiences, Health Benefits};
             reports with both tag types count as difficult.
  A_psych    difficult = psychological tags only (Difficult Experiences, Bad
             Trips, Train Wrecks & Trip Disasters).  Reports whose only
             difficult tags are Health Problems / Overdose are dropped from
             both groups.  Positive unchanged; psych+positive -> difficult.
  B_nomixed  mainline tag sets; reports carrying a difficult AND a positive
             tag are dropped.
  C_both     A and B combined: psychological difficult tags only, medical-only
             reports dropped, reports with a psychological difficult tag and a
             positive tag dropped.

Population, domain shares, Cohen's d, d CI and BH-FDR are taken from the
mainline code (src/visualization/difficulty_domain_deepdive.py), not
re-implemented.  Pooled contrasts use every report with a topic assignment
(including Other); within-class contrasts use the eight analysed classes with
BH-FDR over all testable class x domain cells (cells with n < 30 in either
group are not tested).  Pooled FDR is over the ten domains.

Only the categories column is used for grouping; no report text is written.

Usage:
    .venv/Scripts/python.exe src/analysis/revision/difficulty_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy import stats as sp_stats  # noqa: E402

_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import (  # noqa: E402
    DIFFICULTY_CATS,
    DIVERGING_CMAP,
    DOMAIN_LABELS_SHORT,
    DOMAIN_ORDER,
    DRUG_CLASS_DISPLAY_ORDER,
    DRUG_CLASS_ORDER,
    FONT_SIZE_LABEL,
    FONT_SIZE_MIN,
    FONT_SIZE_TICK,
    INK,
    INK_FAINT,
    INK_LIGHT,
    MIN_N,
    apply_manuscript_style,
    mm,
    save_manuscript_figure,
)
# Mainline implementation, imported rather than re-implemented.
from src.visualization.difficulty_domain_deepdive import (  # noqa: E402
    _cohens_d,
    _cohens_d_ci,
    _fdr_correct,
    load_data,
)

INPUT_DIR = _root / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
NUMBERS_JSON = _root / "registry" / "numbers.json"
OUT_DIR = _root / "results" / "revision" / "difficulty_sensitivity"

DOMAIN_COLS = [f"domain_{d}_prop" for d in DOMAIN_ORDER]
Z95 = sp_stats.norm.ppf(0.975)

PSYCH_TAGS = {"Difficult Experiences", "Bad Trips",
              "Train Wrecks & Trip Disasters"}
MED_TAGS = {"Health Problems", "Overdose"}
POS_TAGS = set(DIFFICULTY_CATS["Positive"])
assert PSYCH_TAGS | MED_TAGS == set(DIFFICULTY_CATS["Difficult"])

RULES = ["mainline", "A_psych", "B_nomixed", "C_both"]
RULE_LABELS = {
    "mainline": "Mainline",
    "A_psych": "A: psychological tags only",
    "B_nomixed": "B: mixed excluded",
    "C_both": "C: A + B",
}
RULE_MARKERS = {"mainline": "o", "A_psych": "s", "B_nomixed": "D",
                "C_both": "^"}
RULE_SHADES = {"mainline": INK, "A_psych": "#971A1D", "B_nomixed": "#1EA2A8",
               "C_both": "#7B50E0"}

# Mainline targets the reproduction must hit, at manuscript quoted precision.
# Read from numbers.json and the Fig. 4 sidecars (fig4_distress.py) rather than
# typed, so a taxonomy change cannot leave them stale.
FIG4_DRAFTS = _root / "figures"
TARGET_CLASSES_D = ("Cannabinoid", "Stimulant", "Depressant")


def mainline_targets():
    nums = json.loads(NUMBERS_JSON.read_text(encoding="utf-8"))
    t_n = nums["difficulty"]["n_per_group_mainline"]["value"]
    means = pd.read_csv(FIG4_DRAFTS / "fig4_difficulty_domain_means.csv").set_index("domain")
    t_card = {"Difficult": round(float(means.loc["cardiac", "mean_difficult"]) * 100, 1),
              "Positive": round(float(means.loc["cardiac", "mean_positive"]) * 100, 1)}
    cd = pd.read_csv(FIG4_DRAFTS / "fig4_difficulty_cohens_d.csv")
    cd = cd[cd["domain"] == "cardiac"].set_index("drug_class")
    t_d = {c: round(float(cd.loc[c, "d"]), 2) for c in TARGET_CLASSES_D}
    return t_n, t_card, t_d


# ---------------------------------------------------------------------------
# Group assignment
# ---------------------------------------------------------------------------

def _cat_set(cats) -> set:
    if cats is None:
        return set()
    if isinstance(cats, str):
        return {c.strip() for c in cats.split(",")}
    try:
        return set(cats)
    except TypeError:
        return set()


def assign_rules(df: pd.DataFrame) -> pd.DataFrame:
    cs = df["categories"].map(_cat_set)
    psych = cs.map(lambda s: bool(s & PSYCH_TAGS)).astype(bool)
    med = cs.map(lambda s: bool(s & MED_TAGS)).astype(bool)
    pos = cs.map(lambda s: bool(s & POS_TAGS)).astype(bool)
    diff_any = psych | med

    def lab(diff_mask, pos_mask, drop_mask):
        out = pd.Series([None] * len(df), index=df.index, dtype=object)
        out[pos_mask] = "Positive"
        out[diff_mask] = "Difficult"
        out[drop_mask] = None
        return out

    none = pd.Series(False, index=df.index)
    med_only = med & ~psych
    df["rule_mainline"] = lab(diff_any, pos, none)
    df["rule_A_psych"] = lab(psych, pos, med_only)
    df["rule_B_nomixed"] = lab(diff_any, pos, diff_any & pos)
    df["rule_C_both"] = lab(psych, pos, med_only | (psych & pos))
    df["flag_psych"] = psych
    df["flag_med"] = med
    df["flag_pos"] = pos
    return df


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _mean_ci(v):
    v = np.asarray(v, dtype=float)
    m = float(v.mean())
    sem = float(v.std(ddof=1)) / np.sqrt(v.size)
    return m, m - Z95 * sem, m + Z95 * sem


def pooled_table(df, rule):
    lab = df[f"rule_{rule}"]
    g1_all = df[lab == "Difficult"]
    g2_all = df[lab == "Positive"]
    rows = []
    for dom, col in zip(DOMAIN_ORDER, DOMAIN_COLS):
        g1, g2 = g1_all[col], g2_all[col]
        m1, lo1, hi1 = _mean_ci(g1)
        m2, lo2, hi2 = _mean_ci(g2)
        d = _cohens_d(g1, g2)
        dlo, dhi = _cohens_d_ci(d, len(g1), len(g2))
        _, p = sp_stats.ttest_ind(g1, g2, equal_var=False)
        rows.append({
            "rule": rule, "domain": dom,
            "domain_label": DOMAIN_LABELS_SHORT[dom],
            "n_difficult": len(g1), "n_positive": len(g2),
            "mean_difficult": m1, "ci_lo_difficult": lo1,
            "ci_hi_difficult": hi1,
            "mean_positive": m2, "ci_lo_positive": lo2, "ci_hi_positive": hi2,
            "shift_pp": (m1 - m2) * 100, "d": d, "d_ci_lo": dlo,
            "d_ci_hi": dhi, "p": p,
        })
    t = pd.DataFrame(rows)
    t["q"] = _fdr_correct(t["p"].values)
    return t


def class_table(df, rule):
    lab = df[f"rule_{rule}"]
    rows = []
    for cls in DRUG_CLASS_ORDER:
        in_cls = df["drug_class"] == cls
        for dom, col in zip(DOMAIN_ORDER, DOMAIN_COLS):
            g1 = df.loc[in_cls & (lab == "Difficult"), col]
            g2 = df.loc[in_cls & (lab == "Positive"), col]
            n1, n2 = len(g1), len(g2)
            ok = n1 >= MIN_N and n2 >= MIN_N
            if ok:
                d = _cohens_d(g1, g2)
                dlo, dhi = _cohens_d_ci(d, n1, n2)
                _, p = sp_stats.ttest_ind(g1, g2, equal_var=False)
            else:
                d = dlo = dhi = p = np.nan
            rows.append({"rule": rule, "drug_class": cls, "domain": dom,
                         "domain_label": DOMAIN_LABELS_SHORT[dom],
                         "n_difficult": n1, "n_positive": n2,
                         "sufficient_n": ok,
                         "mean_difficult": g1.mean() if n1 else np.nan,
                         "mean_positive": g2.mean() if n2 else np.nan,
                         "d": d, "d_ci_lo": dlo, "d_ci_hi": dhi, "p": p})
    t = pd.DataFrame(rows)
    t["q"] = np.nan
    ok = t["p"].notna()
    t.loc[ok, "q"] = _fdr_correct(t.loc[ok, "p"].values)
    return t


# ---------------------------------------------------------------------------
# Reproduction check
# ---------------------------------------------------------------------------

def check_mainline(df, pooled, cls_t):
    print("\nMainline reproduction")
    TARGET_N, TARGET_CARDIAC_PCT, TARGET_CLASS_D = mainline_targets()
    lab = df["rule_mainline"]
    ok = True
    same = bool((lab.fillna("NA") == df["difficulty"].fillna("NA")).all())
    print(f"  labels identical to load_data().difficulty: {same}")
    ok &= same
    for g, want in TARGET_N.items():
        got = int((lab == g).sum())
        print(f"  n {g:<9} {got:>6,} (target {want:,})")
        ok &= got == want
    card = pooled.set_index("domain").loc["cardiac"]
    for g, key in (("Difficult", "mean_difficult"),
                   ("Positive", "mean_positive")):
        got = round(card[key] * 100, 1)
        print(f"  cardiac mean {g:<9} {card[key] * 100:.3f}% -> {got} "
              f"(target {TARGET_CARDIAC_PCT[g]})")
        ok &= got == TARGET_CARDIAC_PCT[g]
    c = cls_t[cls_t["domain"] == "cardiac"].set_index("drug_class")
    for cls, want in TARGET_CLASS_D.items():
        got = round(float(c.loc[cls, "d"]), 2)
        print(f"  cardiac d {cls:<12} {c.loc[cls, 'd']:.4f} -> {got} "
              f"(target {want})")
        ok &= got == want
    nums = json.loads(NUMBERS_JSON.read_text(encoding="utf-8"))["difficulty"]
    mixed_want = nums["n_reports_both_categories"]["value"]
    nomix_want = nums["n_per_group_mixed_excluded"]["value"]
    mixed_got = int((df["flag_pos"] & (df["flag_psych"] | df["flag_med"])).sum())
    print(f"  mixed reports {mixed_got:,} (numbers.json {mixed_want:,})")
    ok &= mixed_got == mixed_want
    for g in ("Difficult", "Positive"):
        got = int((df["rule_B_nomixed"] == g).sum())
        print(f"  B {g:<9} {got:,} "
              f"(numbers.json mixed_excluded {nomix_want[g]:,})")
        ok &= got == nomix_want[g]
    if not ok:
        raise SystemExit("Mainline reproduction FAILED; stopping before "
                         "variants.")
    print("  -> reproduced")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _stars(q):
    if not np.isfinite(q):
        return ""
    return ("***" if q < 0.001 else "**" if q < 0.01
            else "*" if q < 0.05 else "")


def _text_on(rgba):
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
           for c in rgba[:3]]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return INK if lum > 0.45 else "white"


def fig_cardiac_by_rule(cls_all, pooled_all, out_dir):
    apply_manuscript_style()
    fig, ax = plt.subplots(figsize=(mm(120), mm(75)))
    rows = ["Pooled (all reports)"] + list(DRUG_CLASS_DISPLAY_ORDER)
    offsets = np.linspace(-0.27, 0.27, len(RULES))
    for k, rule in enumerate(RULES):
        c = cls_all[(cls_all["rule"] == rule) &
                    (cls_all["domain"] == "cardiac")].set_index("drug_class")
        pc = pooled_all[(pooled_all["rule"] == rule) &
                        (pooled_all["domain"] == "cardiac")].iloc[0]
        for i, name in enumerate(rows):
            y = i + offsets[k]
            if i == 0:
                d, lo, hi, q = pc["d"], pc["d_ci_lo"], pc["d_ci_hi"], pc["q"]
            else:
                r = c.loc[name]
                if not r["sufficient_n"]:
                    continue
                d, lo, hi, q = r["d"], r["d_ci_lo"], r["d_ci_hi"], r["q"]
            col = RULE_SHADES[rule]
            sig = q < 0.05
            ax.plot([lo, hi], [y, y], color=col, lw=0.6,
                    solid_capstyle="butt", zorder=2)
            ax.plot([d], [y], marker=RULE_MARKERS[rule], ms=3.2, mew=0.6,
                    mec=col, mfc=col if sig else "white", linestyle="none",
                    zorder=3)
    ax.axvline(0, color=INK_FAINT, lw=0.5, zorder=1)
    ax.axhline(0.5, color=INK_FAINT, lw=0.4, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=FONT_SIZE_TICK)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlabel("Cardiac Cohen's d (difficult − positive), 95% CI",
                  fontsize=FONT_SIZE_LABEL)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [Line2D([0], [0], marker=RULE_MARKERS[r], color=RULE_SHADES[r],
                      mfc=RULE_SHADES[r], ms=3.2, lw=0.6, label=RULE_LABELS[r])
               for r in RULES]
    handles.append(Line2D([0], [0], marker="o", color=INK_LIGHT, mfc="white",
                          ms=3.2, lw=0, label="open marker: q ≥ 0.05"))
    ax.legend(handles=handles, loc="lower right", fontsize=FONT_SIZE_TICK,
              frameon=False, handlelength=1.6)
    out = save_manuscript_figure(fig, out_dir / "fig_cardiac_d_by_rule")
    plt.close(fig)
    return out


def fig_heatmap(cls_t, rule, out_dir):
    apply_manuscript_style()
    classes = list(DRUG_CLASS_DISPLAY_ORDER)
    idx = cls_t.set_index(["drug_class", "domain"])
    grid = np.full((len(classes), len(DOMAIN_ORDER)), np.nan)
    low = np.zeros_like(grid, dtype=bool)
    marks = np.empty_like(grid, dtype=object)
    for i, cls in enumerate(classes):
        for j, dom in enumerate(DOMAIN_ORDER):
            r = idx.loc[(cls, dom)]
            if not bool(r["sufficient_n"]):
                low[i, j] = True
                marks[i, j] = ""
                continue
            grid[i, j] = r["d"]
            marks[i, j] = _stars(r["q"])
    vmax = float(np.nanmax(np.abs(grid)))
    norm = plt.Normalize(-vmax, vmax)
    fig = plt.figure(figsize=(mm(88), mm(85)))
    ax = fig.add_axes([0.30, 0.30, 0.66, 0.62])
    cax = fig.add_axes([0.45, 0.07, 0.36, 0.025])
    mesh = ax.pcolormesh(np.arange(len(DOMAIN_ORDER) + 1),
                         np.arange(len(classes) + 1),
                         np.ma.masked_invalid(grid), cmap=DIVERGING_CMAP,
                         norm=norm, edgecolors="white", linewidth=0.3)
    ax.invert_yaxis()
    for i in range(len(classes)):
        for j in range(len(DOMAIN_ORDER)):
            if low[i, j]:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor="#E3E3E3",
                                       edgecolor="white", lw=0.3, zorder=2))
                ax.text(j + 0.5, i + 0.5, "n<30", ha="center", va="center",
                        fontsize=FONT_SIZE_MIN, color=INK_LIGHT, zorder=3)
            elif marks[i, j]:
                ax.text(j + 0.5, i + 0.52, marks[i, j], ha="center",
                        va="center", fontsize=FONT_SIZE_TICK,
                        color=_text_on(DIVERGING_CMAP(norm(grid[i, j]))),
                        zorder=3)
    counts = cls_t.groupby("drug_class")[["n_difficult", "n_positive"]].max()
    ax.set_yticks(np.arange(len(classes)) + 0.5)
    ax.set_yticklabels([f"{c}\nD {int(counts.loc[c, 'n_difficult']):,} | "
                        f"P {int(counts.loc[c, 'n_positive']):,}"
                        for c in classes], fontsize=FONT_SIZE_TICK,
                       linespacing=1.15)
    ax.set_xticks(np.arange(len(DOMAIN_ORDER)) + 0.5)
    ax.set_xticklabels([DOMAIN_LABELS_SHORT[d] for d in DOMAIN_ORDER],
                       rotation=45, ha="right", rotation_mode="anchor",
                       fontsize=FONT_SIZE_TICK)
    ax.tick_params(length=0, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{RULE_LABELS[rule]}: within-class Cohen's d",
                 fontsize=FONT_SIZE_LABEL, loc="left")
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([-vmax, 0, vmax])
    cb.set_ticklabels([f"{-vmax:.1f}", "0.0", f"{vmax:.1f}"])
    cb.ax.tick_params(labelsize=FONT_SIZE_TICK, length=1.5, width=0.4)
    cb.set_label("Cohen's d (difficult − positive)\n"
                 "* q<0.05   ** q<0.01   *** q<0.001",
                 fontsize=FONT_SIZE_TICK, labelpad=1.5)
    out = save_manuscript_figure(
        fig, out_dir / f"fig_heatmap_within_class_{rule}")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _class_mask(df, cls):
    if cls == "ALL":
        return pd.Series(True, index=df.index)
    return df["drug_class"] == cls


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading report-level domain shares (mainline load_data) ...")
    df, domain_cols = load_data(INPUT_DIR)
    assert domain_cols == DOMAIN_COLS
    print(f"  reports with a topic assignment: {len(df):,}")
    df = assign_rules(df)

    pooled = {r: pooled_table(df, r) for r in RULES}
    classes = {r: class_table(df, r) for r in RULES}
    check_mainline(df, pooled["mainline"], classes["mainline"])

    cls_list = DRUG_CLASS_ORDER + ["Other", "ALL"]

    # ---- group counts per rule and class ------------------------------
    rows = []
    for r in RULES:
        lab = df[f"rule_{r}"]
        for cls in cls_list:
            m = _class_mask(df, cls)
            rows.append({"rule": r, "drug_class": cls,
                         "n_difficult": int((m & (lab == "Difficult")).sum()),
                         "n_positive": int((m & (lab == "Positive")).sum())})
    pd.DataFrame(rows).to_csv(OUT_DIR / "group_counts_by_rule.csv",
                              index=False)

    # ---- reports removed relative to mainline, by class ---------------
    rows = []
    main_lab = df["rule_mainline"]
    med_only = df["flag_med"] & ~df["flag_psych"]
    for r in RULES[1:]:
        removed = main_lab.notna() & df[f"rule_{r}"].isna()
        for cls in cls_list:
            m = _class_mask(df, cls)
            sel = removed & m
            n_main_d = int((m & (main_lab == "Difficult")).sum())
            rows.append({
                "rule": r, "drug_class": cls,
                "n_removed": int(sel.sum()),
                "n_removed_medical_only": int((sel & med_only).sum()),
                "n_removed_medical_only_with_positive_tag":
                    int((sel & med_only & df["flag_pos"]).sum()),
                "n_removed_mixed_difficult_and_positive":
                    int((sel & df["flag_pos"]).sum()),
                "n_mainline_difficult": n_main_d,
                "pct_mainline_difficult_removed":
                    100 * int(sel.sum()) / max(1, n_main_d),
            })
    removed_t = pd.DataFrame(rows)
    removed_t.to_csv(OUT_DIR / "reports_removed_by_rule.csv", index=False)

    # ---- per-rule tables ---------------------------------------------
    pooled_all = pd.concat(pooled.values(), ignore_index=True)
    cls_all = pd.concat(classes.values(), ignore_index=True)
    pooled_all.to_csv(OUT_DIR / "pooled_domain_contrast_all_rules.csv",
                      index=False)
    cls_all.to_csv(OUT_DIR / "within_class_d_all_rules.csv", index=False)
    order = list(DRUG_CLASS_DISPLAY_ORDER)
    for r in RULES:
        wd = classes[r].pivot(index="drug_class", columns="domain",
                              values="d").loc[order, DOMAIN_ORDER]
        wq = classes[r].pivot(index="drug_class", columns="domain",
                              values="q").loc[order, DOMAIN_ORDER]
        wd.add_suffix("_d").join(wq.add_suffix("_q")).to_csv(
            OUT_DIR / f"within_class_matrix_{r}.csv")

    # ---- cardiac comparison table ------------------------------------
    cardiac = cls_all[cls_all["domain"] == "cardiac"]
    cd = cardiac.pivot(index="drug_class", columns="rule",
                       values="d").loc[order, RULES]
    cq = cardiac.pivot(index="drug_class", columns="rule",
                       values="q").loc[order, RULES]
    cc = cd.add_prefix("d_").join(cq.add_prefix("q_"))
    cc.to_csv(OUT_DIR / "cardiac_d_by_class_and_rule.csv")

    # ---- summary -----------------------------------------------------
    rows = []
    for r in RULES:
        pc = pooled[r].set_index("domain").loc["cardiac"]
        c = classes[r]
        cr = c[(c["domain"] == "cardiac") & c["sufficient_n"]]
        rows.append({
            "rule": r, "rule_label": RULE_LABELS[r],
            "n_difficult": int(pc["n_difficult"]),
            "n_positive": int(pc["n_positive"]),
            "cardiac_mean_difficult_pct": pc["mean_difficult"] * 100,
            "cardiac_mean_positive_pct": pc["mean_positive"] * 100,
            "pooled_cardiac_d": pc["d"],
            "pooled_cardiac_d_ci_lo": pc["d_ci_lo"],
            "pooled_cardiac_d_ci_hi": pc["d_ci_hi"],
            "pooled_cardiac_q": pc["q"],
            "n_classes_tested_cardiac": len(cr),
            "n_classes_cardiac_d_positive": int((cr["d"] > 0).sum()),
            "n_classes_cardiac_fdr_sig": int((cr["q"] < 0.05).sum()),
            "class_cardiac_d_min": cr["d"].min(),
            "class_cardiac_d_max": cr["d"].max(),
            "n_cells_tested": int(c["sufficient_n"].sum()),
            "n_cells_fdr_sig": int((c["q"] < 0.05).sum()),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "summary.csv", index=False)

    # ---- figures -----------------------------------------------------
    fig_cardiac_by_rule(cls_all, pooled_all, OUT_DIR)
    fig_heatmap(classes["A_psych"], "A_psych", OUT_DIR)
    fig_heatmap(classes["mainline"], "mainline", OUT_DIR)

    # guard: no raw-text or tag-list columns in any output table
    banned = {"sentence", "title", "text", "categories"}
    for p in OUT_DIR.glob("*.csv"):
        cols = set(pd.read_csv(p, nrows=0).columns)
        assert not (cols & banned), f"{p.name} contains {cols & banned}"

    pd.set_option("display.width", 220)
    print("\nSummary")
    print(summary.round(3).to_string(index=False))
    print("\nCardiac d by class")
    print(cc.round(3).to_string())
    print("\nRemoved vs mainline")
    print(removed_t.to_string(index=False))
    print("\nPooled domain d by rule")
    print(pooled_all.pivot(index="domain", columns="rule", values="d")
          .loc[DOMAIN_ORDER, RULES].round(3).to_string())
    print(f"\nOutputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
