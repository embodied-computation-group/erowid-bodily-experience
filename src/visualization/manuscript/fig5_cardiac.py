"""Manuscript Figure 5 — "What the heart says".

Cardiac sentence coding run (gpt-4.1-mini, temperature 0, one
request per cardiac sentence; see src/analysis/revision/paid_runs/stage_cardiac.py).
Four panels, 180 mm wide: a full-width method row on top, three data panels
below.

  a  Method schematic in the Fig. 1a house style (same LLM node glyph): an
     ILLUSTRATIVE input (written for the figure, not a corpus sentence) ->
     gpt-4.1-mini -> the three code tables with short glosses from the prompt.
     The example's codes are marked with the cardiac-domain rule.
  b  Composition: stacked horizontal bars, one per coded direction
     (increased, unspecified, decreased, irregular), segments = appraisal
     (threatening, neutral, positive), length = number of cardiac sentences.
  c  Hero dumbbell: per drug class, share of cardiac sentences coded
     "increased" (hollow) against share appraised "threatening" (filled),
     Wilson 95% CIs, faint reference at the pooled threatening share.
  d  Dumbbell: per class, threatening share in Positive- versus
     Difficult-tagged reports, Wilson 95% CIs, pooled "All classes" row.
     Fisher's exact test per class, BH-FDR over the testable classes.

Sidecar model (no drawing): sentence-level logistic regression of threatening
appraisal on drug class + direction (reference Psychedelic, increased), with
cluster-robust SEs by report; Wald block tests for class, direction and, in a
second model, their interaction.  Plus threatening share per class among
increased-rate sentences only.

Inputs:
  results/revision/cardiac_subcoding/cardiac_codes.parquet   (tracked, no
      text; written by src/analysis/revision/cardiac_subcoding_export.py)
  results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet
      (report categories, read through the mainline difficulty rule)

Rules reused rather than re-implemented:
  * difficult-dominant report grouping
      src/visualization/difficulty_domain_deepdive.py::load_data
  * BH-FDR
      src/visualization/difficulty_domain_deepdive.py::_fdr_correct

Row counts are asserted against the run's review note before drawing, and
every Fig. 5 value in registry/numbers.json (section "cardiac", built by
compute_manuscript_numbers.cardiac_fig5_values from these same tables) is
asserted equal to this render's computation; a mismatch aborts before any
file is written.

Usage:
    .venv/Scripts/python.exe src/analysis/revision/cardiac_subcoding_export.py
    .venv/Scripts/python.exe src/visualization/manuscript/fig5_cardiac.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from scipy import stats as sp_stats  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import (  # noqa: E402
    DIFF_COLORS,
    DIFFICULTY_CATS,
    DOMAIN_COLORS,
    DRUG_CLASS_COLORS,
    DRUG_CLASS_DISPLAY_ORDER,
    FONT_SIZE_LABEL,
    FONT_SIZE_TICK,
    INK,
    INK_FAINT,
    INK_LIGHT,
    MIN_N,
    apply_manuscript_style,
    mm,
    panel_label,
    save_manuscript_figure,
)

# Importing the results script applies the old figure style;
# apply_manuscript_style() in build_figure undoes that.
from src.visualization.difficulty_domain_deepdive import (  # noqa: E402
    _fdr_correct,
    load_data as load_difficulty_data,
)
# Schematic helpers from Fig. 1a, so the two method rows share one look and
# one LLM glyph (solid left edge plus hexagon).
from src.visualization.manuscript.fig1_measure import (  # noqa: E402
    _arrow,
    _node,
    blank_axes,
    wrap_to_mm,
)
from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402

CODES_PATH = (_root / "results" / "revision" / "cardiac_subcoding"
              / "cardiac_codes.parquet")
INPUT_DIR = _root / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
DEFAULT_OUT_DIR = _root / "figures"
NUMBERS_JSON = _root / "registry" / "numbers.json"

DIRECTION_ROWS = ["increased", "unspecified", "decreased", "irregular"]
APPRAISALS = ["threatening", "neutral", "positive"]
DIFF_GROUPS = ["Positive", "Difficult"]
CLASSES = list(DRUG_CLASS_DISPLAY_ORDER)
CLASSES_ALL = CLASSES + ["Other"]

# Appraisal colours: threat and positive reuse the difficult/positive pair;
# neutral is a light grey that still separates from white gaps.
APPRAISAL_COLORS = {
    "threatening": DIFF_COLORS["Difficult"],
    "neutral": "#D4D4D4",
    "positive": DIFF_COLORS["Positive"],
}

# Expected run counts (from the staging review note of stage_cardiac.py).
N_REQUESTS = 8068
N_OK = 8060
REQUESTS_PER_CLASS = {
    "Psychedelic": 2541, "Stimulant": 1381, "Cannabinoid": 1228,
    "Other": 1213, "Empathogen": 515, "Deliriant": 342,
    "Dissociative": 334, "Depressant": 290, "Opioid": 224,
}

# Figure geometry, millimetres.
FIG_W_MM = 180.0
FIG_H_MM = 113.0
AX_TOP_MM = 69.0
AX_BOT_MM = 12.0

# Top row: method schematic, drawn in millimetre data units.
METHOD_BOX = (2.0, 76.0, 176.0, 32.0)
# Lower row.
PANEL_B_BOX = (15.0, AX_BOT_MM + 20.0, 34.0, AX_TOP_MM - AX_BOT_MM - 20.0)
PANEL_C_BOX = (71.0, AX_BOT_MM, 47.0, AX_TOP_MM - AX_BOT_MM)
PANEL_D_BOX = (141.0, AX_BOT_MM, 37.0, AX_TOP_MM - AX_BOT_MM)

# Shared row geometry for c and d (data units): class rows sit at
# 8.5 ... 1.5, the pooled row of d at 0, and the top leaves room for keys.
ROW_TOP_PAD = 2.1
# wrap_to_mm is calibrated conservatively; Arial at 6 pt runs about 10%
# narrower than its estimate, measured on the rendered panel.
WRAP_SLACK = 1.1

# Panel a content.  The example is ILLUSTRATIVE, written for the figure; it is
# not an Erowid sentence.
EXAMPLE = {
    "Previous": "We had been dancing for about an hour.",
    "TARGET": "My heart was pounding so hard I thought something was wrong.",
    "Next": "I sat down and tried to breathe slowly.",
}
EXAMPLE_CODES = {"direction": "increased", "appraisal": "threatening",
                 "not_cardiac": "false"}
# Glosses condensed from the system prompt (paid_run_review_cardiac.md).
CODE_TABLES = [
    ("Direction", "direction", [
        ("increased", "racing, pounding, fast"),
        ("decreased", "slow, weak, faint"),
        ("irregular", "skipping, fluttering, palpitations"),
        ("unspecified", "heart noted, no rate"),
    ]),
    ("Appraisal", "appraisal", [
        ("threatening", "fear, worry about health"),
        ("neutral", "noted without evaluation"),
        ("positive", "pleasant, exciting"),
    ]),
    ("Not cardiac", "not_cardiac", [
        ("true", "metaphor, \"heart\" as emotion, another person's heart"),
        ("false", "kept"),
    ]),
]

MS = 3.2           # marker size, points (about 1.1 mm)
CI_LW = 0.5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _box(x_mm, y_mm, w_mm, h_mm):
    return [x_mm / FIG_W_MM, y_mm / FIG_H_MM, w_mm / FIG_W_MM, h_mm / FIG_H_MM]


def _wilson(k: int, n: int):
    """Share and Wilson 95% interval; NaNs when n is zero."""
    if n == 0:
        return np.nan, np.nan, np.nan
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return k / n, float(lo), float(hi)


def _fisher(k1, n1, k2, n2):
    """Fisher's exact test, threatening vs not, Difficult (1) vs Positive (2)."""
    table = [[k1, n1 - k1], [k2, n2 - k2]]
    odds, p = sp_stats.fisher_exact(table, alternative="two-sided")
    return float(odds), float(p)


def _style_axis(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.tick_params(axis="x", pad=1.5)


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------

def load_codes():
    codes = pd.read_parquet(CODES_PATH)
    codes["exp_id"] = codes["exp_id"].astype(str)

    print("Assertions on the cardiac subcoding export:")
    assert len(codes) == N_REQUESTS, len(codes)
    # Request counts per class are checked against the staging review note,
    # so they use the class stored at staging time (the taxonomy then in force).
    per_class = codes["staged_drug_class"].value_counts().to_dict()
    for cls, want in REQUESTS_PER_CLASS.items():
        got = int(per_class.get(cls, 0))
        print(f"  requests {cls:<13} {got:>6,}  review note {want:>6,}  "
              f"{'OK' if got == want else 'MISMATCH'}")
        assert got == want, (cls, got, want)
    assert set(per_class) == set(REQUESTS_PER_CLASS), set(per_class)

    ok = codes["parse_status"] == "ok"
    n_ok = int(ok.sum())
    print(f"  parse ok {n_ok:,} (expected {N_OK:,})")
    assert n_ok == N_OK, n_ok
    # Analysis uses the current report-level class; "Excluded" reports go.
    n_before = len(codes)
    codes = apply_report_classes(codes)
    n_excluded = n_before - len(codes)
    ok = codes["parse_status"] == "ok"
    n_ok_cls = int(ok.sum())
    okdf = codes[ok].copy()
    nc = okdf["not_cardiac"].astype(bool)
    card = okdf[~nc].copy()
    n_card_export = int(((codes["parse_status"] == "ok")
                         & (codes["not_cardiac"] == False)).sum())  # noqa: E712
    assert len(card) == n_card_export
    for c in ("direction", "appraisal"):
        card[c] = card[c].astype(str)
    assert card["direction"].isin(DIRECTION_ROWS).all()
    assert card["appraisal"].isin(APPRAISALS).all()
    print(f"  cardiac after exclusions {len(card):,}; "
          f"not_cardiac {int(nc.sum()):,}; parse failures {N_REQUESTS - n_ok}")

    excl = {
        "n_requests": N_REQUESTS,
        "n_parse_fail": N_REQUESTS - n_ok,
        "n_ok": n_ok,
        "n_excluded_class": n_excluded,
        "n_ok_after_class_exclusion": n_ok_cls,
        "n_not_cardiac": int(nc.sum()),
        "n_cardiac": len(card),
        "n_reports": int(card["exp_id"].nunique()),
    }
    return card, excl


def attach_difficulty(card: pd.DataFrame) -> pd.DataFrame:
    """Report-level difficulty from the mainline difficult-dominant rule."""
    print("Loading report-level difficulty tags (mainline rule) ...")
    rep, _ = load_difficulty_data(INPUT_DIR)
    rep = rep[["exp_id", "drug_class", "difficulty"]].copy()
    rep["exp_id"] = rep["exp_id"].astype(str)
    rep = rep.set_index("exp_id")

    missing = set(card["exp_id"]) - set(rep.index)
    assert not missing, f"{len(missing)} cardiac reports missing from report table"
    card = card.copy()
    card["difficulty"] = card["exp_id"].map(rep["difficulty"]).fillna("Untagged")
    mism = (card["exp_id"].map(rep["drug_class"]) != card["drug_class"]).sum()
    assert mism == 0, f"{mism} drug_class mismatches between manifest and reports"
    return card


def compute_tables(card: pd.DataFrame):
    # --- a: direction x appraisal counts --------------------------------
    comp = (pd.crosstab(card["direction"], card["appraisal"])
            .reindex(index=DIRECTION_ROWS, columns=APPRAISALS, fill_value=0))
    comp["total"] = comp.sum(axis=1)
    comp.index.name = "direction"

    # --- b: per-class increased and threatening shares ------------------
    rows = []
    for cls in CLASSES_ALL + ["All classes"]:
        sub = card if cls == "All classes" else card[card["drug_class"] == cls]
        n = len(sub)
        k_inc = int((sub["direction"] == "increased").sum())
        k_thr = int((sub["appraisal"] == "threatening").sum())
        s_inc, lo_inc, hi_inc = _wilson(k_inc, n)
        s_thr, lo_thr, hi_thr = _wilson(k_thr, n)
        rows.append({
            "drug_class": cls, "n_cardiac": n,
            "n_reports": int(sub["exp_id"].nunique()),
            "n_increased": k_inc, "share_increased": s_inc,
            "ci_lo_increased": lo_inc, "ci_hi_increased": hi_inc,
            "n_threatening": k_thr, "share_threatening": s_thr,
            "ci_lo_threatening": lo_thr, "ci_hi_threatening": hi_thr,
        })
    shares = pd.DataFrame(rows)

    # --- c: threatening share by difficulty group -----------------------
    rows = []
    for cls in CLASSES_ALL + ["All classes"]:
        sub = card if cls == "All classes" else card[card["drug_class"] == cls]
        rec = {"drug_class": cls,
               "n_untagged": int((sub["difficulty"] == "Untagged").sum())}
        k, n = {}, {}
        for g in ("Positive", "Difficult"):
            gs = sub[sub["difficulty"] == g]
            n[g] = len(gs)
            k[g] = int((gs["appraisal"] == "threatening").sum())
            s, lo, hi = _wilson(k[g], n[g])
            key = g.lower()
            rec[f"n_{key}"] = n[g]
            rec[f"n_reports_{key}"] = int(gs["exp_id"].nunique())
            rec[f"n_threatening_{key}"] = k[g]
            rec[f"share_threatening_{key}"] = s
            rec[f"ci_lo_{key}"] = lo
            rec[f"ci_hi_{key}"] = hi
        rec["diff_minus_pos"] = (rec["share_threatening_difficult"]
                                 - rec["share_threatening_positive"])
        enough = n["Positive"] >= MIN_N and n["Difficult"] >= MIN_N
        rec["sufficient_n"] = enough
        if enough:
            odds, p = _fisher(k["Difficult"], n["Difficult"],
                              k["Positive"], n["Positive"])
        else:
            odds, p = np.nan, np.nan
        rec["test"] = "Fisher exact (2x2, two-sided)" if enough else ""
        rec["odds_ratio"] = odds
        rec["p"] = p
        rows.append(rec)
    diff = pd.DataFrame(rows)

    # BH-FDR over the eight analysed classes that clear MIN_N (Other and the
    # pooled row are reported with raw p only).
    fam = diff["drug_class"].isin(CLASSES) & diff["p"].notna()
    diff["q"] = np.nan
    diff.loc[fam, "q"] = _fdr_correct(diff.loc[fam, "p"].values)
    diff["in_fdr_family"] = fam
    return comp, shares, diff


# ---------------------------------------------------------------------------
# Adjusted appraisal model (sidecar only; nothing is drawn from it)
# ---------------------------------------------------------------------------

REF_CLASS = "Psychedelic"
REF_DIRECTION = "increased"
FORMULA_MAIN = (f"threat ~ C(drug_class, Treatment('{REF_CLASS}'))"
                f" + C(direction, Treatment('{REF_DIRECTION}'))")
FORMULA_INT = (f"threat ~ C(drug_class, Treatment('{REF_CLASS}'))"
               f" * C(direction, Treatment('{REF_DIRECTION}'))")


def _term_parts(name: str):
    """'C(drug_class, Treatment('X'))[T.Y]' -> ('drug_class', 'Y')."""
    if name == "Intercept":
        return "Intercept", ""
    pieces = name.split(":")
    terms, levels = [], []
    for piece in pieces:
        var = piece.split("(", 1)[1].split(",", 1)[0]
        lev = piece.rsplit("[T.", 1)[1].rstrip("]")
        terms.append(var)
        levels.append(lev)
    return ":".join(terms), ":".join(levels)


def _block_name(name: str) -> str:
    if name == "Intercept":
        return "Intercept"
    parts = [piece.split("(", 1)[1].split(",", 1)[0]
             for piece in name.split(":")]
    return ":".join(parts)


def _fit(df: pd.DataFrame, formula: str):
    groups = pd.factorize(df["exp_id"])[0]
    return smf.logit(formula, data=df).fit(
        disp=False, maxiter=200, cov_type="cluster",
        cov_kwds={"groups": groups})


def compute_appraisal_model(card: pd.DataFrame):
    """Return (model table, increased-only table)."""
    df = card[["exp_id", "drug_class", "direction", "appraisal"]].copy()
    df["threat"] = (df["appraisal"] == "threatening").astype(int)
    n_all = len(df)
    n_clusters = int(df["exp_id"].nunique())

    rows = []
    for model_name, formula in (("main", FORMULA_MAIN),
                                ("interaction", FORMULA_INT)):
        res = _fit(df, formula)
        assert res.mle_retvals["converged"], f"{model_name} did not converge"
        assert int(res.nobs) == n_all
        if model_name == "main":
            ci = res.conf_int()
            for name in res.params.index:
                term, level = _term_parts(name)
                if term == "drug_class":
                    n = int((df["drug_class"] == level).sum())
                elif term == "direction":
                    n = int((df["direction"] == level).sum())
                else:
                    n = n_all
                rows.append({
                    "model": model_name, "term": term, "level": level,
                    "odds_ratio": float(np.exp(res.params[name])),
                    "ci_low": float(np.exp(ci.loc[name, 0])),
                    "ci_high": float(np.exp(ci.loc[name, 1])),
                    "p": float(res.pvalues[name]), "n": n,
                    "chi2": np.nan, "df": np.nan,
                    "n_clusters": n_clusters,
                })
        # Wald block tests on the cluster-robust covariance.
        names = list(res.params.index)
        blocks = {}
        for i, name in enumerate(names):
            blocks.setdefault(_block_name(name), []).append(i)
        wanted = (["drug_class", "direction"] if model_name == "main"
                  else ["drug_class:direction"])
        for b in wanted:
            idx = blocks[b]
            R = np.zeros((len(idx), len(names)))
            for r, i in enumerate(idx):
                R[r, i] = 1.0
            w = res.wald_test(R, scalar=True)
            rows.append({
                "model": model_name, "term": f"block: {b}",
                "level": "all levels (Wald, cluster-robust)",
                "odds_ratio": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "p": float(w.pvalue), "n": n_all,
                "chi2": float(w.statistic), "df": int(len(idx)),
                "n_clusters": n_clusters,
            })
    model_tab = pd.DataFrame(rows)

    inc = df[df["direction"] == REF_DIRECTION]
    rows = []
    for cls in CLASSES_ALL + ["All classes"]:
        sub = inc if cls == "All classes" else inc[inc["drug_class"] == cls]
        k, n = int(sub["threat"].sum()), len(sub)
        sh, lo, hi = _wilson(k, n)
        rows.append({"drug_class": cls, "n_increased": n,
                     "n_threatening": k, "share_threatening": sh,
                     "ci_lo": lo, "ci_hi": hi})
    inc_tab = pd.DataFrame(rows)
    return model_tab, inc_tab


def assert_against_numbers(excl, comp, shares, diff, model_tab, inc_tab):
    """Every registry value for Fig. 5 must equal what this render computes."""
    from src.analysis.compute_manuscript_numbers import _py, cardiac_fig5_values

    with open(NUMBERS_JSON, encoding="utf-8") as fh:
        sec = json.load(fh).get("cardiac")
    if sec is None:
        raise AssertionError("registry/numbers.json has no 'cardiac' section; run "
                             "src/analysis/compute_manuscript_numbers.py first")
    got = cardiac_fig5_values(excl, comp, shares, diff, model_tab, inc_tab)
    print("Assertions against registry/numbers.json (section cardiac):")
    bad = []
    for key, val in got.items():
        val = json.loads(json.dumps(_py(val)))   # tuples -> lists, as stored
        want = sec.get(key, {}).get("value", "<absent>")
        ok = val == want
        print(f"  {key:<46} {'OK' if ok else 'MISMATCH'}")
        if not ok:
            bad.append(f"{key}: computed {val!r} != numbers.json {want!r}")
    if bad:
        raise AssertionError("numbers.json mismatch:\n  " + "\n  ".join(bad))


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

def _panel_composition(ax, comp):
    y = np.arange(len(DIRECTION_ROWS))[::-1]
    h = 0.62
    for yi, d in zip(y, DIRECTION_ROWS):
        left = 0
        for a in APPRAISALS:
            w = int(comp.loc[d, a])
            ax.barh(yi, w, left=left, height=h, color=APPRAISAL_COLORS[a],
                    edgecolor="white", linewidth=0.5, zorder=2)
            left += w

    ax.set_yticks(y)
    ax.set_yticklabels([d.capitalize() for d in DIRECTION_ROWS],
                       fontsize=FONT_SIZE_TICK, color=INK)
    ax.set_ylim(-0.55, len(DIRECTION_ROWS) - 0.45)
    xmax = int(comp["total"].max())
    ax.set_xlim(0, xmax * 1.02)
    ticks = np.arange(0, xmax + 1, 1000)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.set_xlabel("Cardiac sentences", fontsize=FONT_SIZE_LABEL, labelpad=2)
    _style_axis(ax)

    # Direct segment labels above the top (increased) bar, centred on each
    # segment; the thin positive segment is labelled at its right end.
    top = DIRECTION_ROWS[0]
    yt = y[0] + h / 2 + 0.12
    left = 0
    centres = {}
    for a in APPRAISALS:
        w = int(comp.loc[top, a])
        centres[a] = (left, left + w)
        left += w
    ax.text(np.mean(centres["threatening"]), yt, "Threatening",
            ha="center", va="bottom", fontsize=FONT_SIZE_TICK,
            color=APPRAISAL_COLORS["threatening"])
    ax.text(np.mean(centres["neutral"]), yt, "Neutral",
            ha="center", va="bottom", fontsize=FONT_SIZE_TICK, color=INK_LIGHT)
    ax.text(centres["positive"][1], yt, "Positive",
            ha="center", va="bottom", fontsize=FONT_SIZE_TICK,
            color=APPRAISAL_COLORS["positive"])


def _panel_classes(ax, shares):
    s = shares.set_index("drug_class")
    n = len(CLASSES)
    # same row positions as panel c, so each class lines up across b and c
    y = np.arange(n)[::-1] + 1.5
    pooled = float(s.loc["All classes", "share_threatening"]) * 100

    # stops below the in-panel key so it never runs through the key text
    ax.plot([pooled, pooled], [-0.6, y[0] + 0.45], color=INK_FAINT, lw=0.5,
            ls=(0, (2, 2)), zorder=0)

    for yi, cls in zip(y, CLASSES):
        r = s.loc[cls]
        c = DRUG_CLASS_COLORS[cls]
        inc, thr = r["share_increased"] * 100, r["share_threatening"] * 100
        ax.plot([thr, inc], [yi, yi], color=INK_FAINT, lw=0.6,
                solid_capstyle="butt", zorder=1)
        for lo, hi in ((r["ci_lo_increased"], r["ci_hi_increased"]),
                       (r["ci_lo_threatening"], r["ci_hi_threatening"])):
            ax.plot([lo * 100, hi * 100], [yi, yi], color=c, lw=CI_LW,
                    solid_capstyle="butt", zorder=2)
        ax.plot([inc], [yi], marker="o", ms=MS, mfc="white", mec=c, mew=0.7,
                linestyle="none", zorder=4)
        ax.plot([thr], [yi], marker="o", ms=MS, color=c, mec="white",
                mew=0.35, linestyle="none", zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{cls}\n$n$ = {int(s.loc[cls, 'n_cardiac']):,}"
                        for cls in CLASSES],
                       fontsize=FONT_SIZE_TICK, color=INK, linespacing=1.15)
    ax.set_ylim(-0.6, y[0] + ROW_TOP_PAD)
    ax.set_xlim(25, 75)
    ax.set_xticks([30, 40, 50, 60, 70])
    ax.set_xlabel("Share of the class's cardiac sentences (%)",
                  fontsize=FONT_SIZE_LABEL, labelpad=2)
    _style_axis(ax)

    # In-panel key, two lines at the top: marker glyph + what it measures.
    x0 = 26.0
    for dy, hollow, label in (
        (1.55, True, "share of cardiac sentences describing an increased rate"),
        (0.85, False, "share appraised threatening"),
    ):
        yk = y[0] + dy
        if hollow:
            ax.plot([x0], [yk], marker="o", ms=MS, mfc="white", mec=INK,
                    mew=0.7, linestyle="none", clip_on=False)
        else:
            ax.plot([x0], [yk], marker="o", ms=MS, color=INK, mec="white",
                    mew=0.35, linestyle="none", clip_on=False)
        ax.text(x0 + 1.3, yk, label, ha="left", va="center",
                fontsize=FONT_SIZE_TICK, color=INK)
    ax.text(pooled, 0.6, f" pooled {pooled:.0f}%", ha="left", va="bottom",
            fontsize=FONT_SIZE_TICK - 1, color=INK_LIGHT)
    return pooled


def _panel_difficulty(ax, diff):
    d = diff.set_index("drug_class")
    rows = CLASSES + ["All classes"]
    # a little extra space before the pooled row
    y = np.array([float(len(CLASSES) - 1 - i) + 1.5
                  for i in range(len(CLASSES))] + [0.0])
    pos_c, dif_c = DIFF_COLORS["Positive"], DIFF_COLORS["Difficult"]

    for yi, cls in zip(y, rows):
        r = d.loc[cls]
        ok = bool(r["sufficient_n"])
        alpha = 1.0 if ok else 0.35
        p_m = r["share_threatening_positive"] * 100
        d_m = r["share_threatening_difficult"] * 100
        ax.plot([p_m, d_m], [yi, yi], color=INK_FAINT, lw=0.6,
                solid_capstyle="butt", zorder=1, alpha=alpha)
        for m, lo, hi, c in (
            (p_m, r["ci_lo_positive"], r["ci_hi_positive"], pos_c),
            (d_m, r["ci_lo_difficult"], r["ci_hi_difficult"], dif_c),
        ):
            ax.plot([lo * 100, hi * 100], [yi, yi], color=c, lw=CI_LW,
                    solid_capstyle="butt", zorder=2, alpha=alpha)
            if ok:
                ax.plot([m], [yi], marker="o", ms=MS, color=c, mec="white",
                        mew=0.35, linestyle="none", zorder=3)
            else:
                ax.plot([m], [yi], marker="o", ms=MS, mfc="white", mec=c,
                        mew=0.7, linestyle="none", zorder=3, alpha=alpha)

    # faint rule above the pooled row
    ax.axhline((y[-1] + y[-2]) / 2, color=INK_FAINT, lw=0.4, zorder=0)

    labels = []
    for cls in rows:
        r = d.loc[cls]
        labels.append(f"{cls}\nP {int(r['n_positive']):,} | "
                      f"D {int(r['n_difficult']):,}")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=FONT_SIZE_TICK, color=INK,
                       linespacing=1.15)
    ax.set_ylim(-0.6, y[0] + ROW_TOP_PAD)

    lo = min(d.loc[rows, "ci_lo_positive"].min(),
             d.loc[rows, "ci_lo_difficult"].min()) * 100
    hi = max(d.loc[rows, "ci_hi_positive"].max(),
             d.loc[rows, "ci_hi_difficult"].max()) * 100
    lo_t = np.floor(lo / 10) * 10
    hi_t = np.ceil(hi / 10) * 10
    ax.set_xlim(lo_t, hi_t)
    ax.set_xticks(np.arange(lo_t, hi_t + 1, 20 if hi_t - lo_t > 50 else 10))
    ax.set_xlabel("Threatening appraisal (%)", fontsize=FONT_SIZE_LABEL,
                  labelpad=2)
    _style_axis(ax)

    top = d.loc[rows[0]]
    yk = y[0] + 0.38
    ax.text(top["share_threatening_positive"] * 100, yk, "Positive",
            ha="center", va="bottom", fontsize=FONT_SIZE_TICK, color=pos_c)
    ax.text(top["share_threatening_difficult"] * 100, yk, "Difficult",
            ha="center", va="bottom", fontsize=FONT_SIZE_TICK, color=dif_c)


def _example_rule(ax, x, y_top, y_bot):
    """Thin cardiac-domain rule that ties the example to its codes."""
    ax.plot([x, x], [y_bot, y_top], color=DOMAIN_COLORS["cardiac"], lw=1.2,
            solid_capstyle="butt", zorder=5)


def _panel_method(ax, excl):
    W, H = METHOD_BOX[2], METHOD_BOX[3]
    blank_axes(ax, (0, W), (0, H))
    fs = FONT_SIZE_TICK
    pitch = 2.35                       # line pitch at 6 pt, mm
    y_top = H - 1.5

    # 1. Input block ------------------------------------------------------
    bx0, bx1 = 0.0, 55.0
    lab_x, txt_x = bx0 + 2.0, bx0 + 14.0
    txt_w = bx1 - txt_x - 1.5
    y = y_top - 2.4
    target_span = None
    for key, sentence in EXAMPLE.items():
        is_t = key == "TARGET"
        col = INK if is_t else INK_LIGHT
        lines = wrap_to_mm(sentence, txt_w * WRAP_SLACK, fs)
        ax.text(lab_x, y, f"{key}:", ha="left", va="center", fontsize=fs,
                color=col, fontweight="bold" if is_t else "normal")
        for i, line in enumerate(lines):
            ax.text(txt_x, y - i * pitch, line, ha="left", va="center",
                    fontsize=fs, color=col)
        if is_t:
            target_span = (y + pitch * 0.45,
                           y - (len(lines) - 1) * pitch - pitch * 0.45)
        y -= len(lines) * pitch + 0.9
    box_bot = y + 0.9 - 1.2
    ax.add_patch(FancyBboxPatch(
        (bx0, box_bot), bx1 - bx0, y_top - box_bot,
        boxstyle="round,pad=0,rounding_size=0.8", linewidth=0.5,
        edgecolor=INK_LIGHT, facecolor="white", zorder=1))
    _example_rule(ax, txt_x - 1.2, *target_span)
    cap = (f"{excl['n_requests']:,} cardiac-topic sentences, one sentence "
           f"of context either side")
    for i, line in enumerate(wrap_to_mm(cap, (bx1 - bx0) * WRAP_SLACK, fs)):
        ax.text(bx0, box_bot - 2.0 - i * pitch, line, ha="left", va="center",
                fontsize=fs, color=INK_LIGHT)
    box_mid = (y_top + box_bot) / 2

    # 2. LLM node and the example output -----------------------------------
    ncx, nw, nh = 70.0, 22.0, 9.0
    ncy = box_mid
    left, right = _node(ax, ncx, ncy, nw, nh,
                        ["gpt-4.1-mini", "zero-shot", "JSON output"], llm=True)
    _arrow(ax, bx1, left, ncy)
    fx = ncx + 1.0
    yo = ncy - nh / 2 - 2.6
    for k, (field, val) in enumerate((("direction", "increased"),
                                      ("appraisal", "threatening"),
                                      ("not_cardiac", "false"))):
        yy = yo - k * pitch
        ax.text(fx - 0.6, yy, f"{field}:", ha="right", va="center",
                fontsize=fs, color=INK_LIGHT)
        ax.text(fx + 0.6, yy, val, ha="left", va="center", fontsize=fs,
                color=INK)
    _example_rule(ax, fx, yo + pitch * 0.45,
                  yo - 2 * pitch - pitch * 0.45)

    # 3. Code tables ---------------------------------------------------------
    t_x = [86.0, 124.0, 152.0]
    t_w = [36.0, 26.0, 24.0]
    _arrow(ax, right, t_x[0] - 1.5, ncy)
    share_nc = excl["n_not_cardiac"] / excl["n_ok_after_class_exclusion"] * 100
    for (title, field, values), x0, w in zip(CODE_TABLES, t_x, t_w):
        ax.text(x0, y_top, title, ha="left", va="center", fontsize=fs,
                color=INK, fontweight="bold")
        ax.plot([x0, x0 + w], [y_top - 1.5, y_top - 1.5], color=INK_FAINT,
                lw=0.4, solid_capstyle="butt")
        yy = y_top - 3.6
        for val, gloss in values:
            col = APPRAISAL_COLORS[val] if field == "appraisal" else INK
            if field == "appraisal" and val == "neutral":
                col = INK_LIGHT      # the bar grey is too light for text
            ax.text(x0, yy, val, ha="left", va="center", fontsize=fs,
                    color=col,
                    fontweight="bold" if field == "appraisal" else "normal")
            if field == "not_cardiac" and val == "true":
                ax.text(x0 + 6.0, yy, f"excluded, {share_nc:.0f}%",
                        ha="left", va="center", fontsize=fs, color=INK)
            if val == EXAMPLE_CODES[field]:
                _example_rule(ax, x0 - 1.0, yy + pitch * 0.45,
                              yy - pitch * 0.45)
            glines = wrap_to_mm(gloss, w * WRAP_SLACK, fs)
            for i, gl in enumerate(glines):
                ax.text(x0, yy - (i + 1) * pitch, gl, ha="left",
                        va="center", fontsize=fs, color=INK_LIGHT)
            yy -= (len(glines) + 1) * pitch + 0.7

    # 4. Footer, with the key for the language-model marker on the right -----
    ax.text(0.0, 1.0, "Direction and appraisal are summarised per drug class "
            "(c) and compared between Positive- and Difficult-tagged "
            "reports (d)", ha="left", va="center", fontsize=fs,
            color=INK_LIGHT)
    kx = 128.0
    ax.plot([kx], [1.0], marker="H", markersize=2.6, color=INK, clip_on=False)
    ax.text(kx + 1.8, 1.0, "large language model step (as in Fig. 1a)",
            ha="left", va="center", fontsize=fs, color=INK_LIGHT)


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------

def build_figure(comp, shares, diff, excl):
    apply_manuscript_style()
    fig = plt.figure(figsize=(mm(FIG_W_MM), mm(FIG_H_MM)))
    ax_a = fig.add_axes(_box(*METHOD_BOX))
    ax_b = fig.add_axes(_box(*PANEL_B_BOX))
    ax_c = fig.add_axes(_box(*PANEL_C_BOX))
    ax_d = fig.add_axes(_box(*PANEL_D_BOX))

    _panel_method(ax_a, excl)
    _panel_composition(ax_b, comp)
    pooled = _panel_classes(ax_c, shares)
    _panel_difficulty(ax_d, diff)

    # Lower-row letters on one baseline at the top of the tallest panels.
    top_off = (AX_TOP_MM - (PANEL_B_BOX[1] + PANEL_B_BOX[3]))
    panel_label(ax_a, "a", dx_mm=-1.0, dy_mm=0.5)
    panel_label(ax_b, "b", dx_mm=-14.0, dy_mm=1.5 + top_off)
    panel_label(ax_c, "c", dx_mm=-20.0, dy_mm=1.5)
    panel_label(ax_d, "d", dx_mm=-19.0, dy_mm=1.5)
    return fig, pooled


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

def export_tables(comp, shares, diff, model_tab, inc_tab, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    p = out_dir / "fig5_cardiac_composition.csv"
    comp.reset_index().to_csv(p, index=False)
    paths.append(p)
    p = out_dir / "fig5_cardiac_class_shares.csv"
    shares.to_csv(p, index=False)
    paths.append(p)
    p = out_dir / "fig5_cardiac_difficulty.csv"
    diff.to_csv(p, index=False)
    paths.append(p)
    p = out_dir / "fig5_cardiac_appraisal_model.csv"
    model_tab.to_csv(p, index=False)
    paths.append(p)
    p = out_dir / "fig5_cardiac_increased_only.csv"
    inc_tab.to_csv(p, index=False)
    paths.append(p)
    return paths


def _p_console(p):
    """P value for console output (ASCII only)."""
    if not np.isfinite(p):
        return "n/a"
    return f"{p:.1e}" if p < 0.001 else f"{p:.3f}"


def _fmt_p(p):
    """P value for legend text: three decimals, or m × 10^−k^ below 0.001."""
    if not np.isfinite(p):
        return "n/a"
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m} × 10^−{int(e[1:])}^"


def write_legend(comp, shares, diff, excl, pooled, model_tab, inc_tab,
                 out_dir: Path) -> Path:
    s = shares.set_index("drug_class")
    d = diff.set_index("drug_class")
    tot = int(comp["total"].sum())
    assert tot == excl["n_cardiac"]
    share_nc = excl["n_not_cardiac"] / excl["n_ok_after_class_exclusion"] * 100
    comp_share = comp[APPRAISALS].sum() / tot * 100
    dir_share = comp["total"] / tot * 100

    cls8 = s.loc[CLASSES]
    hi_thr = cls8["share_threatening"].idxmax()
    lo_thr = cls8["share_threatening"].idxmin()
    lo_inc = cls8["share_increased"].idxmin()
    hi_inc = cls8["share_increased"].idxmax()

    d8 = d.loc[CLASSES]
    sig = [c for c in CLASSES if np.isfinite(d.loc[c, "q"]) and d.loc[c, "q"] < 0.05]
    low = [c for c in CLASSES if not bool(d.loc[c, "sufficient_n"])]
    n_tested = int(d8["p"].notna().sum())
    allr = d.loc["All classes"]

    def and_list(xs):
        xs = [x.lower() for x in xs]
        if not xs:
            return "none"
        return xs[0] if len(xs) == 1 else f"{', '.join(xs[:-1])} and {xs[-1]}"

    sig_txt = "; ".join(
        f"{c.lower()} {d.loc[c, 'share_threatening_positive'] * 100:.0f}% to "
        f"{d.loc[c, 'share_threatening_difficult'] * 100:.0f}%, "
        f"*q* = {_fmt_p(d.loc[c, 'q'])}" for c in sig) or "none"
    low_txt = (f" Classes with fewer than {MIN_N} cardiac sentences in either "
               f"group ({and_list(low)}) are drawn hollow and faded and were "
               f"not tested." if low else
               f" Every class has at least {MIN_N} cardiac sentences in each "
               f"group, so none is drawn faded.")

    main_cls = model_tab[(model_tab["model"] == "main")
                         & (model_tab["term"] == "drug_class")].set_index("level")
    blk = model_tab[model_tab["term"].str.startswith("block")].set_index(
        ["model", "term"])
    b_cls = blk.loc[("main", "block: drug_class")]
    b_dir = blk.loc[("main", "block: direction")]
    b_int = blk.loc[("interaction", "block: drug_class:direction")]
    inc_t = inc_tab.set_index("drug_class")

    def _or(cls):
        r = main_cls.loc[cls]
        return (f"{cls.lower()} OR {r['odds_ratio']:.2f} "
                f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]")

    def _blk(r):
        return f"χ²({int(r['df'])}) = {r['chi2']:.1f}, *P* = {_fmt_p(r['p'])}"

    def _inc(cls):
        return f"{cls.lower()} {inc_t.loc[cls, 'share_threatening'] * 100:.0f}%"

    model_txt = (
        f" Holding direction constant, threatening appraisal still differs "
        f"by class (logistic regression of threatening versus other "
        f"appraisals on class and direction, *n* = {int(b_cls['n']):,} "
        f"sentences, standard errors cluster-robust by report over "
        f"{int(b_cls['n_clusters']):,} reports; class block Wald "
        f"{_blk(b_cls)}; direction block {_blk(b_dir)}; relative to "
        f"psychedelics, {_or('Cannabinoid')}, {_or('Stimulant')}, "
        f"{_or('Empathogen')}); the effect of direction on threat "
        f"{'does not differ' if b_int['p'] >= 0.05 else 'also differs'} "
        f"between classes (class-by-direction interaction block "
        f"{_blk(b_int)}). Among increased-rate sentences alone, the "
        f"threatening share is {_inc('Cannabinoid')}, {_inc('Psychedelic')}, "
        f"{_inc('Stimulant')} and {_inc('Empathogen')}.")

    text = f"""<!-- Generated by the Fig. 5 script; every number is formatted from the data
and asserted against the numbers registry. Do not edit by hand. -->

# Figure 5 — draft legend

**Direction and appraisal of cardiac sensations across drug classes.**

**a**, Coding scheme. Each of the {excl['n_requests']:,} sentences assigned \
to a cardiac topic was sent to gpt-4.1-mini (zero-shot, temperature 0, JSON \
output; the hexagon and solid left edge mark the language-model step, as in \
Fig. 1a) together with \
the preceding and following sentence of the same report. The model returned \
three fields: direction (increased, decreased, irregular or unspecified \
heartbeat), appraisal (threatening, neutral or positive, judged from the \
target sentence and its context) and not cardiac (true when the target \
sentence describes no bodily heart sensation, such as a metaphor, "heart" \
meaning emotion, general drug knowledge or another person's heart). Glosses \
under each code condense the prompt's definitions. The input is an \
illustrative example written for this figure, not a corpus sentence; the \
crimson rules mark the codes it would receive. Of the {excl['n_requests']:,} \
requests, {excl['n_parse_fail']} returned an invalid value and were dropped, \
{excl['n_excluded_class']:,} came from reports outside the drug-class taxonomy \
(Methods) and were dropped, and {excl['n_not_cardiac']:,} of the remaining \
{excl['n_ok_after_class_exclusion']:,} ({share_nc:.1f}%) were coded not cardiac and excluded, leaving {tot:,} \
cardiac sentences from {excl['n_reports']:,} reports for **b** to **d**.
**b**, Composition of the {tot:,} cardiac sentences by direction and \
appraisal. Bars give sentence counts per direction (increased \
{dir_share['increased']:.1f}%, unspecified {dir_share['unspecified']:.1f}%, \
decreased {dir_share['decreased']:.1f}%, irregular \
{dir_share['irregular']:.1f}%); segments give the appraisal (threatening \
{comp_share['threatening']:.1f}%, neutral {comp_share['neutral']:.1f}%, \
positive {comp_share['positive']:.1f}% overall).
**c**, For each drug class, the share of its cardiac sentences coded as an \
increased rate (hollow marker) and the share appraised as threatening (filled \
marker), with Wilson 95% confidence intervals; the dashed line marks the \
pooled threatening share across all classes including Other \
({pooled:.1f}%). Increased-rate mentions range from \
{cls8['share_increased'].min() * 100:.0f}% ({lo_inc.lower()}) to \
{cls8['share_increased'].max() * 100:.0f}% ({hi_inc.lower()}); threatening \
appraisal ranges from {cls8['share_threatening'].min() * 100:.0f}% \
({lo_thr.lower()}) to {cls8['share_threatening'].max() * 100:.0f}% \
({hi_thr.lower()}). Row labels give the number of cardiac sentences per \
class. The Other class (*n* = {int(s.loc['Other', 'n_cardiac']):,}; \
threatening {s.loc['Other', 'share_threatening'] * 100:.1f}%, increased \
{s.loc['Other', 'share_increased'] * 100:.1f}%) is not drawn and is reported \
in the source data.{model_txt}
**d**, Share of cardiac sentences appraised as threatening in reports tagged \
positive (P) and difficult (D), within each class and pooled over all classes \
including Other (bottom row; {allr['share_threatening_positive'] * 100:.1f}% \
vs {allr['share_threatening_difficult'] * 100:.1f}%, \
*n* = {int(allr['n_positive']):,} and {int(allr['n_difficult']):,} sentences, \
Fisher's exact *P* = {_fmt_p(allr['p'])}), with Wilson 95% confidence \
intervals; row labels give sentence counts per group. Threatening versus \
other appraisals was compared between groups with a two-sided Fisher's exact \
test per class, Benjamini–Hochberg FDR-corrected over the {n_tested} tested \
classes; {len(sig)} of {n_tested} survive *q* < 0.05 ({sig_txt}).{low_txt}

Report groups follow the difficult-dominant rule of Fig. 4 \
(reports with both tag types count as difficult); \
{int(allr['n_untagged']):,} cardiac sentences come from reports with \
neither tag type and appear in **b** and **c** only. Tests treat sentences as \
independent; several sentences can come from one report.
"""
    p = out_dir / "fig5_cardiac_legend.md"
    p.write_text(text, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)

    print("=" * 66)
    print("MANUSCRIPT FIGURE 5 — what the heart says")
    print("=" * 66)

    card, excl = load_codes()
    card = attach_difficulty(card)
    comp, shares, diff = compute_tables(card)
    model_tab, inc_tab = compute_appraisal_model(card)
    assert_against_numbers(excl, comp, shares, diff, model_tab, inc_tab)

    for p in export_tables(comp, shares, diff, model_tab, inc_tab, out_dir):
        print(f"  wrote {p}")

    fig, pooled = build_figure(comp, shares, diff, excl)
    for w in save_manuscript_figure(fig, out_dir / "fig5_cardiac"):
        print(f"  wrote {w}")
    plt.close(fig)

    p = write_legend(comp, shares, diff, excl, pooled, model_tab, inc_tab,
                     out_dir)
    print(f"  wrote {p}")

    s = shares.set_index("drug_class")
    print("\nPanel c (threatening / increased, %):")
    for cls in CLASSES_ALL + ["All classes"]:
        print(f"  {cls:<13} n={int(s.loc[cls, 'n_cardiac']):>5,}  "
              f"thr {s.loc[cls, 'share_threatening'] * 100:5.1f}  "
              f"inc {s.loc[cls, 'share_increased'] * 100:5.1f}")
    print("\nPanel d (threatening %, positive -> difficult, q):")
    for _, r in diff.iterrows():
        print(f"  {r['drug_class']:<13} P {int(r['n_positive']):>5,} "
              f"{r['share_threatening_positive'] * 100:5.1f}  "
              f"D {int(r['n_difficult']):>5,} "
              f"{r['share_threatening_difficult'] * 100:5.1f}  "
              f"p {_p_console(r['p'])}  q {_p_console(r['q'])}")
    print("\nAppraisal model (OR [95% CI], p):")
    for _, r in model_tab.iterrows():
        if r["term"].startswith("block"):
            print(f"  {r['model']:<11} {r['term']:<30} chi2({int(r['df'])}) "
                  f"= {r['chi2']:.2f}  p {_p_console(r['p'])}")
        else:
            print(f"  {r['model']:<11} {r['term']:<10} {r['level']:<13} "
                  f"{r['odds_ratio']:.3f} [{r['ci_low']:.3f}, "
                  f"{r['ci_high']:.3f}]  p {_p_console(r['p'])}  n {r['n']}")
    print("\nIncreased-only threatening share:")
    for _, r in inc_tab.iterrows():
        print(f"  {r['drug_class']:<13} n {r['n_increased']:>5}  "
              f"{r['share_threatening'] * 100:5.1f}% "
              f"[{r['ci_lo'] * 100:.1f}, {r['ci_hi'] * 100:.1f}]")
    print("\nDone.")


if __name__ == "__main__":
    main()
