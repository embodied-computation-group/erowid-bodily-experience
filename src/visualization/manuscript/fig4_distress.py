"""Manuscript Figure 4: difficulty and mediation.

Four
panels, 180 mm wide:

  a  Dumbbell: mean domain share of topic-assigned sentences in Positive vs
     Difficult reports, all ten domains, sorted by the difficult-minus-positive
     shift (largest positive shift on top).
  b  Heatmap: Cohen's d (difficult - positive) for eight drug classes x ten
     domains, BH-FDR significance marks over all 80 cells.
  c  Path diagram of the primary mediation model of the
     cardiac-difficulty link: cardiac share -> anxiety
     (masked LLM rating) -> Difficult tag, plus the direct path; a, b, c' with
     95% bootstrap CIs, then indirect effect, total effect and proportion
     mediated.  All paths class-adjusted.
  d  Cannabinoid vs Stimulant two-group model: group estimates of a, b, c',
     a*b and total (point-range, class colours), their Cannabinoid - Stimulant
     differences with CIs, and proportion mediated in a separate strip on its
     own scale.  The joint test of equal a, b, c' is printed beside the panel.

The social-setting panel is a supplementary figure:
src/visualization/manuscript/sfig_social_setting.py.

Analysis rules for a and b are inherited from the results scripts, which are
not modified:

  * report population, domain proportions and the difficult-dominant tie rule
      src/visualization/difficulty_domain_deepdive.py::load_data
  * Cohen's d, BH-FDR
      src/visualization/difficulty_domain_deepdive.py::_cohens_d / _fdr_correct

Panels c and d only read results/mediation/ (written by
src/analysis/mediation/mediation.R); nothing is re-estimated here.

Render-time assertions (a mismatch aborts before any file is written):
  * a/b: difficulty group Ns equal registry/numbers.json
    difficulty.n_per_group_mainline.
  * c/d: every displayed estimate and CI in the model CSVs equals the same
    quantity in results/mediation/summary.json; Ns and bootstrap counts agree
    across files.

Panel b rows follow style.DRUG_CLASS_DISPLAY_ORDER; `--order current` renders
the superseded DRUG_CLASS_ORDER as fig4_current.* for comparison.  Panel d
lists Stimulant before Cannabinoid, the order of the two in the display order.

Usage:
    .venv/Scripts/python.exe src/visualization/manuscript/fig4_distress.py
    .venv/Scripts/python.exe src/visualization/manuscript/fig4_distress.py --order current
    .venv/Scripts/python.exe src/visualization/manuscript/fig4_distress.py --out-dir figures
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
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from scipy import stats as sp_stats  # noqa: E402

_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import (  # noqa: E402
    CLASS_ORDER_VARIANTS,
    DIFF_COLORS,
    DIFFICULTY_CATS,
    DIVERGING_CMAP,
    DOMAIN_LABELS,
    DOMAIN_LABELS_SHORT,
    DOMAIN_ORDER,
    DRUG_CLASS_COLORS,
    DRUG_CLASS_DISPLAY_ORDER,
    DRUG_CLASS_ORDER,
    FONT_SIZE_LABEL,
    FONT_SIZE_MIN,
    FONT_SIZE_TICK,
    INK,
    INK_FAINT,
    INK_LIGHT,
    MAX_HEIGHT_MM,
    MIN_N,
    apply_manuscript_style,
    mm,
    panel_label,
    save_manuscript_figure,
)

# The results script we reuse rather than re-implement.  Importing it applies
# the *old* figure style; apply_manuscript_style() below undoes that.
from src.visualization.difficulty_domain_deepdive import (  # noqa: E402
    _cohens_d,
    _fdr_correct,
    load_data as load_difficulty_data,
)

INPUT_DIR = _root / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
MEDIATION_DIR = _root / "results" / "mediation"
NUMBERS_JSON = _root / "registry" / "numbers.json"
DEFAULT_OUT_DIR = _root / "figures"

DOMAIN_COLS = [f"domain_{d}_prop" for d in DOMAIN_ORDER]
DIFF_GROUPS = ["Difficult", "Positive"]

# Panel d groups, in display order (Stimulant precedes Cannabinoid in
# DRUG_CLASS_DISPLAY_ORDER); suffixes are the lavaan labels of model 6.
GROUPS = [g for g in DRUG_CLASS_DISPLAY_ORDER if g in ("Cannabinoid", "Stimulant")]
GROUP_SUFFIX = {"Cannabinoid": "can", "Stimulant": "sti"}

PRIME = "′"
TIMES = "×"
MINUS = "−"

# Quantities shown in c and d.  key: (primary label, model-6 stem, display).
PATHS = [
    ("a", "a", "a", "a"),
    ("b", "b", "b", "b"),
    ("c_prime", "c", "c", f"c{PRIME}"),
    ("indirect", "indirect", "ind", f"a{TIMES}b"),
    ("total", "total", "tot", "Total"),
]
PROP = ("prop_mediated", "prop_mediated", "prop", "Mediated")

Z95 = sp_stats.norm.ppf(0.975)

# Figure geometry, millimetres from the bottom-left of a 180 x 148 mm canvas.
# No footnotes live in the artwork; all wording goes to fig4_legend.md.
FIG_W_MM = 180.0
FIG_H_MM = 148.0
assert FIG_H_MM <= MAX_HEIGHT_MM

TOP_ROW_BOT = 86.0
TOP_ROW_H = 54.0
PANEL_A_BOX = (18.0, TOP_ROW_BOT, 36.0, TOP_ROW_H)
PANEL_B_BOX = (88.0, TOP_ROW_BOT, 64.0, TOP_ROW_H)
CBAR_BOX = (157.0, TOP_ROW_BOT + 16.0, 2.2, 32.0)
STAR_KEY_XY = (155.5, TOP_ROW_BOT + 10.5)
#: Size of the significance asterisks in panel b and its key (points).
STAR_PT = 9.0

PANEL_C_BOX = (0.0, 2.0, 98.0, 62.0)          # blank drawing axes, mm units
D_EST_BOX = (113.0, 28.0, 33.0, 30.0)          # group estimates
D_DIF_BOX = (152.0, 28.0, 26.0, 30.0)          # Cannabinoid - Stimulant
D_PROP_H = 5.0
D_PROP_BOT = 11.0
D_EST_PROP_BOX = (D_EST_BOX[0], D_PROP_BOT, D_EST_BOX[2], D_PROP_H)
D_DIF_PROP_BOX = (D_DIF_BOX[0], D_PROP_BOT, D_DIF_BOX[2], D_PROP_H)

# Panel letters, figure millimetres (top-left corner of the letter box).
LETTER_TOP_Y = 143.5
LETTER_BOT_Y = 65.5
LETTERS = {"a": (1.5, LETTER_TOP_Y), "b": (62.0, LETTER_TOP_Y),
           "c": (1.5, LETTER_BOT_Y), "d": (101.0, LETTER_BOT_Y)}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _box(x_mm, y_mm, w_mm, h_mm):
    """Millimetre rectangle -> figure-fraction rect for fig.add_axes."""
    return [x_mm / FIG_W_MM, y_mm / FIG_H_MM, w_mm / FIG_W_MM, h_mm / FIG_H_MM]


def _letter(ax, letter, box):
    """Panel letter at a fixed figure position, through style.panel_label."""
    x_mm, y_mm = LETTERS[letter]
    ax_left, ax_bot, _, ax_h = box
    panel_label(ax, letter, dx_mm=x_mm - ax_left, dy_mm=y_mm - (ax_bot + ax_h))


def _mean_ci(values: pd.Series):
    """Mean and normal-approximation 95% CI of a per-report proportion."""
    v = np.asarray(values, dtype=float)
    n = v.size
    if n < 2:
        m = float(v.mean()) if n else np.nan
        return m, m, m, n
    m = float(v.mean())
    sem = float(v.std(ddof=1)) / np.sqrt(n)
    return m, m - Z95 * sem, m + Z95 * sem, n


def _sig_marks(q: float) -> str:
    if not np.isfinite(q):
        return ""
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return ""


def _text_on(rgba) -> str:
    """INK or white, whichever reads on this cell colour (relative luminance)."""
    r, g, b = rgba[:3]

    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    lum = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    return INK if lum > 0.45 else "white"


def _numbers_json() -> dict:
    with open(NUMBERS_JSON, encoding="utf-8") as fh:
        return json.load(fh)


def _leaf(node):
    """numbers.json leaves are {'value': ..., 'source': ...} wrappers."""
    return node["value"] if isinstance(node, dict) and "value" in node else node


def _declutter(ys, min_sep):
    """Nudge label positions apart, preserving order (greedy, symmetric)."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    sorted_y = out[order]
    for i in range(1, len(sorted_y)):
        if sorted_y[i] - sorted_y[i - 1] < min_sep:
            sorted_y[i] = sorted_y[i - 1] + min_sep
    # re-centre so the block is not pushed systematically upward
    shift = (np.mean(np.array(ys)[order]) - np.mean(sorted_y))
    sorted_y = sorted_y + shift
    out[order] = sorted_y
    return out


def _num(v: float, nd: int = 2) -> str:
    """Fixed decimals with a typographic minus."""
    s = f"{v:.{nd}f}"
    return s.replace("-", MINUS)


def _ci_text(r: dict, nd: int = 2) -> str:
    return f"[{_num(r['lo'], nd)}, {_num(r['hi'], nd)}]"


def _pct(v: float) -> str:
    return f"{v * 100:.0f}%"


# ---------------------------------------------------------------------------
# Computation: panels a and b
# ---------------------------------------------------------------------------

def compute_tables():
    """Return (difficulty means, per-class Cohen's d, group Ns)."""
    print("Loading report-level domain proportions ...")
    df, domain_cols = load_difficulty_data(INPUT_DIR)
    assert domain_cols == DOMAIN_COLS, "domain column order changed"

    df_d = df[df["difficulty"].notna()].copy()
    n_diff_group = {g: int((df_d["difficulty"] == g).sum()) for g in DIFF_GROUPS}

    # --- assertions against numbers.json --------------------------------
    nums = _numbers_json()
    want_diff = _leaf(nums["difficulty"]["n_per_group_mainline"])
    print("Assertions against registry/numbers.json (panels a, b):")
    for g in DIFF_GROUPS:
        print(f"  difficulty {g:<12} computed {n_diff_group[g]:>6,}  "
              f"numbers.json {int(want_diff[g]):>6,}  "
              f"{'OK' if n_diff_group[g] == int(want_diff[g]) else 'MISMATCH'}")
    for g in DIFF_GROUPS:
        assert n_diff_group[g] == int(want_diff[g]), (
            f"difficulty group {g}: {n_diff_group[g]} != {want_diff[g]}")

    # --- panel a: domain means by difficulty group ----------------------
    rows = []
    for dom, col in zip(DOMAIN_ORDER, DOMAIN_COLS):
        rec = {"domain": dom, "domain_label": DOMAIN_LABELS_SHORT[dom]}
        for g in DIFF_GROUPS:
            m, lo, hi, n = _mean_ci(df_d.loc[df_d["difficulty"] == g, col])
            key = g.lower()
            rec[f"mean_{key}"] = m
            rec[f"ci_lo_{key}"] = lo
            rec[f"ci_hi_{key}"] = hi
            rec[f"n_{key}"] = n
        rec["shift"] = rec["mean_difficult"] - rec["mean_positive"]
        rows.append(rec)
    diff_means = pd.DataFrame(rows).sort_values("shift", ascending=False)
    diff_means = diff_means.reset_index(drop=True)

    # --- panel b: per-class Cohen's d, FDR over all class x domain cells -
    rows = []
    for cls in DRUG_CLASS_ORDER:
        for dom, col in zip(DOMAIN_ORDER, DOMAIN_COLS):
            g1 = df_d.loc[(df_d["drug_class"] == cls) &
                          (df_d["difficulty"] == "Difficult"), col]
            g2 = df_d.loc[(df_d["drug_class"] == cls) &
                          (df_d["difficulty"] == "Positive"), col]
            n1, n2 = len(g1), len(g2)
            enough = n1 >= MIN_N and n2 >= MIN_N
            if enough:
                d = _cohens_d(g1, g2)
                _, p = sp_stats.ttest_ind(g1, g2, equal_var=False)
            else:
                d, p = np.nan, np.nan
            rows.append({"drug_class": cls, "domain": dom,
                         "domain_label": DOMAIN_LABELS_SHORT[dom],
                         "n_difficult": n1, "n_positive": n2,
                         "sufficient_n": enough, "d": d, "p": p})
    cohens = pd.DataFrame(rows)
    ok = cohens["p"].notna()
    cohens["q"] = np.nan
    if ok.any():
        cohens.loc[ok, "q"] = _fdr_correct(cohens.loc[ok, "p"].values)

    return diff_means, cohens, n_diff_group


# ---------------------------------------------------------------------------
# Mediation results: panels c and d (read only; asserted across files)
# ---------------------------------------------------------------------------

def _row(df: pd.DataFrame, label: str) -> dict:
    r = df.loc[df["label"] == label]
    assert len(r) == 1, f"expected one row labelled {label!r}, got {len(r)}"
    r = r.iloc[0]
    return {"est": float(r["est"]), "lo": float(r["ci.lower"]),
            "hi": float(r["ci.upper"]), "se": float(r["se"]),
            "p": float(r["pvalue"]), "n": int(r["n"]),
            "n_boot": int(r["n_boot"])}


def _same(got: dict, want: dict, what: str, tol: float = 1e-9):
    pairs = (("est", "est"), ("lo", "ci_lower"), ("hi", "ci_upper"))
    bad = [(k, got[k], want[w]) for k, w in pairs
           if abs(got[k] - float(want[w])) > tol]
    status = "OK" if not bad else f"MISMATCH {bad}"
    print(f"  {what:<34} est {got['est']:+.4f} "
          f"[{got['lo']:+.4f}, {got['hi']:+.4f}]  {status}")
    assert not bad, f"{what}: CSV differs from summary.json: {bad}"


def load_mediation() -> dict:
    """Primary and two-group estimates, asserted against summary.json."""
    with open(MEDIATION_DIR / "summary.json", encoding="utf-8") as fh:
        summ = json.load(fh)
    m1 = pd.read_csv(MEDIATION_DIR / "model1_primary_anxiety_probit.csv")
    m6 = pd.read_csv(MEDIATION_DIR / "model6_groups_cannabinoid_vs_stimulant.csv")
    m6t = pd.read_csv(MEDIATION_DIR / "model6_groups_equal_paths_test.csv")

    prim_s = summ["primary"]
    grp_s = summ["checks"]["cannabinoid_vs_stimulant"]
    n_boot = int(summ["inference"]["bootstrap_draws"])

    print("Assertions, results/mediation CSVs against summary.json "
          "(panels c, d):")
    out = {"primary": {}, "groups": {g: {} for g in GROUPS}, "diff": {}}

    # primary model
    for key, lab, _, _ in PATHS + [PROP]:
        r = _row(m1, lab)
        _same(r, prim_s[lab], f"primary {lab}")
        assert r["n"] == int(prim_s["n"]), "primary n differs"
        assert r["n_boot"] == int(prim_s["n_boot_ok"]) == n_boot, (
            "primary bootstrap count differs")
        out["primary"][key] = r

    # two-group model
    for key, _, stem, _ in PATHS + [PROP]:
        for g in GROUPS:
            lab = f"{stem}_{GROUP_SUFFIX[g]}"
            r = _row(m6, lab)
            _same(r, grp_s[lab], f"groups {lab}")
            assert r["n_boot"] == int(grp_s["n_boot_ok"]) == n_boot
            out["groups"][g][key] = r
        lab = f"diff_{stem}"
        r = _row(m6, lab)
        _same(r, grp_s[lab], f"groups {lab}")
        out["diff"][key] = r

    # Ns across files
    n_grp = {g: int(grp_s["groups"][g]["n"]) for g in GROUPS}
    n6 = int(m6["n"].iloc[0])
    assert (m6["n"] == n6).all()
    assert n6 == int(grp_s["n"]) == sum(n_grp.values()), "group n differs"
    for g in GROUPS:
        assert n_grp[g] == int(prim_s["n_per_class"][g]), (
            f"{g}: group-model n {n_grp[g]} != primary per-class n "
            f"{prim_s['n_per_class'][g]}")
    assert int(prim_s["n"]) == sum(int(v) for v in prim_s["n_per_class"].values())
    assert int(prim_s["n"]) == int(prim_s["n_difficult"]) + int(prim_s["n_positive"])
    print(f"  Ns: primary {int(prim_s['n']):,} "
          f"(Difficult {int(prim_s['n_difficult']):,}, Positive "
          f"{int(prim_s['n_positive']):,}); groups "
          + ", ".join(f"{g} {n_grp[g]:,}" for g in GROUPS)
          + f" (sum {n6:,})  OK")

    # equal-paths test
    t = m6t.iloc[0]
    ts = grp_s["equal_paths_test"]
    assert abs(float(t["chisq_diff"]) - float(ts["chisq_diff"])) < 1e-6
    assert int(t["df_diff"]) == int(ts["df_diff"])
    assert abs(float(t["pvalue"]) - float(ts["pvalue"])) < 1e-9
    assert int(t["n"]) == n6
    print(f"  equal-paths test chisq {float(t['chisq_diff']):.3f}, df "
          f"{int(t['df_diff'])}, p {float(t['pvalue']):.4f}  OK")

    out["test"] = {"chisq": float(t["chisq_diff"]), "df": int(t["df_diff"]),
                   "p": float(t["pvalue"]), "name": str(t["test"])}
    out["n"] = {"primary": int(prim_s["n"]),
                "difficult": int(prim_s["n_difficult"]),
                "positive": int(prim_s["n_positive"]),
                "groups": n_grp, "groups_total": n6,
                "per_class": {k: int(v) for k, v in prim_s["n_per_class"].items()}}
    out["n_boot"] = n_boot
    out["seed"] = int(summ["inference"]["seed"])
    out["df_primary"] = int(prim_s["df"])
    return out


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

def _panel_a(ax, diff_means):
    n = len(diff_means)
    y = np.arange(n)[::-1]          # largest shift on top

    pos_c = DIFF_COLORS["Positive"]
    dif_c = DIFF_COLORS["Difficult"]

    for yi, (_, r) in zip(y, diff_means.iterrows()):
        p_m, d_m = r["mean_positive"] * 100, r["mean_difficult"] * 100
        ax.plot([p_m, d_m], [yi, yi], color=INK_FAINT, lw=0.6,
                solid_capstyle="butt", zorder=1)
        for m, lo, hi, c in (
            (p_m, r["ci_lo_positive"] * 100, r["ci_hi_positive"] * 100, pos_c),
            (d_m, r["ci_lo_difficult"] * 100, r["ci_hi_difficult"] * 100, dif_c),
        ):
            ax.plot([lo, hi], [yi, yi], color=c, lw=0.5, solid_capstyle="butt",
                    zorder=2)
            ax.plot([m], [yi], marker="o", ms=3.0, color=c, mec="white",
                    mew=0.35, zorder=3, linestyle="none")

    ax.set_yticks(y)
    ax.set_yticklabels(diff_means["domain_label"], fontsize=FONT_SIZE_TICK,
                       color=INK)
    ax.set_ylim(-0.7, n - 0.05)
    ax.set_xlabel("Share of topic-assigned sentences (%)",
                  fontsize=FONT_SIZE_LABEL, labelpad=2)

    lo = min(diff_means["ci_lo_positive"].min(), diff_means["ci_lo_difficult"].min())
    hi = max(diff_means["ci_hi_positive"].max(), diff_means["ci_hi_difficult"].max())
    pad = (hi - lo) * 0.06
    ax.set_xlim(max(0.0, lo * 100 - pad * 100), hi * 100 + pad * 100)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.tick_params(axis="x", pad=1.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    # direct labels on the top (largest-shift) row rather than a legend box
    top = diff_means.iloc[0]
    ax.annotate("Positive", xy=(top["mean_positive"] * 100, n - 1 + 0.45),
                ha="center", va="bottom", fontsize=FONT_SIZE_TICK,
                color=pos_c, annotation_clip=False)
    ax.annotate("Difficult", xy=(top["mean_difficult"] * 100, n - 1 + 0.45),
                ha="center", va="bottom", fontsize=FONT_SIZE_TICK,
                color=dif_c, annotation_clip=False)


def _panel_b(ax, cax, cohens, class_order):
    classes = list(class_order)
    grid = np.full((len(classes), len(DOMAIN_ORDER)), np.nan)
    marks = np.empty_like(grid, dtype=object)
    low_n = np.zeros_like(grid, dtype=bool)
    idx = cohens.set_index(["drug_class", "domain"])

    for i, cls in enumerate(classes):
        for j, dom in enumerate(DOMAIN_ORDER):
            r = idx.loc[(cls, dom)]
            if not bool(r["sufficient_n"]):
                low_n[i, j] = True
                marks[i, j] = ""
                continue
            grid[i, j] = float(r["d"])
            marks[i, j] = _sig_marks(float(r["q"]))

    # Symmetric limits at the largest observed |d| so the strongest cells use
    # the full arm of the ramp; ticks are printed to one decimal.
    vmax = float(np.nanmax(np.abs(grid)))
    cmap = DIVERGING_CMAP
    norm = plt.Normalize(vmin=-vmax, vmax=vmax)

    masked = np.ma.masked_invalid(grid)
    mesh = ax.pcolormesh(np.arange(len(DOMAIN_ORDER) + 1),
                         np.arange(len(classes) + 1), masked,
                         cmap=cmap, norm=norm,
                         edgecolors="white", linewidth=0.3)
    ax.invert_yaxis()
    ax.set_aspect("auto")

    for i in range(len(classes)):
        for j in range(len(DOMAIN_ORDER)):
            if low_n[i, j]:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=INK_FAINT,
                                       alpha=0.4, edgecolor="white",
                                       linewidth=0.3, zorder=2))
                ax.text(j + 0.5, i + 0.5, f"$n$ < {MIN_N}", ha="center",
                        va="center", fontsize=FONT_SIZE_MIN, color=INK_LIGHT,
                        zorder=3)
                continue
            if marks[i, j]:
                # Asterisks sit high in the em box: set them larger than the
                # text and nudge them down so they centre in the cell.
                ax.text(j + 0.5, i + 0.68, marks[i, j], ha="center",
                        va="center", fontsize=STAR_PT,
                        color=_text_on(cmap(norm(grid[i, j]))), zorder=3)

    counts = idx.groupby("drug_class")[["n_difficult", "n_positive"]].max()
    row_labels = [
        f"{cls}\nD {int(counts.loc[cls, 'n_difficult']):,} | "
        f"P {int(counts.loc[cls, 'n_positive']):,}"
        for cls in classes
    ]
    ax.set_yticks(np.arange(len(classes)) + 0.5)
    ax.set_yticklabels(row_labels, fontsize=FONT_SIZE_TICK, color=INK,
                       linespacing=1.15)
    ax.set_xticks(np.arange(len(DOMAIN_ORDER)) + 0.5)
    ax.set_xticklabels([DOMAIN_LABELS_SHORT[d] for d in DOMAIN_ORDER],
                       rotation=45, ha="right", rotation_mode="anchor",
                       fontsize=FONT_SIZE_TICK, color=INK)
    ax.tick_params(axis="both", length=0, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(False)

    cb = ax.figure.colorbar(mesh, cax=cax, orientation="vertical")
    cb.outline.set_visible(False)
    cb.set_label(f"Cohen's $d$ (difficult {MINUS} positive)",
                 fontsize=FONT_SIZE_TICK, labelpad=2.0, color=INK)
    cb.ax.tick_params(labelsize=FONT_SIZE_TICK, length=1.5, width=0.4,
                      pad=1.0, color=INK)
    cb.set_ticks([-vmax, 0.0, vmax])
    cb.set_ticklabels([_num(-vmax, 1), "0.0", _num(vmax, 1)])

    # The only key in the artwork: the meaning of the marks drawn on it,
    # with the stars at the size they are drawn in the cells.
    x0, y0 = STAR_KEY_XY
    for k, (stars, thr) in enumerate((("*", "0.05"), ("**", "0.01"),
                                      ("***", "0.001"))):
        yk = (y0 - k * 3.4) / FIG_H_MM
        ax.figure.text(x0 / FIG_W_MM, yk - 0.8 / FIG_H_MM, stars,
                       fontsize=STAR_PT, color=INK, va="center", ha="left")
        ax.figure.text((x0 + 5.6) / FIG_W_MM, yk, f"$q$ < {thr}",
                       fontsize=FONT_SIZE_LABEL, color=INK, va="center",
                       ha="left")
    return int(low_n.sum()), vmax


# --- panel c: path diagram -------------------------------------------------

def _node(ax, cx, cy, w, h, title, sub):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0,rounding_size=0.8",
        linewidth=0.6, edgecolor=INK, facecolor="white", zorder=3))
    ax.text(cx, cy + 1.3, title, ha="center", va="center",
            fontsize=FONT_SIZE_LABEL, color=INK, zorder=4)
    ax.text(cx, cy - 1.9, sub, ha="center", va="center",
            fontsize=FONT_SIZE_TICK, color=INK_LIGHT, zorder=4)


def _path_arrow(ax, p0, p1):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="-|>", linewidth=0.7, color=INK,
                                shrinkA=0, shrinkB=0, mutation_scale=6),
                zorder=2, annotation_clip=False)


def _path_label(ax, x, y, sym, r, ha):
    ax.text(x, y + 1.5, f"{sym} = {_num(r['est'])}", ha=ha, va="center",
            fontsize=FONT_SIZE_LABEL, color=INK)
    ax.text(x, y - 1.5, _ci_text(r), ha=ha, va="center",
            fontsize=FONT_SIZE_TICK, color=INK_LIGHT)


def _panel_c(ax, med):
    """Triangle path diagram in millimetre data units."""
    W, H = PANEL_C_BOX[2], PANEL_C_BOX[3]
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor("none")

    p = med["primary"]
    bw, bh = 26.0, 9.5
    xX, xY, yXY = 15.0, 83.0, 28.0
    xM, yM = 49.0, 51.0

    _node(ax, xX, yXY, bw, bh, "Cardiac share", "of the report")
    _node(ax, xM, yM, bw + 4.0, bh, "Anxiety", "masked LLM rating")
    _node(ax, xY, yXY, bw, bh, "Difficult", "vs Positive tag")

    # a: cardiac -> anxiety ; b: anxiety -> difficult ; c': direct
    a0 = (xX + 4.0, yXY + bh / 2)
    a1 = (xM - (bw + 4.0) / 2, yM - 1.5)
    b0 = (xM + (bw + 4.0) / 2, yM - 1.5)
    b1 = (xY - 4.0, yXY + bh / 2)
    _path_arrow(ax, a0, a1)
    _path_arrow(ax, b0, b1)
    _path_arrow(ax, (xX + bw / 2, yXY), (xY - bw / 2, yXY))

    mid_a = ((a0[0] + a1[0]) / 2, (a0[1] + a1[1]) / 2)
    mid_b = ((b0[0] + b1[0]) / 2, (b0[1] + b1[1]) / 2)
    _path_label(ax, mid_a[0] - 2.5, mid_a[1] + 3.0, "a", p["a"], "right")
    _path_label(ax, mid_b[0] + 2.5, mid_b[1] + 3.0, "b", p["b"], "left")
    ax.text((xX + xY) / 2, yXY + 1.6,
            f"c{PRIME} = {_num(p['c_prime']['est'])}  "
            f"{_ci_text(p['c_prime'])}",
            ha="center", va="bottom", fontsize=FONT_SIZE_TICK, color=INK)

    # effect summary, a small two-column table under the diagram
    rows = [
        (f"Indirect (a{TIMES}b)", f"{_num(p['indirect']['est'])}",
         _ci_text(p["indirect"])),
        (f"Total (a{TIMES}b + c{PRIME})", f"{_num(p['total']['est'])}",
         _ci_text(p["total"])),
        ("Proportion mediated", _pct(p["prop_mediated"]["est"]),
         f"[{_pct(p['prop_mediated']['lo'])}, {_pct(p['prop_mediated']['hi'])}]"),
    ]
    x_lab, x_val, x_ci = 46.5, 49.0, 55.5
    for k, (lab, val, ci) in enumerate(rows):
        y = 16.0 - k * 3.3
        ax.text(x_lab, y, lab, ha="right", va="center",
                fontsize=FONT_SIZE_TICK, color=INK)
        ax.text(x_val, y, val, ha="left", va="center",
                fontsize=FONT_SIZE_TICK, color=INK)
        ax.text(x_ci, y, ci, ha="left", va="center",
                fontsize=FONT_SIZE_TICK, color=INK_LIGHT)
    ax.plot([12.0, 86.0], [19.4, 19.4], color=INK_FAINT, lw=0.4,
            solid_capstyle="butt")

    n = med["n"]
    ax.text(W / 2, 3.0,
            f"Adjusted for drug class; $n$ = {n['primary']:,} reports",
            ha="center", va="center", fontsize=FONT_SIZE_TICK, color=INK_LIGHT)


# --- panel d: Cannabinoid vs Stimulant --------------------------------------

def _style_strip(ax, xlabel):
    ax.set_xlabel(xlabel, fontsize=FONT_SIZE_TICK, labelpad=1.5)
    ax.tick_params(axis="x", labelsize=FONT_SIZE_TICK, pad=1.2, length=1.8)
    ax.tick_params(axis="y", length=0, pad=1.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def _point_range(ax, y, r, color, scale=1.0, ms=2.8):
    ax.plot([r["lo"] * scale, r["hi"] * scale], [y, y], color=color, lw=0.8,
            solid_capstyle="butt", zorder=2)
    ax.plot([r["est"] * scale], [y], marker="o", ms=ms, color=color,
            mec="white", mew=0.35, linestyle="none", zorder=3)


def _panel_d(axes, med):
    ax_e, ax_d, ax_ep, ax_dp = axes
    keys = [k for k, *_ in PATHS]
    labels = [lab for *_, lab in PATHS]
    ny = len(keys)
    y = np.arange(ny)[::-1].astype(float)
    off = {GROUPS[0]: 0.17, GROUPS[1]: -0.17}

    # group estimates
    for yi, k in zip(y, keys):
        for g in GROUPS:
            _point_range(ax_e, yi + off[g], med["groups"][g][k],
                         DRUG_CLASS_COLORS[g])
    ax_e.set_yticks(y)
    ax_e.set_yticklabels(labels, fontsize=FONT_SIZE_TICK, color=INK)
    ax_e.set_ylim(-0.6, ny - 0.4)
    hi = max(med["groups"][g][k]["hi"] for g in GROUPS for k in keys)
    ax_e.set_xlim(0.0, np.ceil(hi * 10) / 10)
    ax_e.set_xticks(np.arange(0.0, ax_e.get_xlim()[1] + 1e-9, 0.2))
    ax_e.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: _num(v, 1)))
    _style_strip(ax_e, "Estimate (standardised)")

    # differences, Cannabinoid - Stimulant
    for yi, k in zip(y, keys):
        _point_range(ax_d, yi, med["diff"][k], INK)
    ax_d.axvline(0.0, color=INK_FAINT, lw=0.5, zorder=1)
    ax_d.set_yticks(y)
    ax_d.set_yticklabels([])
    ax_d.set_ylim(ax_e.get_ylim())
    dlo = min(med["diff"][k]["lo"] for k in keys)
    dhi = max(med["diff"][k]["hi"] for k in keys)
    ax_d.set_xlim(np.floor(dlo * 10) / 10, np.ceil(dhi * 10) / 10)
    ax_d.set_xticks(np.arange(ax_d.get_xlim()[0], ax_d.get_xlim()[1] + 1e-9, 0.1))
    ax_d.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: _num(v, 1)))
    _style_strip(ax_d, f"Cannabinoid {MINUS} Stimulant")

    # proportion mediated strip, on its own percent scale
    pk = PROP[0]
    for g in GROUPS:
        _point_range(ax_ep, off[g] * 1.6, med["groups"][g][pk],
                     DRUG_CLASS_COLORS[g], scale=100)
    ax_ep.set_yticks([0.0])
    ax_ep.set_yticklabels([PROP[3]], fontsize=FONT_SIZE_TICK, color=INK)
    ax_ep.set_ylim(-0.6, 0.6)
    ax_ep.set_xlim(0, 100)
    ax_ep.set_xticks([0, 25, 50, 75, 100])
    _style_strip(ax_ep, "Proportion mediated (%)")

    _point_range(ax_dp, 0.0, med["diff"][pk], INK, scale=100)
    ax_dp.axvline(0.0, color=INK_FAINT, lw=0.5, zorder=1)
    ax_dp.set_yticks([0.0])
    ax_dp.set_yticklabels([])
    ax_dp.set_ylim(-0.6, 0.6)
    dp = med["diff"][pk]
    lo_p = np.floor(dp["lo"] * 10) * 10
    hi_p = np.ceil(dp["hi"] * 10) * 10
    ax_dp.set_xlim(min(lo_p, -10), max(hi_p, 10))
    ax_dp.set_xticks([t for t in (-40, -20, 0, 20) if
                      ax_dp.get_xlim()[0] <= t <= ax_dp.get_xlim()[1]])
    ax_dp.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: _num(v, 0)))
    _style_strip(ax_dp, "Difference (points)")

    # group key, direct-labelled in class colours above the estimate strip
    fig = ax_e.figure
    x0 = D_EST_BOX[0] / FIG_W_MM
    top = D_EST_BOX[1] + D_EST_BOX[3]
    for k, g in enumerate(GROUPS):
        fig.text(x0, (top + 5.2 - k * 2.7) / FIG_H_MM,
                 f"{g} ($n$ = {med['n']['groups'][g]:,})",
                 fontsize=FONT_SIZE_TICK, color=DRUG_CLASS_COLORS[g],
                 ha="left", va="center")

    # joint test, above the difference strip
    t = med["test"]
    p_txt = f"{t['p']:.3f}"
    fig.text(D_DIF_BOX[0] / FIG_W_MM, (top + 5.2) / FIG_H_MM,
             f"Equal a, b, c{PRIME}:",
             fontsize=FONT_SIZE_TICK, color=INK_LIGHT, ha="left", va="center")
    fig.text(D_DIF_BOX[0] / FIG_W_MM, (top + 2.5) / FIG_H_MM,
             f"χ²({t['df']}) = {t['chisq']:.2f}, $P$ = {p_txt}",
             fontsize=FONT_SIZE_TICK, color=INK_LIGHT, ha="left", va="center")


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------

def build_figure(diff_means, cohens, med, class_order):
    apply_manuscript_style()
    fig = plt.figure(figsize=(mm(FIG_W_MM), mm(FIG_H_MM)))

    ax_a = fig.add_axes(_box(*PANEL_A_BOX))
    ax_b = fig.add_axes(_box(*PANEL_B_BOX))
    cax = fig.add_axes(_box(*CBAR_BOX))
    ax_c = fig.add_axes(_box(*PANEL_C_BOX))
    ax_de = fig.add_axes(_box(*D_EST_BOX))
    ax_dd = fig.add_axes(_box(*D_DIF_BOX))
    ax_dep = fig.add_axes(_box(*D_EST_PROP_BOX))
    ax_ddp = fig.add_axes(_box(*D_DIF_PROP_BOX))

    _panel_a(ax_a, diff_means)
    n_low, vmax = _panel_b(ax_b, cax, cohens, class_order)
    _panel_c(ax_c, med)
    _panel_d((ax_de, ax_dd, ax_dep, ax_ddp), med)

    _letter(ax_a, "a", PANEL_A_BOX)
    _letter(ax_b, "b", PANEL_B_BOX)
    _letter(ax_c, "c", PANEL_C_BOX)
    _letter(ax_de, "d", D_EST_BOX)
    return fig, n_low, vmax


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

def export_tables(diff_means, cohens, med, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    a = diff_means[[
        "domain", "domain_label",
        "mean_difficult", "ci_lo_difficult", "ci_hi_difficult", "n_difficult",
        "mean_positive", "ci_lo_positive", "ci_hi_positive", "n_positive",
        "shift",
    ]]
    p = out_dir / "fig4_difficulty_domain_means.csv"
    a.to_csv(p, index=False)
    paths.append(p)

    b = cohens[["drug_class", "domain", "domain_label", "n_difficult",
                "n_positive", "sufficient_n", "d", "p", "q"]]
    p = out_dir / "fig4_difficulty_cohens_d.csv"
    b.to_csv(p, index=False)
    paths.append(p)

    rows = []
    blocks = [("c", "primary_class_adjusted", med["n"]["primary"],
               med["primary"])]
    blocks += [("d", f"group_{g.lower()}", med["n"]["groups"][g],
                med["groups"][g]) for g in GROUPS]
    blocks += [("d", "difference_cannabinoid_minus_stimulant",
                med["n"]["groups_total"], med["diff"])]
    for panel, model, n, block in blocks:
        for key, *_ in PATHS + [PROP]:
            r = block[key]
            rows.append({"panel": panel, "model": model, "quantity": key,
                         "est": r["est"], "ci_lower": r["lo"],
                         "ci_upper": r["hi"], "se_boot": r["se"],
                         "pvalue": r["p"], "n": n, "n_boot": r["n_boot"]})
    t = med["test"]
    rows.append({"panel": "d", "model": "equal_paths_test_a_b_c",
                 "quantity": "chisq_diff", "est": t["chisq"],
                 "ci_lower": np.nan, "ci_upper": np.nan, "se_boot": np.nan,
                 "pvalue": t["p"], "n": med["n"]["groups_total"],
                 "n_boot": np.nan})
    p = out_dir / "fig4_mediation_estimates.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    paths.append(p)
    return paths


def _fmt(r: dict, nd: int = 2) -> str:
    return f"{_num(r['est'], nd)} (95% CI {_num(r['lo'], nd)} to {_num(r['hi'], nd)})"


def _fmt_pct(r: dict) -> str:
    return f"{_pct(r['est'])} (95% CI {_pct(r['lo'])} to {_pct(r['hi'])})"


def write_legend(diff_means, cohens, n_diff_group, vmax, med,
                 out_dir: Path) -> Path:
    """Draft Nature-style legend; every number is formatted from the data."""
    top = diff_means.iloc[0]
    n_cells = int(cohens["sufficient_n"].sum())
    card = cohens[(cohens["domain"] == "cardiac") & cohens["sufficient_n"]]
    n_card_sig = int((card["q"] < 0.05).sum())
    n_sig = int((cohens["q"] < 0.05).sum())
    p = med["primary"]
    g = med["groups"]
    d = med["diff"]
    n = med["n"]
    t = med["test"]
    can, sti = "Cannabinoid", "Stimulant"
    # Panel d wording is built from the estimates so it cannot outlive them.
    paths3 = [("a", "a"), ("b", "b"), ("c_prime", f"c{PRIME}")]
    larger = [sym for k, sym in paths3 if g[can][k]["est"] > g[sti][k]["est"]]
    if len(larger) == len(paths3):
        lead = f"Point estimates of all three paths are larger in {can} reports"
    elif larger:
        lead = (f"Point estimates of {' and '.join(larger)} are larger in "
                f"{can} reports")
    else:
        lead = f"No path estimate is larger in {can} reports"
    cmp = "; ".join(f"{sym} {_num(g[can][k]['est'])} vs {_num(g[sti][k]['est'])}"
                    for k, sym in paths3)
    spans = {k: d[k]["lo"] < 0 < d[k]["hi"] for k, *_ in PATHS + [PROP]}
    k_big, sym_big = max(paths3, key=lambda kv: abs(d[kv[0]]["est"]))
    if all(spans.values()):
        span_note = (f"but every {can}-minus-{sti} interval includes "
                     f"zero, including the largest difference, in {sym_big} "
                     f"({_num(d[k_big]['est'])}, 95% CI "
                     f"{_num(d[k_big]['lo'])} to {_num(d[k_big]['hi'])})")
    else:
        excl = [sym for k, *_, sym in PATHS + [PROP] if not spans[k]]
        span_note = (f"and the {can}-minus-{sti} interval excludes zero for "
                     f"{', '.join(excl)}")
    prop_note = ("interval includes zero" if spans["prop_mediated"]
                 else "interval excludes zero")
    test_note = ("so the paths are not identical, but no single path "
                 "difference is resolved" if all(spans.values()) and t["p"] < 0.05
                 else "")

    def _and(xs):
        return ", ".join(xs[:-1]) + " and " + xs[-1]
    tags_d = _and(DIFFICULTY_CATS["Difficult"])
    tags_p = _and(DIFFICULTY_CATS["Positive"])

    text = f"""<!-- Generated by the Fig. 4 script; every number is formatted from the data
and asserted against the numbers registry. Do not edit by hand. -->

# Figure 4 — draft legend

**Cardiac language is associated with difficult experiences across drug classes, largely through rated anxiety.**

**a**, Mean share of all topic-assigned sentences (including non-interoceptive \
topics) falling in each bodily domain, for reports tagged Difficult \
(*n* = {n_diff_group['Difficult']:,} reports) and Positive \
(*n* = {n_diff_group['Positive']:,}), Other included. Reports carrying both tag \
types count as Difficult (difficult-dominant tie rule); reports with neither \
are excluded. Points are group means and whiskers 95% confidence intervals \
from the normal approximation to the standard error of the per-report \
proportions. Domains are ordered by Difficult minus Positive, largest first: \
{DOMAIN_LABELS[top['domain']].lower()} shows the largest shift \
({top['mean_positive'] * 100:.1f}% to {top['mean_difficult'] * 100:.1f}%, \
{top['shift'] * 100:+.1f} percentage points).
**b**, Cohen's *d* for the same Difficult-minus-Positive contrast within each of \
the eight drug classes ({n_cells} class × domain cells; row labels give the \
Difficult (D) and Positive (P) report counts). Warm cells mark domains \
over-represented in difficult reports, cool cells the reverse; the scale is \
symmetric about zero at the largest observed effect (|*d*| = {vmax:.2f}). \
Asterisks mark two-sided Welch *t*-tests surviving Benjamini–Hochberg correction \
across all {len(cohens)} cells (\\* *q* < 0.05, \\*\\* *q* < 0.01, \\*\\*\\* *q* < 0.001; \
{n_sig} cells). The cardiac column is positive in all {len(card)} classes \
(*d* = {card['d'].min():.2f} to {card['d'].max():.2f}; {n_card_sig} significant).
**c**, Mediation of the cardiac-Difficult association by anxiety, in \
*n* = {n['primary']:,} reports tagged Difficult ({n['difficult']:,}) or Positive \
({n['positive']:,}) in the eight drug classes. Exposure: the report's cardiac \
share (as in **a**). Mediator: anxiety rated 0 to 4 by a language model \
(gpt-4.1-mini) from the report text with interoceptive sentences (classifier \
score 0.75 or above) masked. Outcome: the Difficult tag, modelled as probit. \
Cardiac share and anxiety are z-scored on the analysed sample. Mediator and \
outcome are adjusted for drug class (seven indicators, reference Psychedelic), \
and cardiac share is regressed on class. Path a is in standard deviations of \
anxiety per standard deviation of cardiac share; b and c{PRIME} are probit \
coefficients on the latent-response scale (standard deviations of the latent \
Difficult response, given class, per standard deviation of the predictor), not \
changes in probability. a = {_fmt(p['a'])}; b = {_fmt(p['b'])}; \
c{PRIME} (direct) = {_fmt(p['c_prime'])}; indirect a{TIMES}b = \
{_fmt(p['indirect'])}; total = {_fmt(p['total'])}; proportion mediated \
{_fmt_pct(p['prop_mediated'])}. Intervals are nonparametric bootstrap \
percentile intervals ({med['n_boot']:,} resamples). The model is saturated \
(df = {med['df_primary']}), so the data cannot choose its direction: the model \
with anxiety and cardiac share swapped fits equally well. The decomposition \
holds under the assumed order cardiac share, anxiety, Difficult and is not a \
causal estimate. The anxiety ratings have not been validated against human \
raters.
**d**, The model of **c** fitted separately to {sti} (*n* = {n['groups'][sti]:,}) and {can} (*n* = {n['groups'][can]:,}) reports as a two-group model with all paths free and no class terms, in the units of **c**. Left, group estimates with 95% bootstrap intervals; right, {can} minus {sti}; bottom strip, proportion mediated on its own scale. {lead} ({cmp}), {span_note}. The share of the total effect carried by anxiety is {_pct(g[can]['prop_mediated']['est'])} in {can} and {_pct(g[sti]['prop_mediated']['est'])} in {sti} reports (difference {_num(d['prop_mediated']['est'] * 100, 0)} percentage points, 95% CI {_num(d['prop_mediated']['lo'] * 100, 0)} to {_num(d['prop_mediated']['hi'] * 100, 0)}; {prop_note}). The joint scaled chi-square difference test (WLSMV) rejects equal a, b and c{PRIME} in the two groups ({chr(0x03c7)}{chr(0x00b2)} = {t['chisq']:.2f}, df = {t['df']}, *P* = {t['p']:.3f}){', ' + test_note if test_note else ''}. Because the latent-response scale is set within each group, group differences in b and c{PRIME} can partly reflect different residual variance.

Report population in **a** and **b**: reports with at least one topic \
assignment, including assignments to non-interoceptive topics. Difficult \
tags: {tags_d}; Positive tags: {tags_p} (Erowid categories). Mediation models were \
fitted with lavaan (Methods).
"""
    path = out_dir / "fig4_legend.md"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help="Directory for the figure and CSV outputs.")
    ap.add_argument("--order", choices=("arousal", "current"),
                    default="arousal",
                    help="Drug-class row order for panel b. 'arousal' (the "
                         "adopted order, DRUG_CLASS_DISPLAY_ORDER) writes "
                         "fig4.*; 'current' (DRUG_CLASS_ORDER) writes "
                         "fig4_current.*.")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    if args.order == "arousal":
        name, class_order = "fig4", DRUG_CLASS_DISPLAY_ORDER
    else:
        name, class_order = "fig4_current", CLASS_ORDER_VARIANTS["current"]

    print("=" * 66)
    print("MANUSCRIPT FIGURE 4 — difficulty and mediation")
    print("=" * 66)

    diff_means, cohens, n_diff_group = compute_tables()
    med = load_mediation()

    paths = export_tables(diff_means, cohens, med, out_dir)
    for p in paths:
        print(f"  wrote {p}")

    top_row = diff_means.iloc[0]
    print(f"\nPanel a top row (largest difficult-positive shift): "
          f"{top_row['domain']} ({top_row['shift'] * 100:+.2f} pp)")
    card = cohens[(cohens["domain"] == "cardiac") & cohens["sufficient_n"]]
    print(f"Cardiac column: {int((card['d'] > 0).sum())}/{len(card)} classes "
          f"with positive d; min d = {card['d'].min():.3f} "
          f"({card.loc[card['d'].idxmin(), 'drug_class']})")

    fig, n_low, vmax = build_figure(diff_means, cohens, med, class_order)
    written = save_manuscript_figure(fig, out_dir / name)
    plt.close(fig)
    for w in written:
        print(f"  wrote {w}")
    print(f"    panel b rows ({args.order}): {', '.join(class_order)}")
    print(f"    panel b symmetric limits: +/-{vmax:.3f}")
    print(f"    panel b cells greyed for n<{MIN_N}: {n_low}")

    legend_path = write_legend(diff_means, cohens, n_diff_group, vmax, med,
                               out_dir)
    print(f"  wrote {legend_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
