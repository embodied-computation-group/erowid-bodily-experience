"""
Manuscript Figure 3: Pharmacological fingerprints.

Four panels:

    a  class x domain heatmap of deviation from the pooled mean (pp),
       annotated only where |Cohen's d| >= 0.10 (class vs all other classes)
    b  eight polar-bar fingerprint glyphs, one per class (hero panel), plus a
       key glyph that names the ten domain positions once
    c  eight-class decoding: cross-validated macro-F1 by feature set (best
       estimator per set) against stratified chance
    d  eight-class confusion matrix of the selected decoder, row-normalised,
       classes in display order

Decoding (c, d) uses the eight analysed classes as the target; the
13-group decoding is drawn by
sfig_decoding_fine.py.

Class order: the arousal gradient
(src.core.style.DRUG_CLASS_ORDER_AROUSAL) is the default and writes fig3.*;
`--order current` renders src.core.style.DRUG_CLASS_ORDER as fig3_current.*.

Panel b is also written on its own (180 x 60 mm) as fig3b_glyphs*.

Usage:
    .venv/Scripts/python.exe src/visualization/manuscript/fig3_fingerprints.py
    .venv/Scripts/python.exe src/visualization/manuscript/fig3_fingerprints.py --order current
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.core.style import (  # noqa: E402
    DIVERGING_CMAP,
    DOMAIN_LABELS,
    DOMAIN_LABELS_SHORT,
    DOMAIN_LABELS_WRAPPED,
    DOMAIN_ORDER,
    DRUG_CLASS_COLORS,
    DRUG_CLASS_ORDER,
    DRUG_CLASS_ORDER_AROUSAL,
    INK,
    INK_FAINT,
    INK_LIGHT,
    INTERO_DOMAINS,
    SEQUENTIAL_CMAP,
    apply_manuscript_style,
    mm,
    panel_label,
    save_manuscript_figure,
)

# domain_overview_figures calls apply_figure_style() at import time; we reset
# to the manuscript rcParams afterwards, in main().
from src.visualization.domain_overview_figures import (  # noqa: E402
    load_report_domain_props,
)

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
DEFAULT_OUT_DIR = _ROOT / "figures"
NUMBERS_PATH = _ROOT / "registry" / "numbers.json"
DECODING_DIR = _ROOT / "results" / "revision" / "decoding"
CV_PATH = DECODING_DIR / "cv_results_eight_class.csv"
CONFUSION_PATH = DECODING_DIR / "confusion_rownorm_eight_class.csv"
REPORT_PATH = DECODING_DIR / "classification_report_eight_class.csv"
SUMMARY_PATH = DECODING_DIR / "summary.csv"

#: Annotation threshold for panel a (class-vs-rest effect size).
D_THRESHOLD = 0.10

#: Confusion cells at or above this recall are annotated (panel d).
CM_ANNOT_MIN = 0.10

#: Feature sets in plain words; the number of features on its own line.
FEATURE_SET_LABELS = {
    "Domain (10d)": "Domain shares\n(10 features)",
    "Topic (95d)": "Topic shares\n(95 features)",
    "Domain+Topic (105d)": "Domain and topic\nshares (105 features)",
    "InteroProb (10d)": "Score summary\n(10 features)",
    "InteroProb+Topic (105d)": "Score summary and\ntopic shares\n(105 features)",
}

#: The same names on one line, for legend text.
FEATURE_SET_NAMES = {
    "Domain (10d)": "domain shares (10 features)",
    "Topic (95d)": "topic shares (95 features)",
    "Domain+Topic (105d)": "domain and topic shares (105 features)",
    "InteroProb (10d)": "classifier-score summary (10 features)",
    "InteroProb+Topic (105d)": "score summary and topic shares (105 features)",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _text_on(rgba) -> str:
    """INK or white, whichever contrasts with the cell fill."""
    r, g, b = mcolors.to_rgb(rgba)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if lum < 0.55 else INK


def _strip(ax):
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)


MINUS = "−"


def _signed(v: float, nd: int = 1) -> str:
    """Signed number with a true minus sign."""
    return f"{v:+.{nd}f}".replace("-", MINUS)


def _numbers() -> dict:
    with open(NUMBERS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _leaf(node):
    """numbers.json leaves are {'value': ..., 'source': ...}."""
    return node["value"] if isinstance(node, dict) and "value" in node else node


def _same(got: float, want: float, what: str, tol: float = 5e-5) -> None:
    if abs(float(got) - float(want)) > tol:
        raise AssertionError(f"{what}: {got} != numbers.json {want}")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def compute_fingerprints(rdf: pd.DataFrame):
    """Return (deviation_pp, cohens_d, class_n), all indexed class x domain."""
    classes = DRUG_CLASS_ORDER
    corpus_mean = rdf[INTERO_DOMAINS].mean()          # pooled over 8 classes

    dev = {}
    dvals = {}
    class_n = {}
    for cls in classes:
        in_cls = rdf["drug_class"] == cls
        a = rdf.loc[in_cls, INTERO_DOMAINS]
        b = rdf.loc[~in_cls, INTERO_DOMAINS]
        class_n[cls] = int(in_cls.sum())
        dev[cls] = (a.mean() - corpus_mean) * 100.0   # percentage points

        na, nb = len(a), len(b)
        pooled = np.sqrt(
            ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
        )
        dvals[cls] = (a.mean() - b.mean()) / pooled

    dev = pd.DataFrame(dev).T.loc[classes, INTERO_DOMAINS]
    dvals = pd.DataFrame(dvals).T.loc[classes, INTERO_DOMAINS]
    return dev, dvals, class_n


def best_per_feature_set(cv: pd.DataFrame) -> pd.DataFrame:
    """Best (non-chance) estimator per feature set, ascending CV macro-F1."""
    real = cv[~cv["model"].str.startswith("Chance")].copy()
    idx = real.groupby("feature_set")["cv_f1_macro_mean"].idxmax()
    return real.loc[idx].sort_values("cv_f1_macro_mean").reset_index(drop=True)


def load_decoding(nums: dict) -> dict:
    """Eight-class decoding results, asserted against decoding_eight_class.*."""
    reg = nums["decoding_eight_class"]
    cv = pd.read_csv(CV_PATH)
    best = best_per_feature_set(cv)
    chance_rows = cv[cv["model"] == "Chance (stratified)"]
    chance = float(chance_rows["cv_f1_macro_mean"].iloc[0])
    if not np.allclose(chance_rows["cv_f1_macro_mean"], chance):
        raise AssertionError("stratified chance differs between feature sets")

    top = best.iloc[int(best["cv_f1_macro_mean"].idxmax())]
    _same(int(cv["n_reports"].iloc[0]), _leaf(reg["n_reports"]), "n_reports", 0)
    _same(top["cv_f1_macro_mean"], _leaf(reg["macro_f1_cv_mean"]), "best CV macro-F1")
    _same(top["cv_f1_macro_std"], _leaf(reg["macro_f1_cv_sd"]), "best CV macro-F1 SD")
    _same(chance, _leaf(reg["chance_macro_f1"]), "stratified chance", 5e-4)
    if (top["feature_set"] != _leaf(reg["selected_feature_set"])
            or top["model"] != _leaf(reg["selected_estimator"])):
        raise AssertionError("selected feature set / estimator differ from numbers.json")
    print(f"  OK: eight-class decoding n = {int(cv['n_reports'].iloc[0]):,}, best CV "
          f"macro-F1 {top['cv_f1_macro_mean']:.4f} +/- {top['cv_f1_macro_std']:.4f} "
          f"({top['feature_set']}, {top['model']}), chance {chance:.4f}")

    cm = pd.read_csv(CONFUSION_PATH, index_col=0)
    if set(cm.index) != set(DRUG_CLASS_ORDER) or set(cm.columns) != set(DRUG_CLASS_ORDER):
        raise AssertionError(f"confusion labels differ: {list(cm.index)}")
    if not np.allclose(cm.sum(axis=1), 1.0, atol=2e-3):
        raise AssertionError("confusion rows do not sum to 1")
    rec = _leaf(reg["recall_per_class"])
    for c in DRUG_CLASS_ORDER:
        _same(cm.loc[c, c], rec[c], f"recall {c}", 1e-4)
    rep = pd.read_csv(REPORT_PATH, index_col=0)
    n_test = int(rep.loc[DRUG_CLASS_ORDER, "support"].sum())
    _same(n_test, _leaf(reg["n_test"]), "n_test", 0)
    _same(rep.loc["macro avg", "f1-score"], _leaf(reg["macro_f1_test"]), "test macro-F1")
    print(f"  OK: confusion diagonal == recall_per_class; test n = {n_test:,}")
    return {"best": best, "chance": chance, "cm": cm, "n_test": n_test,
            "n_reports": int(cv["n_reports"].iloc[0]), "top": top,
            "test_f1": float(rep.loc["macro avg", "f1-score"])}


# ---------------------------------------------------------------------------
# Panel b: the reusable glyph
# ---------------------------------------------------------------------------

def _angles():
    n = len(INTERO_DOMAINS)
    return {d: 2 * np.pi * i / n for i, d in enumerate(INTERO_DOMAINS)}


def _glyph_frame(ax, rmax_view: float):
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, rmax_view)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["polar"].set_visible(False)
    ax.set_facecolor("none")


def _tracks_and_ring(ax, r0, rmax, width):
    angles = _angles()
    r_inner = 0.04 * rmax
    for dom in INTERO_DOMAINS:
        ax.bar(angles[dom], rmax - r_inner, width=width, bottom=r_inner,
               color=INK_FAINT, alpha=0.18, linewidth=0, zorder=0,
               align="center")
    theta = np.linspace(0, 2 * np.pi, 361)
    ax.plot(theta, np.full_like(theta, r0), lw=0.4, ls=(0, (2.0, 2.0)),
            color=INK_FAINT, alpha=0.7, zorder=1, clip_on=False)


def draw_fingerprint(ax, deviations: dict, color, r0: float, rmax: float,
                     bar_frac: float = 0.55):
    """Draw one polar-bar fingerprint glyph on a polar axes.

    Domains sit at fixed angles in ``INTERO_DOMAINS`` order, cardiac at
    12 o'clock, running clockwise.  The dashed ring (radius r0) is the pooled
    mean; positive deviations extend outward in the class colour, negative
    ones inward in grey outlined in the class colour.  The domain names are
    drawn once, on the key glyph (draw_key_glyph).
    """
    width = 2 * np.pi / len(INTERO_DOMAINS) * bar_frac
    angles = _angles()
    _glyph_frame(ax, rmax)
    _tracks_and_ring(ax, r0, rmax, width)
    for dom in INTERO_DOMAINS:
        v = float(deviations.get(dom, 0.0))
        ang = angles[dom]
        if v >= 0:
            ax.bar(ang, v, width=width, bottom=r0, color=color,
                   linewidth=0, zorder=3, align="center")
        else:
            ax.bar(ang, -v, width=width, bottom=r0 + v, facecolor=INK_FAINT,
                   edgecolor=color, linewidth=0.3, zorder=2, align="center")


def draw_key_glyph(ax, r0: float, rmax: float, shrink: float = 1.45,
                   fontsize: float = 5.5, bar_frac: float = 0.55):
    """Empty glyph (tracks and pooled-mean ring) with every domain named.

    The view is widened by `shrink` so the ring is smaller than a class glyph
    and the full domain names (DOMAIN_LABELS_WRAPPED) fit around it, set
    outward from the ring: left-aligned on the right half, right-aligned on
    the left half, centred at 12 and 6 o'clock.
    """
    width = 2 * np.pi / len(INTERO_DOMAINS) * bar_frac
    _glyph_frame(ax, rmax * shrink)
    _tracks_and_ring(ax, r0, rmax, width)
    for dom, ang in _angles().items():
        s = np.sin(ang)
        ha = "center" if abs(s) < 0.2 else ("left" if s > 0 else "right")
        c = np.cos(ang)
        va = "bottom" if c > 0.5 else ("top" if c < -0.5 else "center")
        ax.text(ang, rmax * 1.12, DOMAIN_LABELS_WRAPPED[dom], ha=ha, va=va,
                fontsize=fontsize, color=INK, linespacing=1.0,
                clip_on=False, zorder=5)


def _square_axes(fig, cx, cy, side_in, polar=True):
    """Add a square axes of `side_in` inches centred at figure fraction (cx, cy)."""
    fw, fh = fig.get_size_inches()
    w, h = side_in / fw, side_in / fh
    return fig.add_axes([cx - w / 2, cy - h / 2, w, h],
                        projection="polar" if polar else None)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

def panel_a(fig, gs, cax, dev, dvals, class_n, class_order):
    ax = fig.add_subplot(gs)
    mat = dev.loc[class_order, DOMAIN_ORDER].values
    dmat = dvals.loc[class_order, DOMAIN_ORDER].values

    vmax = float(np.nanmax(np.abs(mat)))
    vmax = np.ceil(vmax)
    cmap = DIVERGING_CMAP
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    nrow, ncol = mat.shape
    qm = ax.pcolormesh(np.arange(ncol + 1), np.arange(nrow + 1), mat[::-1],
                       cmap=cmap, norm=norm, edgecolors="white",
                       linewidth=0.3, antialiased=True)

    for i in range(nrow):
        for j in range(ncol):
            if abs(dmat[i, j]) < D_THRESHOLD:
                continue
            val = mat[i, j]
            y = nrow - 1 - i
            ax.text(j + 0.5, y + 0.5, _signed(val), ha="center", va="center",
                    fontsize=5.5, color=_text_on(cmap(norm(val))))

    ax.set_xticks(np.arange(ncol) + 0.5)
    ax.set_xticklabels([DOMAIN_LABELS_SHORT[d] for d in DOMAIN_ORDER],
                       rotation=45, ha="right", rotation_mode="anchor",
                       fontsize=6, color=INK)
    ax.set_yticks(np.arange(nrow) + 0.5)
    ax.set_yticklabels(
        [f"{c} ($n$ = {class_n[c]:,})" for c in class_order][::-1],
        fontsize=6, color=INK,
    )
    ax.set_xlim(0, ncol)
    ax.set_ylim(0, nrow)
    _strip(ax)
    ax.tick_params(axis="x", pad=0.5)
    ax.tick_params(axis="y", pad=1.5)

    cb = fig.colorbar(qm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.5, length=1.5, width=0.4, color=INK,
                      labelcolor=INK, pad=1.0)
    cb.set_label("Deviation from pooled mean (pp)",
                 fontsize=6, color=INK, labelpad=2.0)
    cb.set_ticks([-vmax, 0, vmax])
    cb.set_ticklabels([f"{MINUS}{vmax:.0f}", "0", f"+{vmax:.0f}"])
    return ax


def _glyph_scale(dev):
    """Shared r0 / rmax so all glyphs are on one scale."""
    dmin = float(dev.values.min())
    dmax = float(dev.values.max())
    r0 = abs(min(dmin, 0.0)) * 1.06 + 0.3
    rmax = r0 + dmax * 1.06
    return r0, rmax


def panel_b(fig, centres, side_in, dev, class_order, r0, rmax, key_centre,
            name_fontsize=6.5, name_dy=-0.03):
    """Eight equal glyphs at `centres` (figure fractions) plus the key glyph.

    Every glyph is the same size, so radial lengths are comparable by eye
    across classes; the domain names are drawn once, on the key.
    """
    axes = []
    for (cx, cy), cls in zip(centres, class_order):
        ax = _square_axes(fig, cx, cy, side_in)
        draw_fingerprint(ax, dev.loc[cls].to_dict(), DRUG_CLASS_COLORS[cls],
                         r0, rmax)
        ax.text(0.5, name_dy, cls, transform=ax.transAxes, ha="center",
                va="top", fontsize=name_fontsize, fontweight="bold", color=INK)
        axes.append(ax)
    kx, ky = key_centre
    ax_k = _square_axes(fig, kx, ky, side_in)
    draw_key_glyph(ax_k, r0, rmax)
    ax_k.text(0.5, name_dy - 0.10, "Dashed ring: pooled mean",
              transform=ax_k.transAxes, ha="center", va="top", fontsize=6,
              color=INK_LIGHT)
    return axes, ax_k


def _grid_centres(rect, ncols, nrows, name_band=0.20):
    x0, y0, w, h = rect
    cw, ch = w / ncols, h / nrows
    return [(x0 + (c + 0.5) * cw, y0 + h - (r + 0.5 * (1 - name_band)) * ch)
            for r in range(nrows) for c in range(ncols)], cw, ch


def panel_c(fig, gs, best, chance, xmax=None):
    """Lollipops of CV macro-F1 per feature set, from the chance line."""
    ax = fig.add_subplot(gs)
    y = np.arange(len(best))
    vals = best["cv_f1_macro_mean"].values
    sds = best["cv_f1_macro_std"].values
    top = int(np.argmax(vals))

    ax.axvline(chance, ls=(0, (2.5, 2.0)), lw=0.5, color=INK_FAINT, zorder=1)
    ax.text(chance + 0.004, len(best) - 0.62, f"chance {chance:.3f}", fontsize=5.5,
            color=INK_LIGHT, ha="left", va="bottom")

    for i in range(len(best)):
        ax.plot([chance, vals[i]], [y[i], y[i]], lw=0.6, color=INK_FAINT,
                solid_capstyle="butt", zorder=1)

    ax.errorbar(vals, y, xerr=sds, fmt="none", ecolor=INK, elinewidth=0.5,
                capsize=0, zorder=2)
    for i in range(len(best)):
        face = INK if i == top else "white"
        ax.plot(vals[i], y[i], "o", ms=5.7, mfc=face, mec=INK, mew=0.6, zorder=3)
    ax.text(vals[top] + sds[top] + 0.008, y[top], f"{vals[top]:.3f}",
            fontsize=6, color=INK, va="center", ha="left")

    ax.set_yticks(y)
    ax.set_yticklabels(
        [FEATURE_SET_LABELS.get(f, f) for f in best["feature_set"]],
        fontsize=6, color=INK, linespacing=1.1,
    )
    ax.set_ylim(-0.5, len(best) - 0.5)
    if xmax is None:
        xmax = np.ceil((vals.max() + sds.max()) * 10 + 0.6) / 10
    ax.set_xlim(0.0, xmax)
    ticks = np.arange(0.0, xmax + 1e-9, 0.1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.1f}" for t in ticks])
    ax.set_xlabel("Macro-F1 (5-fold cross-validation)", fontsize=7, color=INK,
                  labelpad=2)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.tick_params(axis="x", pad=1.5)
    return ax


def panel_d(fig, gs, cax, cm: pd.DataFrame, order):
    """Row-normalised eight-class confusion matrix in display order."""
    ax = fig.add_subplot(gs)
    mat = cm.loc[order, order].values
    n = len(order)
    cmap = SEQUENTIAL_CMAP
    vmax = float(np.ceil(np.nanmax(mat) * 10) / 10)
    norm = mcolors.Normalize(vmin=0.0, vmax=vmax)

    qm = ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), mat[::-1],
                       cmap=cmap, norm=norm, edgecolors="white",
                       linewidth=0.3, antialiased=True)
    for i in range(n):
        for j in range(n):
            v = mat[i, j]
            if v < CM_ANNOT_MIN:
                continue
            ax.text(j + 0.5, n - 1 - i + 0.5, f"{v:.2f}",
                    ha="center", va="center", fontsize=5.5,
                    color=_text_on(cmap(norm(v))))
    # the diagonal (correct predictions) outlined, so recall reads at a glance
    for k in range(n):
        ax.add_patch(Rectangle((k, n - 1 - k), 1, 1, fill=False,
                               edgecolor=INK, linewidth=0.6, zorder=5))

    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_xticklabels(order, rotation=45, ha="right", rotation_mode="anchor",
                       fontsize=6, color=INK)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels(order[::-1], fontsize=6, color=INK)
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_aspect("equal")
    ax.set_xlabel("Predicted class", fontsize=7, color=INK, labelpad=2)
    ax.set_ylabel("True class", fontsize=7, color=INK, labelpad=2)
    _strip(ax)
    ax.tick_params(axis="both", pad=1.5)

    cb = fig.colorbar(qm, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.5, length=1.5, width=0.4, color=INK,
                      labelcolor=INK, pad=1.0)
    cb.set_label("Share of true class", fontsize=5.5, color=INK, labelpad=2.0)
    cb.set_ticks([0.0, vmax])
    cb.set_ticklabels(["0.0", f"{vmax:.1f}"])
    return ax


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------

#: Panel letters are aligned to two figure-fraction columns.
_LETTER_X = (0.030, 0.520)


def _letter(ax, letter, col, y_top_frac, fig):
    """panel_label with offsets solved so letters align across panels."""
    box = ax.get_position()
    dx_mm = (_LETTER_X[col] - box.x0) * fig.get_size_inches()[0] * 25.4
    dy_mm = (y_top_frac - box.y1) * fig.get_size_inches()[1] * 25.4
    panel_label(ax, letter, dx_mm=dx_mm, dy_mm=dy_mm)


def build_figure(dev, dvals, class_n, dec, class_order):
    fig = plt.figure(figsize=(mm(180), mm(168)))
    r0, rmax = _glyph_scale(dev)

    # --- a: deviation heatmap (top left) -----------------------------------
    gs_a = fig.add_gridspec(1, 1, left=0.185, right=0.445,
                            top=0.968, bottom=0.660)
    cax_a = fig.add_axes([0.205, 0.548, 0.175, 0.010])
    ax_a = panel_a(fig, gs_a[0], cax_a, dev, dvals, class_n, class_order)
    _letter(ax_a, "a", 0, 0.980, fig)

    # --- b: key + eight fingerprint glyphs on a 3 x 3 grid (top right) -------
    centres, cw, ch = _grid_centres((0.505, 0.560, 0.490, 0.415), 3, 3)
    fw, fh = fig.get_size_inches()
    side_in = min(cw * fw * 0.94, ch * 0.80 * fh * 0.96)
    axes_b, ax_key = panel_b(fig, centres[1:], side_in, dev, class_order, r0,
                             rmax, key_centre=centres[0])
    _letter(ax_key, "b", 1, 0.980, fig)

    # --- c: decoding by feature set (bottom left) --------------------------
    gs_c = fig.add_gridspec(1, 1, left=0.185, right=0.440,
                            top=0.430, bottom=0.120)
    ax_c = panel_c(fig, gs_c[0], dec["best"], dec["chance"])
    _letter(ax_c, "c", 0, 0.478, fig)

    # --- d: confusion matrix (bottom right) --------------------------------
    gs_d = fig.add_gridspec(1, 1, left=0.630, right=0.920,
                            top=0.440, bottom=0.130)
    cax_d = fig.add_axes([0.945, 0.200, 0.008, 0.120])
    ax_d = panel_d(fig, gs_d[0], cax_d, dec["cm"], list(class_order))
    _letter(ax_d, "d", 1, 0.478, fig)
    return fig


def build_panel_b_only(dev, class_order):
    """Standalone panel b at 180 x 60 mm: the key, then eight glyphs, in a row."""
    fig = plt.figure(figsize=(mm(180), mm(60)))
    r0, rmax = _glyph_scale(dev)
    # the key needs room for its names: it takes two of ten equal slots
    slot = 1.0 / 10
    side_in = slot * 0.94 * fig.get_size_inches()[0]
    cy = 0.56
    key_centre = (slot * 1.0, cy)
    centres = [(slot * (2.5 + k), cy) for k in range(8)]
    panel_b(fig, centres, side_in, dev, class_order, r0, rmax, key_centre)
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure,
                             facecolor="none", edgecolor="none"))
    return fig


# ---------------------------------------------------------------------------
# Legend sidecar
# ---------------------------------------------------------------------------

def write_legend(path: Path, dev, dvals, class_n, dec, nums, r0, rmax,
                 class_order) -> Path:
    """Draft Nature-style legend; every number is formatted from the data."""
    n_total = sum(class_n.values())
    n_annot = int((dvals.abs() >= D_THRESHOLD).sum().sum())
    n_cells = int(dvals.size)
    dmin, dmax = float(dev.values.min()), float(dev.values.max())
    dmin_cls, dmin_dom = dev.stack().idxmin()
    dmax_cls, dmax_dom = dev.stack().idxmax()
    vmax = float(np.ceil(np.nanmax(np.abs(dev.values))))

    reg = nums["decoding_eight_class"]
    best, chance, top = dec["best"], dec["chance"], dec["top"]
    ratio_cv = top["cv_f1_macro_mean"] / chance
    others = best[best["feature_set"] != top["feature_set"]].sort_values(
        "cv_f1_macro_mean", ascending=False)
    others_txt = "; ".join(
        f"{FEATURE_SET_NAMES[r.feature_set]} {r.cv_f1_macro_mean:.3f}"
        for r in others.itertuples())
    cm = dec["cm"]
    recall = {c: float(cm.loc[c, c]) for c in DRUG_CLASS_ORDER}
    hi_rec = max(recall, key=recall.get)
    lo_rec = min(recall, key=recall.get)
    off = cm.copy()
    for c in DRUG_CLASS_ORDER:
        off.loc[c, c] = np.nan
    pairs = off.stack().sort_values(ascending=False).head(3)
    conf_txt = "; ".join(f"{t} predicted as {p} {v:.2f}"
                         for (t, p), v in pairs.items())
    masked_cv = _leaf(reg["masked_macro_f1_cv_mean"])
    control_cv = _leaf(reg["control_macro_f1_cv_mean"])
    n_masked = _leaf(reg["masked_n_reports"])

    ns = "; ".join(f"{c} {class_n[c]:,}" for c in class_order)
    order_note = (
        f"Classes are ordered along an arousal gradient, "
        f"{class_order[0].lower()} to {class_order[-1].lower()}"
        if list(class_order) == list(DRUG_CLASS_ORDER_AROUSAL)
        else "Classes are in the project display order"
    )
    domains = ", ".join(DOMAIN_LABELS[d].lower() for d in INTERO_DOMAINS)

    text = f"""<!-- Generated by the Fig. 3 script; every number is formatted from the data
and asserted against the numbers registry. Do not edit by hand. -->

# Figure 3 legend (draft)

**Interoceptive profiles differ across drug classes and support class prediction.**

**a**, Interoceptive domain composition by drug class, expressed as the
deviation of each class from the pooled mean. For every report we computed the
proportion of its topic-assigned sentences falling in each of the ten
interoceptive domains; cell values are the class mean minus the mean over all
eight classes pooled, in percentage points (pp; colour scale ±{vmax:.0f} pp).
Deviations range from {_signed(dmin)} pp ({dmin_cls}, {DOMAIN_LABELS[dmin_dom].lower()})
to {_signed(dmax)} pp ({dmax_cls}, {DOMAIN_LABELS[dmax_dom].lower()}). Cells are
annotated only where the class-versus-rest effect size reaches |Cohen's *d*| ≥
{D_THRESHOLD:.2f} ({n_annot} of {n_cells} cells); the colour scale is shown for
every cell. {order_note}, in **a** and **b** alike. Reports with at least one
topic assignment, including non-interoceptive topics, *n* = {n_total:,}
({ns}).

**b**, Fingerprint glyphs, one per class, on a common radial scale. The key glyph
(top left) names the ten domains, which sit at fixed angles in physiological
order (cardiac at 12 o'clock, running clockwise: {domains}). The dashed ring is
the pooled mean, placed at a radius of {r0:.1f} pp so that the largest negative
deviation clears the centre; the outer limit is {rmax:.1f} pp. A wedge extends
outward from the ring, filled in the class colour, where the class is
over-represented in that domain, and inward, in grey outlined in the class
colour, where it is under-represented. Radial length is therefore directly
comparable across glyphs and equals the value in **a**.

**c**, Drug class decoded from interoceptive features, with the eight analysed
classes as the target (*n* = {dec['n_reports']:,} reports with at least one
sentence in an interoceptive domain). Points are the mean macro-F1 over
five-fold stratified cross-validation on the training set (80% of reports) for
the best estimator of each feature set (logistic regression, random forest or
gradient boosting); bars are the cross-validation standard deviation, and the
dashed line is the stratified-chance baseline ({chance:.3f}). Topic and domain
shares use interoceptive topics only; the score summary describes the
classifier scores of all sentences in a report. The best set, the score summary
and topic shares with logistic regression, reaches macro-F1
{top['cv_f1_macro_mean']:.3f} ± {top['cv_f1_macro_std']:.3f}, {ratio_cv:.1f}
times chance (other sets: {others_txt}). Removing every interoceptive sentence
that names a substance leaves decoding unchanged (macro-F1 {masked_cv:.3f} with
names removed versus {control_cv:.3f} on the same {n_masked:,} reports without
removal; Methods).

**d**, Confusion matrix of the selected decoder on the held-out test set
(*n* = {dec['n_test']:,} reports, evaluated once), normalised by row so each
cell is the share of a true class assigned to each predicted class and the
outlined diagonal gives recall. Cells of {CM_ANNOT_MIN:.2f} or more are
annotated. Recall ranges from {recall[lo_rec]:.2f} ({lo_rec}) to
{recall[hi_rec]:.2f} ({hi_rec}); test macro-F1 is {dec['test_f1']:.3f}. The
largest confusions are {conf_txt}. Classes are in the order of **a**.
"""
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--order", choices=["arousal", "current"],
                    default="arousal",
                    help="class display order; 'arousal' (default) writes "
                         "fig3.*, 'current' writes fig3_current.*")
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    nums = _numbers()

    print("Loading report-level domain proportions ...")
    rdf = load_report_domain_props()
    apply_manuscript_style()          # undo domain_overview's apply_figure_style

    dev, dvals, class_n = compute_fingerprints(rdf)

    # --- assertion 1: population Ns ---------------------------------------
    expected = _leaf(nums["drug_class"]["reports_per_class_topic_population"])
    mismatch = {c: (class_n[c], expected[c]) for c in DRUG_CLASS_ORDER
                if class_n[c] != expected[c]}
    if mismatch:
        raise AssertionError(f"report Ns differ from numbers.json: {mismatch}")
    print(f"  OK: eight-class Ns match numbers.json "
          f"(sum {sum(class_n.values()):,})")

    # --- exports -----------------------------------------------------------
    dev_out = dev.loc[DRUG_CLASS_ORDER, DOMAIN_ORDER].round(4)
    d_out = dvals.loc[DRUG_CLASS_ORDER, DOMAIN_ORDER].round(4)
    dev_out.to_csv(out_dir / "fig3_deviations_pp.csv", index_label="drug_class")
    d_out.to_csv(out_dir / "fig3_cohens_d.csv", index_label="drug_class")
    n_annot = int((d_out.abs() >= D_THRESHOLD).sum().sum())
    print(f"  Deviation range {dev.values.min():+.2f} .. "
          f"{dev.values.max():+.2f} pp; "
          f"{n_annot}/{d_out.size} cells pass |d| >= {D_THRESHOLD}")

    # --- decoding (eight classes) -------------------------------------------
    dec = load_decoding(nums)

    r0, rmax = _glyph_scale(dev)
    print(f"  Glyph scale: r0 = {r0:.2f} pp, rmax = {rmax:.2f} pp")

    if args.order == "arousal":
        class_order = DRUG_CLASS_ORDER_AROUSAL
        stem, stem_b = "fig3", "fig3b_glyphs"
    else:
        class_order = DRUG_CLASS_ORDER
        stem, stem_b = "fig3_current", "fig3b_glyphs_current"

    leg = write_legend(out_dir / "fig3_legend.md", dev, dvals, class_n, dec,
                       nums, r0, rmax, class_order)
    print(f"  wrote {leg}")

    written = []
    fig = build_figure(dev, dvals, class_n, dec, class_order)
    written += save_manuscript_figure(fig, out_dir / stem)
    plt.close(fig)

    figb = build_panel_b_only(dev, class_order)
    written += save_manuscript_figure(figb, out_dir / stem_b)
    plt.close(figb)

    for p in written:
        print(f"  wrote {p}")

    # drop superseded per-variant outputs
    stale = ["fig3_arousal", "fig3b_glyphs_arousal"]
    if args.order == "arousal":
        stale += ["fig3_current", "fig3b_glyphs_current"]
    for name in stale:
        for ext in ("pdf", "png"):
            p = out_dir / f"{name}.{ext}"
            if p.exists():
                p.unlink()
                print(f"  removed stale {p.name}")


if __name__ == "__main__":
    main()
