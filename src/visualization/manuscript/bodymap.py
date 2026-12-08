"""
Body-map prototype: interoceptive domain deviations drawn on a human silhouette.

An alternative to the polar-bar fingerprint glyph considered for Fig 3b
(not used in the paper).
The question this module exists to answer is empirical: does a stylised body
read better than a radial glyph at the size a Nature Communications panel
allows?  Render it, look at it, decide.

What is drawn
-------------
One silhouette per drug class.  For each of the ten interoceptive domains the
deviation of that domain's share of the class's topic-assigned sentences from
the corpus mean (percentage points) is encoded as:

  * spot domains (8)  -- a filled circle at an anatomical anchor whose AREA is
    proportional to the deviation when positive, and a thin open grey ring of
    the same area when negative.  Domains with more than one plausible
    location (pain: head + jaw; somatosensory: both hands + face) are drawn as
    a set of anchors whose areas sum to the single-spot area.
  * thermoregulatory -- "the skin": the silhouette outline stroke, whose width
    grows with a positive deviation; negative is a thin dashed outline.
  * fatigue          -- "the whole body": a translucent fill tint whose alpha
    grows with a positive deviation; negative is left untinted.

Two colour modes are produced so they can be compared side by side:
  * domain colour  -- each spot takes its DOMAIN_COLORS hue (which domain).
  * class colour   -- every positive spot takes the class hue (which drug).

Honest caveats, which are the point of the prototype
----------------------------------------------------
Four domains do not localise.  Somatosensory is skin anywhere, fatigue is the
whole body, thermoregulatory is skin temperature, vestibular is the inner ear.
Two of them are therefore given non-spot channels (outline, tint) that are not
comparable to the circle-area channel, and two are placed at anchors that
stand for the domain rather than locate it.  "Pain" is anchored at the head
because headache and jaw-clench topics dominate that domain, but pain also
covers muscle ache and gut cramp, so the head anchor over-claims.  Anything
read off this figure beyond rank and sign is over-reading it.

Coordinates
-----------
Body units: x in [-1.25, 1.25] (fingertip to fingertip), y in [0, 7.66]
(sole to crown), so stature is 7.66 units and the head is about 1.2 of them.

Usage
-----
    .venv/Scripts/python.exe src/visualization/manuscript/bodymap.py
    .venv/Scripts/python.exe src/visualization/manuscript/bodymap.py --debug-outline DIR

Outputs go to figures/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path as MplPath

_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import (  # noqa: E402
    DOMAIN_COLORS,
    DOMAIN_LABELS,
    DRUG_CLASS_COLORS,
    DRUG_CLASS_ORDER,
    DRUG_CLASS_ORDER_AROUSAL,
    FONT_SIZE_MIN,
    FONT_SIZE_TICK,
    INK,
    INK_FAINT,
    INK_LIGHT,
    INTERO_DOMAINS,
    apply_manuscript_style,
    mm,
    save_manuscript_figure,
)
from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402

DRAFTS_DIR = _root / "figures"
SENTENCES_PARQUET = (
    _root / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
    / "sentences_with_topics.parquet"
)
SHARED_DEVIATIONS_CSV = DRAFTS_DIR / "fig3_deviations_pp.csv"

# ---------------------------------------------------------------------------
# Silhouette geometry
# ---------------------------------------------------------------------------
# The right half of the outline, traced from the crown (0, 7.66) clockwise
# down the right side to the crotch (0, 3.50), as cubic Bezier segments
# (control1, control2, endpoint).  The left half is the mirror image, so the
# figure is symmetric by construction and only one half is ever edited.

_HALF_START = (0.00, 7.66)

_HALF_SEGMENTS = [
    # skull, crown to temple
    ((0.21, 7.66), (0.38, 7.52), (0.39, 7.24)),
    # temple to cheek and jaw angle
    ((0.40, 7.02), (0.37, 6.82), (0.30, 6.68)),
    # jawline in to the neck
    ((0.26, 6.58), (0.21, 6.50), (0.19, 6.44)),
    # neck (short)
    ((0.19, 6.38), (0.20, 6.34), (0.22, 6.28)),
    # trapezius to acromion
    ((0.48, 6.22), (0.74, 6.16), (0.92, 5.98)),
    # deltoid
    ((1.02, 5.90), (1.06, 5.74), (1.07, 5.56)),
    # upper arm, outer, to elbow
    ((1.07, 5.26), (1.06, 5.02), (1.05, 4.78)),
    # forearm, outer, to wrist
    ((1.05, 4.47), (1.08, 4.17), (1.11, 3.90)),
    # hand, outer edge to fingertips
    ((1.19, 3.78), (1.18, 3.52), (1.09, 3.36)),
    # fingertips back to thumb side
    ((1.02, 3.32), (0.92, 3.38), (0.90, 3.54)),
    # hand inner to wrist
    ((0.89, 3.66), (0.88, 3.76), (0.87, 3.90)),
    # forearm, inner, to elbow
    ((0.85, 4.17), (0.85, 4.47), (0.85, 4.78)),
    # upper arm, inner, to armpit
    ((0.85, 5.10), (0.84, 5.37), (0.80, 5.58)),
    # armpit into the torso
    ((0.72, 5.65), (0.62, 5.66), (0.56, 5.58)),
    # ribs to waist
    ((0.52, 5.24), (0.45, 4.96), (0.44, 4.66)),
    # waist to hip
    ((0.44, 4.38), (0.57, 4.20), (0.66, 4.00)),
    # hip to outer thigh
    ((0.70, 3.76), (0.66, 3.36), (0.62, 2.98)),
    # thigh to knee
    ((0.59, 2.64), (0.54, 2.36), (0.51, 2.10)),
    # knee to calf
    ((0.50, 1.88), (0.52, 1.66), (0.49, 1.38)),
    # calf to ankle
    ((0.46, 1.02), (0.39, 0.55), (0.36, 0.26)),
    # ankle to toe
    ((0.36, 0.14), (0.42, 0.04), (0.50, 0.03)),
    # sole
    ((0.50, 0.00), (0.27, 0.00), (0.22, 0.04)),
    # inner ankle
    ((0.21, 0.13), (0.22, 0.21), (0.22, 0.33)),
    # inner shin to knee
    ((0.24, 0.90), (0.27, 1.58), (0.28, 2.10)),
    # inner thigh to crotch
    ((0.29, 2.80), (0.31, 3.28), (0.30, 3.54)),
    # crotch
    ((0.22, 3.62), (0.10, 3.62), (0.00, 3.50)),
]

#: Bounding box of the silhouette in body units (x_min, x_max, y_min, y_max).
BODY_EXTENT = (-1.25, 1.25, 0.0, 7.66)


def _mirror_segments(start, segments):
    """Return (start, segments) for the mirrored half, traversed in reverse.

    Reversing a cubic Bezier swaps its endpoints and its two control points;
    negating x reflects it across the midline.  Chaining the original half
    with the reversed mirror therefore closes the outline smoothly at the
    crown and the crotch, where the tangents are horizontal by construction.
    """
    pts = [start] + [seg[2] for seg in segments]
    out = []
    for i in range(len(segments) - 1, -1, -1):
        c1, c2, _end = segments[i]
        prev = pts[i]
        out.append(
            ((-c2[0], c2[1]), (-c1[0], c1[1]), (-prev[0], prev[1]))
        )
    mirrored_start = (-pts[-1][0], pts[-1][1])
    return mirrored_start, out


def body_path() -> MplPath:
    """The closed silhouette outline as a single matplotlib Path."""
    verts = [_HALF_START]
    codes = [MplPath.MOVETO]
    for c1, c2, end in _HALF_SEGMENTS:
        verts.extend([c1, c2, end])
        codes.extend([MplPath.CURVE4] * 3)
    _mstart, msegs = _mirror_segments(_HALF_START, _HALF_SEGMENTS)
    for c1, c2, end in msegs:
        verts.extend([c1, c2, end])
        codes.extend([MplPath.CURVE4] * 3)
    verts.append(_HALF_START)
    codes.append(MplPath.CLOSEPOLY)
    return MplPath(np.asarray(verts, dtype=float), codes)


# ---------------------------------------------------------------------------
# Domain anchors
# ---------------------------------------------------------------------------
# (x, y, weight): weight splits the total spot AREA between the anchors of a
# multi-site domain, so a two-anchor domain shows two circles whose combined
# area equals the single circle it would otherwise get.

DOMAIN_ANCHORS = {
    # NOTE ON SIDES: the figure faces the reader, so the subject's left is on
    # the reader's right.  The heart is drawn left-of-centre AS THE READER SEES
    # IT (the familiar "hand on heart" convention), which is the subject's
    # anatomical right.  Swap the x signs of cardiac and respiratory if
    # anatomical handedness matters more than the reading convention.
    "cardiac":          [(-0.18, 5.38, 1.00)],                     # heart
    "respiratory":      [(0.24, 5.56, 1.00)],                      # lung
    "gastrointestinal": [(0.00, 4.70, 1.00)],                      # stomach
    "urogenital":       [(0.00, 3.78, 1.00)],                      # pelvis
    "hunger_thirst":    [(0.00, 6.12, 1.00)],                      # throat
    "vestibular":       [(0.30, 7.00, 1.00)],                      # inner ear
    "pain":             [(0.00, 7.30, 0.65), (0.13, 6.62, 0.35)],  # head, jaw
    "somatosensory":    [(-1.04, 3.58, 0.35), (1.04, 3.58, 0.35),
                         (-0.25, 6.90, 0.30)],                     # hands, face
}

#: Domains drawn as whole-body channels rather than spots.
OUTLINE_DOMAIN = "thermoregulatory"
TINT_DOMAIN = "fatigue"

SPOT_DOMAINS = [d for d in INTERO_DOMAINS if d in DOMAIN_ANCHORS]

# ---------------------------------------------------------------------------
# Encoding scales (one shared scale across all eight classes)
# ---------------------------------------------------------------------------

#: Deviation (pp) mapped to the largest spot radius.  Circle AREA is linear in
#: |deviation|, so radius = R_MAX * sqrt(|dev| / DEV_REF_SPOT).
DEV_REF_SPOT = 7.0
R_MAX = 0.245

#: Reference deviation for the two whole-body channels.  Stated in the key:
#: outline width and body tint use their own reference because neither channel
#: is comparable to circle area.
DEV_REF_BODY = 3.0
OUTLINE_LW_BASE = 0.5
OUTLINE_LW_MAX = 1.5
TINT_ALPHA_MAX = 0.50

BODY_FILL = "#F7F7F7"
NEG_RING = "#B9BEC4"


def spot_radius(dev_pp: float, weight: float = 1.0) -> float:
    """Radius in body units for a deviation of `dev_pp`, area-proportional."""
    return R_MAX * np.sqrt(abs(dev_pp) / DEV_REF_SPOT) * np.sqrt(weight)


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw_body(
    ax,
    facecolor: str = BODY_FILL,
    edgecolor: str = INK_FAINT,
    linewidth: float = 0.5,
    linestyle: str = "solid",
    zorder: float = 1.0,
) -> PathPatch:
    """Draw the silhouette on `ax` and return the patch.

    The axes are left to the caller: set xlim/ylim from BODY_EXTENT (plus a
    margin) and an equal aspect, or the body will be sheared.
    """
    patch = PathPatch(
        body_path(), facecolor=facecolor, edgecolor=edgecolor,
        linewidth=linewidth, linestyle=linestyle, joinstyle="round",
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _clean_axes(ax, pad_x: float = 0.20, pad_y: float = 0.30):
    x0, x1, y0, y1 = BODY_EXTENT
    ax.set_xlim(x0 - pad_x, x1 + pad_x)
    ax.set_ylim(y0 - pad_y, y1 + pad_y)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_body_map(
    ax,
    deviations: dict,
    class_color: str | None = None,
    scale: float = 1.0,
    draw_negative: bool = True,
) -> None:
    """Draw one silhouette encoding one class's domain deviations.

    Parameters
    ----------
    ax
        Axes with an equal aspect; `_clean_axes` is applied here.
    deviations
        {domain: deviation in percentage points}; missing domains are 0.
    class_color
        If given, every positive spot is drawn in this colour (the row then
        reads as eight coloured bodies).  If None, each spot takes its
        DOMAIN_COLORS hue.
    scale
        Multiplies every spot radius; for size experiments only.  Keep at 1.0
        for anything that will be compared across panels.
    draw_negative
        Draw open grey rings for under-represented domains.
    """
    _clean_axes(ax)

    dev = {d: float(deviations.get(d, 0.0)) for d in INTERO_DOMAINS}

    # thermoregulatory -> outline stroke ("the skin")
    d_therm = dev[OUTLINE_DOMAIN]
    if d_therm > 0:
        frac = min(d_therm / DEV_REF_BODY, 1.0)
        lw = OUTLINE_LW_BASE + (OUTLINE_LW_MAX - OUTLINE_LW_BASE) * frac
        # a contour carries far more ink than a spot of the same magnitude, so
        # fade the stroke as well as thinning it, or a 1 pp thermoregulatory
        # deviation shouts louder than a 6 pp cardiac one
        base = class_color if class_color else DOMAIN_COLORS[OUTLINE_DOMAIN]
        ecol = to_rgba(base, 0.35 + 0.65 * frac)
        lstyle = "solid"
    else:
        lw = 0.45
        # in class-colour mode keep the contour in the class hue so every body
        # still reads as that class; the dash carries the sign
        ecol = class_color if class_color else "#CBCFD3"
        lstyle = (0, (3.4, 1.9))

    draw_body(ax, facecolor=BODY_FILL, edgecolor=ecol, linewidth=lw,
              linestyle=lstyle, zorder=1)

    # fatigue -> translucent body tint ("the whole body")
    d_fat = dev[TINT_DOMAIN]
    if d_fat > 0:
        alpha = TINT_ALPHA_MAX * min(d_fat / DEV_REF_BODY, 1.0)
        tcol = class_color if class_color else DOMAIN_COLORS[TINT_DOMAIN]
        draw_body(ax, facecolor=tcol, edgecolor="none", linewidth=0.0,
                  zorder=2)
        ax.patches[-1].set_alpha(alpha)

    # spot domains
    for domain in SPOT_DOMAINS:
        value = dev[domain]
        if abs(value) < 1e-9:
            continue
        positive = value > 0
        if not positive and not draw_negative:
            continue
        colour = (class_color if class_color else DOMAIN_COLORS[domain])
        for (x, y, w) in DOMAIN_ANCHORS[domain]:
            r = spot_radius(value, w) * scale
            if r < 0.012:
                continue
            if positive:
                ax.add_patch(Circle(
                    (x, y), r, facecolor=colour, edgecolor="white",
                    linewidth=0.25, alpha=0.92, zorder=4,
                ))
            else:
                ax.add_patch(Circle(
                    (x, y), r, facecolor="none", edgecolor=NEG_RING,
                    linewidth=0.35, zorder=3,
                ))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

ROW_W_MM = 180.0
ROW_H_MM = 62.0
_ROW_LABEL_BAND_MM = 8.0
_ROW_TOP_PAD_MM = 2.0


def body_map_row(
    deviations_by_class: dict,
    class_order: list,
    out_stem,
    class_color: bool = False,
    formats=("pdf", "png"),
) -> list:
    """A row of eight silhouettes, one per drug class, 180 mm wide.

    Axes are placed by hand in figure fractions so that every silhouette is at
    exactly the same scale and the equal-aspect requirement is met without
    letterboxing.
    """
    n = len(class_order)
    fig = plt.figure(figsize=(mm(ROW_W_MM), mm(ROW_H_MM)))

    x0, x1, y0, y1 = BODY_EXTENT
    span_x = (x1 - x0) + 2 * 0.20
    span_y = (y1 - y0) + 2 * 0.30
    body_band_mm = ROW_H_MM - _ROW_LABEL_BAND_MM - _ROW_TOP_PAD_MM
    mm_per_unit = body_band_mm / span_y
    ax_w_mm = span_x * mm_per_unit
    cell_w_mm = ROW_W_MM / n

    for i, cls in enumerate(class_order):
        left_mm = i * cell_w_mm + (cell_w_mm - ax_w_mm) / 2.0
        ax = fig.add_axes([
            left_mm / ROW_W_MM,
            _ROW_LABEL_BAND_MM / ROW_H_MM,
            ax_w_mm / ROW_W_MM,
            body_band_mm / ROW_H_MM,
        ])
        colour = DRUG_CLASS_COLORS[cls] if class_color else None
        draw_body_map(ax, deviations_by_class[cls], class_color=colour)

        fig.text(
            (i + 0.5) * cell_w_mm / ROW_W_MM,
            (_ROW_LABEL_BAND_MM - 3.4) / ROW_H_MM,
            cls, ha="center", va="baseline",
            fontsize=FONT_SIZE_TICK + 0.5, fontweight="bold", color=INK,
        )

    return save_manuscript_figure(fig, out_stem, formats=formats)


_KEY_LEFT = [
    ("pain", (0.00, 7.30), 7.45),
    ("somatosensory", (-0.25, 6.90), 6.25),
    ("cardiac", (-0.18, 5.38), 5.10),
    ("thermoregulatory", (-0.50, 2.60), 2.60),
    ("fatigue", (-0.30, 1.20), 1.10),
]

_KEY_RIGHT = [
    ("vestibular", (0.30, 7.00), 7.45),
    ("hunger_thirst", (0.00, 6.12), 6.35),
    ("respiratory", (0.24, 5.56), 5.35),
    ("gastrointestinal", (0.00, 4.70), 4.30),
    ("urogenital", (0.00, 3.78), 3.20),
]


def body_map_key(out_stem, formats=("pdf", "png")) -> list:
    """Anchor key: a labelled silhouette plus the size and sign scales."""
    fig_w, fig_h = 88.0, 100.0
    fig = plt.figure(figsize=(mm(fig_w), mm(fig_h)))

    # --- labelled body -----------------------------------------------------
    ax = fig.add_axes([0.0, 0.25, 1.0, 0.74])
    ax.set_xlim(-4.9, 4.9)
    ax.set_ylim(-0.35, 8.05)
    ax.set_aspect("equal")
    ax.axis("off")

    draw_body(ax, facecolor=BODY_FILL, edgecolor=DOMAIN_COLORS["thermoregulatory"],
              linewidth=1.0, zorder=1)
    tint = draw_body(ax, facecolor=DOMAIN_COLORS["fatigue"], edgecolor="none",
                     zorder=2)
    tint.set_alpha(0.22)

    for domain in SPOT_DOMAINS:
        for (x, y, w) in DOMAIN_ANCHORS[domain]:
            ax.add_patch(Circle(
                (x, y), spot_radius(3.0, w), facecolor=DOMAIN_COLORS[domain],
                edgecolor="white", linewidth=0.25, alpha=0.92, zorder=4,
            ))

    def _leader(anchor, label_y, side, text):
        ax_, ay = anchor
        tx = -1.55 if side == "left" else 1.55
        ha = "right" if side == "left" else "left"
        ax.plot([ax_, tx * 0.92], [ay, label_y], color=INK_FAINT,
                linewidth=0.4, zorder=3, solid_capstyle="round")
        ax.text(tx, label_y, text, fontsize=FONT_SIZE_TICK, color=INK,
                ha=ha, va="center")

    for domain, anchor, ly in _KEY_LEFT:
        note = ""
        if domain == "thermoregulatory":
            note = "\n(outline width)"
        elif domain == "fatigue":
            note = "\n(body tint)"
        elif domain == "somatosensory":
            note = "\n(hands + face)"
        elif domain == "pain":
            note = "\n(head + jaw)"
        _leader(anchor, ly, "left", DOMAIN_LABELS[domain] + note)
    for domain, anchor, ly in _KEY_RIGHT:
        _leader(anchor, ly, "right", DOMAIN_LABELS[domain])
    # second leader for the somatosensory hand anchors
    ax.plot([-1.04, -1.43], [3.58, 5.90], color=INK_FAINT, linewidth=0.4,
            zorder=3, solid_capstyle="round")

    # --- scales ------------------------------------------------------------
    # One axk unit == 1 mm on the page.
    axk = fig.add_axes([0.0, 0.01, 1.0, 24.0 / fig_h])
    axk.set_xlim(0, fig_w)
    axk.set_ylim(0, 24)
    axk.set_aspect("equal")
    axk.axis("off")

    unit = 8.98  # mm per body unit in the key body panel above

    axk.text(3.0, 21.5, "Deviation from corpus mean (percentage points)",
             fontsize=FONT_SIZE_TICK, color=INK, ha="left", va="center")

    # circle-area scale
    for i, pp in enumerate((1.0, 3.0, 6.0)):
        x = 6.0 + i * 8.5
        r = spot_radius(pp) * unit
        axk.add_patch(Circle((x, 12.5), r, facecolor=INK_LIGHT,
                             edgecolor="white", linewidth=0.25, alpha=0.92))
        axk.text(x, 12.5 - r - 1.2, f"{pp:.0f}", fontsize=FONT_SIZE_MIN,
                 color=INK, ha="center", va="top")
    axk.text(14.5, 4.0, "circle area, over-represented", fontsize=FONT_SIZE_MIN,
             color=INK_LIGHT, ha="center", va="center")

    xr = 35.0
    axk.add_patch(Circle((xr, 12.5), spot_radius(3.0) * unit, facecolor="none",
                         edgecolor=NEG_RING, linewidth=0.45))
    axk.text(xr, 4.0, "under-represented", fontsize=FONT_SIZE_MIN,
             color=INK_LIGHT, ha="center", va="center")

    # whole-body channels, own reference (3 pp)
    axk.text(50.0, 21.5, "Whole-body channels, 0 to 3 pp",
             fontsize=FONT_SIZE_MIN, color=INK_LIGHT, ha="left", va="center")
    for i, (lw, lab) in enumerate([(0.45, "0"), (1.0, "1.5"), (1.5, "3")]):
        xx = 50.0 + i * 7.0
        axk.plot([xx, xx + 5.0], [13.0, 13.0],
                 color=DOMAIN_COLORS["thermoregulatory"], linewidth=lw,
                 solid_capstyle="round")
        axk.text(xx + 2.5, 10.5, lab, fontsize=FONT_SIZE_MIN, color=INK,
                 ha="center", va="top")
    axk.text(59.0, 4.0, "outline width", fontsize=FONT_SIZE_MIN,
             color=INK_LIGHT, ha="center", va="center")

    for i, (a, lab) in enumerate([(0.0, "0"), (0.25, "1.5"), (0.50, "3")]):
        xx = 71.0 + i * 5.0
        axk.add_patch(plt.Rectangle((xx, 11.0), 4.2, 4.2,
                                    facecolor=DOMAIN_COLORS["fatigue"],
                                    edgecolor=INK_FAINT, linewidth=0.3,
                                    alpha=max(a, 0.001)))
        axk.text(xx + 2.1, 10.0, lab, fontsize=FONT_SIZE_MIN, color=INK,
                 ha="center", va="top")
    axk.text(78.5, 4.0, "body tint", fontsize=FONT_SIZE_MIN,
             color=INK_LIGHT, ha="center", va="center")

    return save_manuscript_figure(fig, out_stem, formats=formats)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def compute_deviations() -> pd.DataFrame:
    """Per-class deviation (pp) of each domain's sentence share from the mean.

    Replicates src.visualization.domain_overview_figures.load_report_domain_props
    rather than importing it: that module calls apply_figure_style() at import
    time, which would clobber the manuscript rcParams.

    Returns a DataFrame indexed by drug class (the eight analysed classes,
    "Other" excluded) with one column per domain, in percentage points.
    """
    sdf = apply_report_classes(pd.read_parquet(SENTENCES_PARQUET))  # report-level class; drops "Excluded"
    valid = sdf[sdf["topic"] != -1].copy()
    report_totals = valid.groupby("exp_id").size().rename("total")

    domain_sents = valid[valid["intero_domain"].isin(INTERO_DOMAINS)]
    counts = (
        domain_sents.groupby(["exp_id", "intero_domain"]).size()
        .unstack(fill_value=0)
    )
    for d in INTERO_DOMAINS:
        if d not in counts.columns:
            counts[d] = 0
    props = counts[INTERO_DOMAINS].div(report_totals, axis=0).fillna(0)

    meta = valid.drop_duplicates("exp_id")[["exp_id", "drug_class"]]
    rdf = meta.set_index("exp_id").join(props, how="inner").reset_index()
    rdf = rdf[rdf["drug_class"].isin(DRUG_CLASS_ORDER)]

    pooled = rdf[INTERO_DOMAINS].mean()
    dev = (rdf.groupby("drug_class")[INTERO_DOMAINS].mean() - pooled) * 100.0
    return dev.loc[DRUG_CLASS_ORDER]


def crosscheck_shared_csv(dev: pd.DataFrame) -> str:
    """Compare against figures/fig3_deviations_pp.csv if present."""
    if not SHARED_DEVIATIONS_CSV.exists():
        return f"  {SHARED_DEVIATIONS_CSV.name} not present; nothing to cross-check."
    other = pd.read_csv(SHARED_DEVIATIONS_CSV, index_col=0)
    other.columns = [c.strip() for c in other.columns]
    shared_rows = [r for r in dev.index if r in other.index]
    shared_cols = [c for c in dev.columns if c in other.columns]
    if not shared_rows or not shared_cols:
        return (f"  {SHARED_DEVIATIONS_CSV.name} present but no overlapping "
                f"rows/columns (rows {list(other.index)[:3]}..., "
                f"cols {list(other.columns)[:3]}...); NOT cross-checked.")
    a = dev.loc[shared_rows, shared_cols].round(2)
    b = other.loc[shared_rows, shared_cols].astype(float).round(2)
    diff = (a - b).abs()
    worst = diff.max().max()
    assert worst <= 0.01 + 1e-9, (
        f"deviation mismatch vs {SHARED_DEVIATIONS_CSV.name}: max abs "
        f"difference {worst:.4f} pp\n{diff}"
    )
    return (f"  Cross-checked {len(shared_rows)}x{len(shared_cols)} cells "
            f"against {SHARED_DEVIATIONS_CSV.name}: match to 2 dp "
            f"(max diff {worst:.4f} pp).")


# ---------------------------------------------------------------------------
# Debug helpers
# ---------------------------------------------------------------------------

def outline_check(out_stem, formats=("png",)) -> list:
    """Silhouette alone plus anchor dots, at three sizes, for eyeballing."""
    fig = plt.figure(figsize=(mm(150), mm(70)))
    heights_mm = [60, 40, 25, 20]
    x_mm = 6.0
    for h in heights_mm:
        x0, x1, y0, y1 = BODY_EXTENT
        span_x = (x1 - x0) + 0.4
        span_y = (y1 - y0) + 0.6
        w_mm = h * span_x / span_y
        ax = fig.add_axes([x_mm / 150.0, 6.0 / 70.0, w_mm / 150.0, h / 70.0])
        _clean_axes(ax)
        draw_body(ax, linewidth=0.5)
        for domain in SPOT_DOMAINS:
            for (x, y, w) in DOMAIN_ANCHORS[domain]:
                ax.add_patch(Circle((x, y), spot_radius(3.0, w),
                                    facecolor=DOMAIN_COLORS[domain],
                                    edgecolor="white", linewidth=0.25,
                                    alpha=0.92))
        x_mm += w_mm + 5.0
    return save_manuscript_figure(fig, out_stem, formats=formats)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug-outline", metavar="DIR", default=None,
                        help="also write an outline/anchor check sheet here")
    args = parser.parse_args(argv)

    apply_manuscript_style()

    print("Computing per-class domain deviations ...")
    dev = compute_deviations()
    print(dev.round(2).to_string())
    print(crosscheck_shared_csv(dev))

    dev_by_class = {cls: dev.loc[cls].to_dict() for cls in dev.index}

    written = []
    written += body_map_row(dev_by_class, DRUG_CLASS_ORDER,
                            DRAFTS_DIR / "fig3b_bodymap_current")
    written += body_map_row(dev_by_class, DRUG_CLASS_ORDER_AROUSAL,
                            DRAFTS_DIR / "fig3b_bodymap_arousal")
    written += body_map_row(dev_by_class, DRUG_CLASS_ORDER,
                            DRAFTS_DIR / "fig3b_bodymap_classcolour_current",
                            class_color=True, formats=("png", "pdf"))
    written += body_map_key(DRAFTS_DIR / "bodymap_key")

    if args.debug_outline:
        written += outline_check(Path(args.debug_outline) / "bodymap_outline_check")

    plt.close("all")
    for p in written:
        print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
