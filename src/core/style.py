"""
Canonical visual constants for every figure in this project.

This module is the SINGLE SOURCE OF TRUTH for the interoceptive-domain
taxonomy used by the classifier/topic track, its display order, labels and
colours, the drug-class display order and palette, and the matplotlib rc
settings shared by the mainline figure scripts.  Nothing else in the repo
should re-declare these values; import from here instead.

Companion source of truth:
    src/pipeline/pipeline_config.py  -- DRUG_CLASS_MAP (drug_key -> class),
                                        paths, model names, thresholds.

Values were taken from src/visualization/domain_overview_figures.py, which
was the de-facto canonical figure script before this module existed.

Two distinct domain orderings exist on purpose:
    INTERO_DOMAINS  physiological/reference order; use it when iterating the
                    taxonomy or naming output columns.
    DOMAIN_ORDER    display order (roughly descending corpus prevalence); use
                    it for axes, radars and heatmaps.

Two label sets exist on purpose (one full, one short), plus a line-broken
typographic variant of the full set:
    DOMAIN_LABELS          full names ("Gastrointestinal", "Fatigue and energy")
    DOMAIN_LABELS_SHORT    for crowded axes ("Fatigue/energy", "Hunger/thirst");
                           no abbreviations, so no legend has to define any
    DOMAIN_LABELS_WRAPPED  the full names with line breaks, for narrow spots
The fatigue domain is displayed as "Fatigue and energy"; its key stays
"fatigue".

NOT covered here (deliberately):
  * src/analysis/intero_decoding.py uses a finer 18-class drug taxonomy
    (psychedelics split by substance/chemotype); that stays local to it.
"""

from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Interoceptive domains (classifier/topic track: 10 domains)
# ---------------------------------------------------------------------------

#: Physiological / reference order.
INTERO_DOMAINS = [
    "cardiac", "respiratory", "gastrointestinal", "thermoregulatory",
    "vestibular", "pain", "fatigue", "hunger_thirst", "urogenital",
    "somatosensory",
]

#: Display order, roughly descending corpus prevalence.
DOMAIN_ORDER = [
    "gastrointestinal", "somatosensory", "pain", "cardiac",
    "respiratory", "thermoregulatory", "fatigue", "vestibular",
    "hunger_thirst", "urogenital",
]

#: Full domain names (sentence case, as in the text).
DOMAIN_LABELS = {
    "cardiac": "Cardiac",
    "respiratory": "Respiratory",
    "gastrointestinal": "Gastrointestinal",
    "thermoregulatory": "Thermoregulatory",
    "vestibular": "Vestibular",
    "pain": "Pain",
    "fatigue": "Fatigue and energy",
    "hunger_thirst": "Hunger and thirst",
    "urogenital": "Urogenital",
    "somatosensory": "Somatosensory",
}

#: Short names for crowded axes: the full names with "and" written as a
#: slash.  No abbreviations.
DOMAIN_LABELS_SHORT = {
    "gastrointestinal": "Gastrointestinal",
    "somatosensory": "Somatosensory",
    "pain": "Pain",
    "cardiac": "Cardiac",
    "respiratory": "Respiratory",
    "thermoregulatory": "Thermoregulatory",
    "fatigue": "Fatigue/energy",
    "vestibular": "Vestibular",
    "hunger_thirst": "Hunger/thirst",
    "urogenital": "Urogenital",
}

#: Full names with line breaks, for narrow labels (no abbreviations).
DOMAIN_LABELS_WRAPPED = {
    "gastrointestinal": "Gastro-\nintestinal",
    "somatosensory": "Somato-\nsensory",
    "pain": "Pain",
    "cardiac": "Cardiac",
    "respiratory": "Respiratory",
    "thermoregulatory": "Thermo-\nregulatory",
    "fatigue": "Fatigue and\nenergy",
    "vestibular": "Vestibular",
    "hunger_thirst": "Hunger and\nthirst",
    "urogenital": "Urogenital",
}

#: Domain identity palette.  Derived 2026-09-10 against
#: dataviz/scripts/validate_palette.js in light mode; the verbatim validator
#: output is in results/style/palette_report.txt.  In DOMAIN_ORDER the set
#: clears the lightness band, the chroma floor, the adjacent-pair CVD gate and
#: the normal-vision floor with all 45 pairs in play.  Hue families are the
#: earlier ones except for the three the validator rejected: the two greys
#: (fatigue, urogenital) now carry real chroma and hunger has been moved off
#: pain's hue.  Hue is never the only cue: every use is direct-labelled.
DOMAIN_COLORS = {
    "gastrointestinal": "#FF5146",   # red / salmon
    "somatosensory": "#0094EA",      # blue
    "pain": "#D59800",               # amber / gold
    "cardiac": "#941D4A",            # deep crimson
    "respiratory": "#008D7F",        # teal
    "thermoregulatory": "#BD6EDB",   # purple
    "fatigue": "#3C4AC4",            # slate blue-violet (was a true grey)
    "vestibular": "#35BC60",         # green
    "hunger_thirst": "#A7673D",      # clay orange (moved off pain's gold)
    "urogenital": "#505900",         # dark olive (was a true grey)
}

# ---------------------------------------------------------------------------
# Drug classes
# ---------------------------------------------------------------------------

#: Display order of the eight substantive classes ("Other" excluded).
DRUG_CLASS_ORDER = [
    "Psychedelic", "Dissociative", "Empathogen", "Stimulant",
    "Cannabinoid", "Opioid", "Depressant", "Deliriant",
]

#: Same order with the catch-all class appended, for figures that plot it.
DRUG_CLASS_ORDER_ALL = DRUG_CLASS_ORDER + ["Other"]

#: Arousal-gradient order, most stimulating to most sedating. Display only;
#: no analysis depends on class order.
DRUG_CLASS_ORDER_AROUSAL = [
    "Stimulant", "Empathogen", "Psychedelic", "Dissociative",
    "Cannabinoid", "Deliriant", "Depressant", "Opioid",
]

#: The order manuscript figures use. DRUG_CLASS_ORDER
#: stays the reference order for column naming and the results-figure scripts.
DRUG_CLASS_DISPLAY_ORDER = DRUG_CLASS_ORDER_AROUSAL

#: Class identity palette; keys are the classes of DRUG_CLASS_MAP.
#: Derived 2026-09-10 against dataviz/scripts/validate_palette.js in light mode
#: (see results/style/palette_report.txt).  The eight substantive classes clear
#: the lightness band, the chroma floor and the normal-vision floor with all 36
#: pairs in play, and the adjacent-pair CVD gate in *both* display orders.
#: "Other" is the residual grey and is exempt from the chroma floor.
DRUG_CLASS_COLORS = {
    "Psychedelic": "#7B50E0",     # violet
    "Dissociative": "#00A9AB",    # teal
    "Empathogen": "#E36D42",      # coral
    "Stimulant": "#C21844",       # crimson
    "Cannabinoid": "#00AE30",     # green
    "Opioid": "#793E00",          # brown
    "Depressant": "#0050A3",      # deep blue
    "Deliriant": "#F84DBF",       # magenta
    "Other": "#727272",           # grey (residual; no chroma by design)
}

#: The two approved class display orders, by name, for scripts that offer both.
#: Display only: no analysis depends on class order, and both orders pass the
#: adjacent-pair colour checks on DRUG_CLASS_COLORS.
CLASS_ORDER_VARIANTS = {
    "current": DRUG_CLASS_ORDER,
    "arousal": DRUG_CLASS_ORDER_AROUSAL,
}

# ---------------------------------------------------------------------------
# Report groupings (Erowid `categories` values)
# ---------------------------------------------------------------------------

DIFFICULTY_CATS = {
    "Difficult": [
        "Difficult Experiences", "Bad Trips",
        "Train Wrecks & Trip Disasters", "Health Problems", "Overdose",
    ],
    "Positive": [
        "Glowing Experiences", "Mystical Experiences", "Health Benefits",
    ],
}

SOCIAL_CATS = {
    "Alone": ["Alone"],
    "Small Group": ["Small Group (2-9)"],
    "Large/Public": [
        "Large Group (10+)", "Festival / Lg. Crowd", "Rave / Dance Event",
        "Club / Bar", "Large Party", "Group Ceremony",
    ],
}

#: Difficult vs positive.  Two far-apart hues, deliberately not red/green
#: (Nature's accessibility guidance rules that pairing out): oxblood vs teal.
DIFF_COLORS = {"Difficult": "#971A1D", "Positive": "#1EA2A8"}

#: Social setting is ORDINAL (alone -> small group -> large/public), so it takes
#: one hue in three lightness steps, light to dark, not three unrelated hues.
SOCIAL_COLORS = {
    "Alone": "#8AA7F8",
    "Small Group": "#5C7AD3",
    "Large/Public": "#3750A5",
}

GENDER_COLORS = {
    "Male": "#4C72B0",
    "Female": "#DD8452",
    "Not Specified": "#999999",
}

#: Minimum group size for reporting a per-class contrast.
MIN_N = 30

# ---------------------------------------------------------------------------
# Continuous colormaps (magnitude and polarity, never identity)
# ---------------------------------------------------------------------------
# Both were built in OKLCH so lightness carries the information: one warm hue
# for magnitude, two hues around a neutral grey for sign.  No rainbow anywhere.

#: Stops of SEQUENTIAL_CMAP, light to dark; OKLCH hue held at ~52 deg and OKLab
#: L stepped 0.975 -> 0.375 in nine equal steps (strictly monotonic).
SEQUENTIAL_STOPS = [
    "#FEF5EF", "#FCD5BE", "#FAB489", "#E99866", "#D67D42",
    "#C0631D", "#A15216", "#824110", "#65310A",
]

#: Stops of DIVERGING_CMAP, negative to positive: one blue arm (OKLCH hue 250)
#: and one red arm (hue 27) around a neutral grey midpoint, with the two arms
#: stepped to matched lightness so neither side looks heavier.
DIVERGING_STOPS = [
    "#0D4A7D", "#2371B7", "#699BD0", "#A7C6E7",
    "#F0EFEC",
    "#E5B5AE", "#CB8077", "#AE4A42", "#861213",
]

#: One warm ramp for every "how much" quantity: rates, proportions, and the
#: row-normalized confusion matrix.
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "intero_warm", SEQUENTIAL_STOPS, N=256
)

#: One diverging ramp for every signed quantity: deviations from the corpus
#: mean and Cohen's d.  Always used with a symmetric vmin/vmax about zero.
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "intero_bwr", DIVERGING_STOPS, N=256
)

# ---------------------------------------------------------------------------
# Categorical palette for topic-level figures (20 maximally distinct hues)
# ---------------------------------------------------------------------------

TOPIC_PALETTE_20 = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
    "#469990", "#dcbeff", "#9A6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9",
]

# ---------------------------------------------------------------------------
# Shared matplotlib settings
# ---------------------------------------------------------------------------

#: matplotlib style sheet used by every figure script.
MPL_STYLE = "seaborn-v0_8-whitegrid"

#: rcParams shared by the mainline figure scripts.
FIGURE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
}


def apply_figure_style(**overrides) -> None:
    """Apply MPL_STYLE + FIGURE_RC (plus any rcParams overrides)."""
    import matplotlib.pyplot as plt

    plt.style.use(MPL_STYLE)
    plt.rcParams.update(FIGURE_RC)
    if overrides:
        plt.rcParams.update(overrides)


# ---------------------------------------------------------------------------
# Manuscript figures (Nature Portfolio specification)
# ---------------------------------------------------------------------------
# Source of the numbers: the Nature Portfolio figure guidelines (verified
# 2026-09-10). Design width 180 mm double / 88 mm single, height <= 170 mm,
# text 5-7 pt Arial/Helvetica, panel labels 8 pt bold lowercase, vector PDF
# with editable text. Used by src/visualization/manuscript/*.py only; the
# older results-figure scripts keep apply_figure_style().

#: Column widths and height cap in millimetres.
DOUBLE_COLUMN_MM = 180.0
SINGLE_COLUMN_MM = 88.0
MAX_HEIGHT_MM = 170.0

#: Text sizes in points.
FONT_SIZE_LABEL = 7      # axis titles, direct labels
FONT_SIZE_TICK = 6       # tick labels, legends, annotations
FONT_SIZE_MIN = 5        # only inside small tiles
FONT_SIZE_PANEL = 8      # panel letters, bold lowercase

#: Ink colours for text and axes; never a series colour.
INK = "#222222"
INK_LIGHT = "#666666"
INK_FAINT = "#BBBBBB"

MANUSCRIPT_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": FONT_SIZE_LABEL,
    "axes.titlesize": FONT_SIZE_LABEL,
    "axes.labelsize": FONT_SIZE_LABEL,
    "xtick.labelsize": FONT_SIZE_TICK,
    "ytick.labelsize": FONT_SIZE_TICK,
    "legend.fontsize": FONT_SIZE_TICK,
    "legend.title_fontsize": FONT_SIZE_TICK,
    "legend.frameon": False,
    "axes.linewidth": 0.5,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,      # points, about 1.2 mm
    "patch.linewidth": 0.0,
    "errorbar.capsize": 0,
    "text.color": INK,
    "pdf.fonttype": 42,           # TrueType, text stays editable
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    # Statistical symbols (P, q, d, n) are set as mathtext, e.g. "$P$", so
    # they come out in Arial italic like the rest of the text.
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.default": "it",
    "figure.dpi": 100,
    "savefig.dpi": 300,
}


def mm(value_mm: float) -> float:
    """Millimetres to inches, for figsize."""
    return value_mm / 25.4


def apply_manuscript_style(**overrides) -> None:
    """Reset matplotlib to the Nature manuscript settings (no seaborn style)."""
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update(MANUSCRIPT_RC)
    if overrides:
        plt.rcParams.update(overrides)


def panel_label(ax, letter: str, dx_mm: float = -6.0, dy_mm: float = 2.0) -> None:
    """Place a bold lowercase panel letter outside the axes at top-left.

    dx_mm / dy_mm offset the letter from the axes corner in millimetres so the
    letter sits in the gutter, not over the plot.
    """
    import matplotlib.transforms as mtransforms

    fig = ax.figure
    offset = mtransforms.ScaledTranslation(
        dx_mm / 25.4, dy_mm / 25.4, fig.dpi_scale_trans
    )
    ax.text(
        0.0, 1.0, letter.lower(), transform=ax.transAxes + offset,
        fontsize=FONT_SIZE_PANEL, fontweight="bold", va="bottom", ha="left",
        color=INK,
    )


def save_manuscript_figure(fig, path_stem, formats=("pdf", "png"), dpi: int = 300) -> list:
    """Save a figure as vector PDF plus a PNG preview; returns the paths written."""
    from pathlib import Path

    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        out = path_stem.with_suffix(f".{fmt}")
        fig.savefig(out, format=fmt, dpi=dpi, bbox_inches="tight",
                    facecolor="white", pad_inches=0.02)
        written.append(out)
    return written
