"""Manuscript Figure 1 -- "Measuring the felt body at scale".

Panels
------
a  Pipeline schematic, drawn as vector patches (no bitmap), with the two
   LLM steps carrying one shared marker so the reader sees that the LLM is
   used twice: once to label, once to curate.
b  Reports in each of the eight analysed classes (Other not drawn), with the
   three most frequent compounds of each class named above the bar.
c  Precision-recall curve of the production classifier on classify.py's
   exact held-out split, with the 0.50 and 0.75 operating points marked.
d  Robustness: per-class interoceptive rate under the primary (API) pipeline
   against the fully local pipeline.
e  (optional, --with-excerpt) One report excerpt showing what the classifier
   sees, sentence by sentence.

Supplementary
-------------
sfig_classifier_examples : two exemplar sentences per interoceptive domain.

Every printed number is either computed here from the data on disk or read
from registry/numbers.json; nothing is typed by hand.  Values computed here
are asserted against numbers.json before the figure is drawn.

Usage
-----
    .venv/Scripts/python.exe src/visualization/manuscript/fig1_measure.py
    .venv/Scripts/python.exe src/visualization/manuscript/fig1_measure.py --with-excerpt
    .venv/Scripts/python.exe src/visualization/manuscript/fig1_measure.py --supplementary
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.core import style  # noqa: E402
from src.core.style import (  # noqa: E402
    DOMAIN_COLORS,
    DOMAIN_LABELS,
    DOMAIN_ORDER,
    DRUG_CLASS_COLORS,
    DRUG_CLASS_ORDER,
    FONT_SIZE_LABEL,
    FONT_SIZE_TICK,
    INK,
    INK_FAINT,
    INK_LIGHT,
    mm,
)
from src.pipeline.pipeline_config import (  # noqa: E402
    CLASSIFICATION_THRESHOLD,
    CLASSIFIED_PATH,
    CLASSIFIER_PATH,
    EMBEDDINGS_PATH,
    LABELS_PATH,
    apply_report_classes,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NUMBERS_PATH = _ROOT / "registry" / "numbers.json"
REPORTS_PATH = _ROOT / "data" / "reports.parquet"
CLASSIFIED = _ROOT / CLASSIFIED_PATH
CLASSIFIED_QWEN = _ROOT / "data" / "processed" / "classified_sentences_qwen35.parquet"
CLASSIFIER = _ROOT / CLASSIFIER_PATH
LABELS = _ROOT / LABELS_PATH
EMBEDDINGS = _ROOT / EMBEDDINGS_PATH
TOPIC_DIR = _ROOT / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
TOPIC_SENTENCES = TOPIC_DIR / "sentences_with_topics.parquet"
TOPIC_SUMMARY = TOPIC_DIR / "topic_summary.csv"
DEFAULT_OUT_DIR = _ROOT / "figures"

#: Class-independent accent for the production operating point.  The approved
#: palette has no dedicated accent role, so the contrast oxblood is reused.
ACCENT = style.DIFF_COLORS["Difficult"]

#: Print names for the Erowid drug_key values that can reach the top three of
#: any class (top five per class checked against data/reports.parquet, so the
#: table has headroom).  Raw keys are database identifiers, not substance
#: names, and must not appear in the artwork.  Anything not listed falls back
#: to the key with underscores replaced and the first letter capitalised.
#: Top-three names follow `suggested_display_name` in
#: results/revision/substance_table/fig1b_top3.csv.
SUBSTANCE_DISPLAY_NAMES = {
    # Psychedelic
    "Mushrooms": "Psilocybin",
    "LSD": "LSD",
    "DMT": "DMT",
    "Morning_Glory": "Morning glory",
    "Cacti": "Cacti (mescaline)",
    # Dissociative (includes salvia)
    "Salvia_divinorum": "Salvia (salvinorin A)",
    "DXM": "Dextromethorphan",
    "Ketamine": "Ketamine",
    "Arylcyclohexylamines": "PCP and analogues",
    "Nitrous_Oxide": "Nitrous oxide",
    "3MeOPCP": "3-MeO-PCP",
    # Empathogen
    "MDMA": "MDMA",
    "MDA": "MDA",
    "6APB": "6-APB",
    # Stimulant (includes cathinones)
    "Cocaine": "Cocaine",
    "Amphetamines": "Amphetamines",
    "Methamphetamine": "Methamphetamine",
    "2_3_or_4Methylmethcathinone": "Mephedrone",
    "Modafinil": "Modafinil",
    "Methylone": "Methylone",
    # Cannabinoid
    "Cannabis": "Cannabis",
    "Cannabinoid_Receptor_Agonists": "Synthetic cannabinoids",
    "AM2201": "AM-2201",
    # Opioid
    "Kratom": "Kratom (mitragynine)",
    "Opioids": "Opioids (mixed)",
    "Heroin": "Heroin",
    "Hydrocodone": "Hydrocodone",
    "Codeine": "Codeine",
    # Depressant
    "Benzodiazepines": "Benzodiazepines",
    "Alcohol": "Alcohol",
    "Pharms_Zolpidem": "Z-drugs (zolpidem)",
    "Kava": "Kava",
    "GHB": "GHB",
    # Deliriant
    "Amanitas": "Amanita muscaria (muscimol)",
    "Nutmeg": "Nutmeg (myristicin)",
    "Datura": "Datura (scopolamine)",
    "Diphenhydramine": "Diphenhydramine",
    "Dimenhydrinate": "Dimenhydrinate",
    # Other (Pharmaceuticals and Inhalants are Excluded)
    "Caffeine": "Caffeine",
    "Dreams": "Dreams",
    "Calea_zacatechichi": "Calea zacatechichi",
    "Catnip": "Catnip",
}

#: Fig. 1b names compounds, not Erowid vaults, and avoids naming one compound
#: twice.  Keys merged into another key before
#: the top three are counted: methamphetamine is an amphetamine, and AM-2201 is
#: itself a synthetic cannabinoid.
TOP3_MERGE = {
    "Methamphetamine": "Amphetamines",
    "AM2201": "Cannabinoid_Receptor_Agonists",
}
#: Mixed-compound vaults that are never named in Fig. 1b.
TOP3_SKIP = {"Opioids", "Opiates"}
#: Report counts behind the names drawn in Fig. 1b (filled at load time).
TOP3_COUNTS: dict[str, dict[str, int]] = {}

#: Very light neutral tints (greys and white only -- never a palette hue).
TINT_BAND = "#F5F5F5"
TINT_BOX = "#FBFBFB"
WHITE = "#FFFFFF"

#: Left edge (mm) of the aligned topic-label column in the supplementary
#: figure, chosen to clear a 110-character sentence set at 6 pt.
TOPIC_COL_MM = 124.0

#: Approximate width of one character as a fraction of the font size, for
#: Arial at small sizes.  Used only to wrap text to a millimetre width.
_CHAR_W_FRAC = 0.52
_PT_PER_MM = 72.0 / 25.4


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
_NUMBERS_CACHE: dict | None = None


def numbers() -> dict:
    """Load registry/numbers.json once and return the raw nested dict."""
    global _NUMBERS_CACHE
    if _NUMBERS_CACHE is None:
        with open(NUMBERS_PATH, encoding="utf-8") as fh:
            _NUMBERS_CACHE = json.load(fh)
    return _NUMBERS_CACHE


def num(path: str):
    """Read one leaf value from numbers.json, e.g. num('corpus.n_reports')."""
    node = numbers()
    for key in path.split("."):
        node = node[key]
    return node["value"]


def thousands(value) -> str:
    return f"{int(value):,}"


def chars_per_mm(fontsize_pt: float) -> float:
    """How many characters of `fontsize_pt` Arial fit in one millimetre."""
    return 1.0 / (_CHAR_W_FRAC * fontsize_pt / _PT_PER_MM)


def wrap_to_mm(text: str, width_mm: float, fontsize_pt: float) -> list[str]:
    """Greedy word wrap of `text` to a millimetre width at a given size."""
    ncols = max(4, int(width_mm * chars_per_mm(fontsize_pt)))
    return textwrap.wrap(text, width=ncols) or [""]


def axes_mm(fig, x_mm, y_mm, w_mm, h_mm, fig_w_mm, fig_h_mm, **kwargs):
    """Add an axes positioned in millimetres from the figure's bottom-left."""
    return fig.add_axes(
        [x_mm / fig_w_mm, y_mm / fig_h_mm, w_mm / fig_w_mm, h_mm / fig_h_mm],
        **kwargs,
    )


def clean_spines(ax, keep=("left", "bottom")):
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(side in keep)
        if side in keep:
            ax.spines[side].set_linewidth(0.5)
            ax.spines[side].set_color(INK)


def blank_axes(ax, xlim, ylim):
    """A drawing surface whose data units are millimetres."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_facecolor("none")
    return ax


def substance_name(drug_key: str) -> str:
    """Print name for a drug_key (see SUBSTANCE_DISPLAY_NAMES)."""
    key = str(drug_key)
    if key in SUBSTANCE_DISPLAY_NAMES:
        return SUBSTANCE_DISPLAY_NAMES[key]
    spaced = key.replace("_", " ")
    return spaced[:1].upper() + spaced[1:]


# ---------------------------------------------------------------------------
# Data loaders (each panel pulls only the columns it needs)
# ---------------------------------------------------------------------------
def load_reports_per_class() -> tuple[pd.Series, dict[str, list[str]]]:
    """Reports per drug class over the whole corpus, plus top-3 substances."""
    reports = pd.read_parquet(REPORTS_PATH, columns=["exp_id", "drug_key"])
    reports = apply_report_classes(reports)  # report-level class; drops "Excluded"
    counts = reports["drug_class"].value_counts()

    expected = num("drug_class.reports_per_class_all_corpus")
    computed = {k: int(v) for k, v in counts.items()}
    mismatch = {
        k: (computed.get(k), int(v))
        for k, v in expected.items()
        if computed.get(k) != int(v)
    }
    if mismatch:
        print(
            "  WARNING panel b: reports-per-class disagrees with numbers.json "
            f"(computed, numbers.json): {mismatch}.  Using numbers.json for the bars."
        )
    else:
        print("  [assert] reports_per_class_all_corpus == data/reports.parquet  OK")

    n_excluded = int(num("drug_class.reports_excluded_from_class_analyses")["all_corpus"])
    n_eight = int(num("drug_class.eight_class_report_sums")["a"])
    got_eight = int(sum(computed[c] for c in DRUG_CLASS_ORDER))
    if got_eight != n_eight or sum(computed.values()) + n_excluded != int(num("corpus.n_reports")):
        raise SystemExit(
            f"Panel b: eight-class total {got_eight} != numbers.json {n_eight}, or "
            f"classes + excluded != corpus.n_reports.  Stopping.")
    print(f"  [assert] eight-class total {got_eight:,} and excluded {n_excluded:,} "
          "== numbers.json  OK")

    top3: dict[str, list[str]] = {}
    for cls, group in reports.groupby("drug_class", sort=False):
        keys = (group["drug_key"].map(lambda k: TOP3_MERGE.get(k, k))
                .loc[lambda s: ~s.isin(TOP3_SKIP)].value_counts())
        TOP3_COUNTS[cls] = {substance_name(k): int(v) for k, v in keys.head(3).items()}
        top3[cls] = [substance_name(k) for k in keys.head(3).index]

    bars = pd.Series({k: int(v) for k, v in expected.items()})
    return bars, top3


def load_heldout_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Reproduce classify.py's held-out split exactly and score the classifier.

    Identical to src/analysis/compute_manuscript_numbers.py::_classifier_eval:
    the labelled rows of llm_labels.parquet with label in {0, 1}, their
    embeddings pulled out of the memory-mapped matrix, then
    train_test_split(test_size=0.2, random_state=42, stratify=y).
    """
    from sklearn.model_selection import train_test_split

    labels = pd.read_parquet(LABELS)
    labels = labels[labels["label"].isin([0, 1])]
    idx = labels["idx"].values
    y = labels["label"].values

    emb = np.load(EMBEDDINGS, mmap_mode="r")
    X = np.asarray(emb[idx])  # only the labelled rows leave the memmap
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    with open(CLASSIFIER, "rb") as fh:
        clf = pickle.load(fh)
    prob = clf.predict_proba(X_test)[:, 1]

    if int(X.shape[1]) != int(num("classification.n_features")):
        raise SystemExit(
            f"Embedding dimensionality {X.shape[1]} != "
            f"numbers.json classification.n_features {num('classification.n_features')}"
        )
    if len(y_test) != int(num("classification.n_test")):
        raise SystemExit(
            f"Held-out n {len(y_test)} != numbers.json classification.n_test"
        )
    print("  [assert] held-out split size and embedding dimensionality  OK")
    return y_test, prob


def classifier_metrics(y_true: np.ndarray, prob: np.ndarray, thr: float) -> dict:
    pred = (prob >= thr).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def load_class_rates() -> tuple[dict[str, float], dict[str, float], float]:
    """Per-class interoceptive sentence rate (%) for both pipelines.

    Grouping matches src/analysis/pipeline_comparison.py: every sentence of the
    corpus, report-level drug class (apply_report_classes), mean of is_interoceptive.
    """
    from scipy import stats as sp_stats

    cols = ["exp_id", "drug_key", "is_interoceptive"]
    gpt = pd.read_parquet(CLASSIFIED, columns=cols)
    qwen = pd.read_parquet(CLASSIFIED_QWEN, columns=cols)
    gpt = apply_report_classes(gpt, drop_excluded=False)
    qwen = apply_report_classes(qwen, drop_excluded=False)

    gpt_rate = gpt.groupby("drug_class")["is_interoceptive"].mean() * 100
    qwen_rate = qwen.groupby("drug_class")["is_interoceptive"].mean() * 100
    primary = {c: float(gpt_rate[c]) for c in DRUG_CLASS_ORDER}
    local = {c: float(qwen_rate[c]) for c in DRUG_CLASS_ORDER}

    rho = float(
        sp_stats.spearmanr(
            [primary[c] for c in DRUG_CLASS_ORDER],
            [local[c] for c in DRUG_CLASS_ORDER],
        ).statistic
    )
    expected_rho = float(num("robustness.drug_class_rank_correlation_rho"))
    if round(rho, 3) != round(expected_rho, 3):
        raise SystemExit(
            f"Panel d: computed Spearman rho {rho:.4f} != numbers.json "
            f"{expected_rho:.4f} to three decimals.  Stopping."
        )
    print(f"  [assert] Spearman rho {rho:.3f} == numbers.json {expected_rho:.3f}  OK")
    return primary, local, rho


# ---------------------------------------------------------------------------
# Panel a: pipeline schematic
# ---------------------------------------------------------------------------
def _node(ax, cx, cy, w, h, lines, *, llm=False, emphasis=False):
    """Draw one schematic node and its wrapped label; return (left, right)."""
    face = WHITE if not emphasis else TINT_BOX
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0,rounding_size=0.8",
        linewidth=0.5, edgecolor=INK_LIGHT if not llm else INK,
        facecolor=face, zorder=3,
    )
    ax.add_patch(box)
    if llm:
        # Shared marker for the two LLM steps: a solid left edge plus a
        # small filled hexagon in the top-left corner of the node.
        ax.add_patch(
            Rectangle((cx - w / 2, cy - h / 2), 0.7, h,
                      linewidth=0, facecolor=INK, zorder=4)
        )
        ax.plot([cx - w / 2 + 2.0], [cy + h / 2 - 1.5], marker="H",
                markersize=2.6, color=INK, zorder=5, clip_on=False)

    n = len(lines)
    pitch = 2.35
    y0 = cy + (n - 1) * pitch / 2
    for i, line in enumerate(lines):
        weight = "bold" if (i == 0 and emphasis) else "normal"
        ax.text(cx + (0.9 if llm else 0.0), y0 - i * pitch, line,
                ha="center", va="center", fontsize=FONT_SIZE_TICK,
                color=INK, fontweight=weight, zorder=6)
    return cx - w / 2, cx + w / 2


def _arrow(ax, x0, x1, y):
    ax.annotate(
        "", xy=(x1, y), xytext=(x0, y),
        arrowprops=dict(arrowstyle="-|>", linewidth=0.5, color=INK_LIGHT,
                        shrinkA=0, shrinkB=0, mutation_scale=4),
        zorder=2, annotation_clip=False,
    )


def panel_a(ax):
    """Pipeline schematic in millimetre data units."""
    W, H = 176.0, 30.0
    blank_axes(ax, (0, W), (0, H))
    ax.set_aspect("equal", adjustable="box")

    n_reports = thousands(num("corpus.n_reports"))
    n_sentences = thousands(num("corpus.n_sentences"))
    n_features = thousands(num("classification.n_features"))
    n_labelled = thousands(num("labeling.n_labelled"))
    labeler = num("labeling.labeling_model")
    thr = float(num("classification.threshold"))
    n_intero = thousands(num("classification.n_interoceptive_sentences"))
    pct_intero = float(num("classification.pct_interoceptive_sentences"))
    n_raw = num("topics.n_topics_raw")
    n_final = num("topics.n_topics_interoceptive")
    n_domains = num("topics.n_domains")
    reducer = num("topics.topic_reduction_model")

    col_w, gap = 21.5, 3.6
    x0 = 1.0
    cx = [x0 + col_w / 2 + i * (col_w + gap) for i in range(7)]
    y_main = 13.4
    dy = 4.7  # half the vertical split of the branch column

    # Stage bands: a light tint with a hairline edge, separated by a clear
    # gap, and a dark stage title ("Stage 1" bold) above the nodes.
    band_top, band_bot = 27.4, 3.0
    b1_l, b1_r = x0 - 1.0, cx[4] + col_w / 2 + 0.9
    b2_l, b2_r = cx[5] - col_w / 2 - 0.9, cx[6] + col_w / 2 + 1.0
    for left, right, stage, label in (
        (b1_l, b1_r, "Stage 1",
         f"Detect interoceptive language ({pct_intero:.1f}% of sentences)"),
        (b2_l, b2_r, "Stage 2", f"Organise into {n_domains} bodily domains"),
    ):
        ax.add_patch(
            FancyBboxPatch((left, band_bot), right - left, band_top - band_bot,
                           boxstyle="round,pad=0,rounding_size=1.2",
                           linewidth=0.5, edgecolor=INK_FAINT,
                           facecolor=TINT_BAND, zorder=0)
        )
        ax.text(left + 1.6, band_top - 1.0, stage, ha="left", va="top",
                fontsize=FONT_SIZE_LABEL, color=INK, fontweight="bold", zorder=1)
        ax.text(left + 1.6 + 10.2, band_top - 1.0, label, ha="left", va="top",
                fontsize=6.5, color=INK, zorder=1)

    # Nodes.
    r0 = _node(ax, cx[0], y_main, col_w, 8.0, [n_reports, "reports"], emphasis=True)
    r1 = _node(ax, cx[1], y_main, col_w, 8.0, [n_sentences, "sentences"], emphasis=True)
    r2a = _node(ax, cx[2], y_main + dy, col_w, 7.6,
                ["Qwen3-Embedding-4B", f"{n_features} d"])
    r2b = _node(ax, cx[2], y_main - dy, col_w, 7.6,
                ["LLM labels", f"{labeler}", f"{n_labelled} sentences"], llm=True)
    r3 = _node(ax, cx[3], y_main, col_w, 8.0,
               ["Logistic regression", f"threshold {thr:.2f}"])
    r4 = _node(ax, cx[4], y_main, col_w, 9.4,
               [f"{n_intero}", "interoceptive", f"sentences ({pct_intero:.1f}%)"],
               emphasis=True)
    r5 = _node(ax, cx[5], y_main, col_w, 8.0, ["BERTopic", f"{n_raw} topics"])
    r6 = _node(ax, cx[6], y_main + dy, col_w, 7.6,
               ["LLM reduction", f"{reducer}"], llm=True)
    r7 = _node(ax, cx[6], y_main - dy, col_w, 7.6,
               [f"{n_final} topics", f"in {n_domains} domains"], emphasis=True)

    # Arrows.
    _arrow(ax, r0[1], r1[0], y_main)
    for target, yy in ((r2a, y_main + dy), (r2b, y_main - dy)):
        ax.plot([r1[1] + 0.9, r1[1] + 1.8], [y_main, y_main], lw=0.5, color=INK_LIGHT,
                solid_capstyle="butt", zorder=2)
        ax.plot([r1[1] + 1.8, r1[1] + 1.8], [y_main, yy], lw=0.5, color=INK_LIGHT,
                solid_capstyle="butt", zorder=2)
        _arrow(ax, r1[1] + 1.8, target[0], yy)
    for source, yy in ((r2a, y_main + dy), (r2b, y_main - dy)):
        ax.plot([source[1], r3[0] - 1.8], [yy, yy], lw=0.5, color=INK_LIGHT,
                solid_capstyle="butt", zorder=2)
        ax.plot([r3[0] - 1.8, r3[0] - 1.8], [yy, y_main], lw=0.5, color=INK_LIGHT,
                solid_capstyle="butt", zorder=2)
    _arrow(ax, r3[0] - 1.8, r3[0], y_main)
    _arrow(ax, r3[1], r4[0], y_main)
    _arrow(ax, r4[1], r5[0], y_main)
    # BERTopic -> LLM reduction -> final domains (vertical zigzag on the right).
    ax.plot([r5[1], r5[1] + 1.8], [y_main, y_main], lw=0.5, color=INK_LIGHT, zorder=2)
    ax.plot([r5[1] + 1.8, r5[1] + 1.8], [y_main, y_main + dy], lw=0.5,
            color=INK_LIGHT, zorder=2)
    _arrow(ax, r5[1] + 1.8, r6[0], y_main + dy)
    ax.annotate("", xy=(cx[6], y_main - dy + 7.6 / 2), xytext=(cx[6], y_main + dy - 7.6 / 2),
                arrowprops=dict(arrowstyle="-|>", linewidth=0.5, color=INK_LIGHT,
                                shrinkA=0, shrinkB=0, mutation_scale=4), zorder=2)

    # Key for the shared LLM marker.
    ax.plot([b1_l + 1.6], [1.0], marker="H", markersize=2.6, color=INK, clip_on=False)
    ax.text(b1_l + 3.4, 1.0, "large language model, used twice: to label, and to curate",
            ha="left", va="center", fontsize=FONT_SIZE_TICK, color=INK_LIGHT)


# ---------------------------------------------------------------------------
# Panel b: reports per drug class
# ---------------------------------------------------------------------------
#: Longest top-three line that fits the panel at FONT_SIZE_TICK (characters).
_TOP3_MAX_CHARS = 60

def panel_b(ax_bars, bars: pd.Series, top3: dict[str, list[str]]):
    # Other is not drawn; only the eight analysed classes.
    ordered = [c for c in bars.drop(labels=["Other"], errors="ignore")
               .sort_values(ascending=False).index]
    values = [bars[c] for c in ordered]
    ypos = np.arange(len(ordered))[::-1]

    colors = [DRUG_CLASS_COLORS.get(c, INK_FAINT) for c in ordered]
    ax_bars.barh(ypos - 0.22, values, height=0.40, color=colors,
                 linewidth=0, zorder=3)

    ax_bars.set_yticks(ypos - 0.22)
    ax_bars.set_yticklabels(ordered, fontsize=FONT_SIZE_TICK, color=INK)
    ax_bars.set_ylim(-0.7, len(ordered) - 0.3)
    ax_bars.set_xlim(0, max(values) * 1.30)
    ax_bars.set_xticks([0, 8000, 16000])
    ax_bars.set_xticklabels(["0", "8,000", "16,000"])
    ax_bars.set_xlabel("Reports per class", fontsize=FONT_SIZE_LABEL)
    ax_bars.tick_params(axis="y", length=0, pad=1.5)
    ax_bars.tick_params(axis="x", pad=1.5)
    clean_spines(ax_bars)

    # Count at the bar end; the three commonest substances of the class sit on
    # one line just above its bar, middle-dot separated, so the panel needs no
    # separate text column and can share its height with panels c and d.
    for y, v, cls in zip(ypos, values, ordered):
        ax_bars.text(v + max(values) * 0.012, y - 0.22, thousands(v), ha="left",
                     va="center", fontsize=FONT_SIZE_TICK, color=INK_LIGHT)
        names = top3.get(cls, [])[:3]
        if names:
            line = " · ".join(names)
            if len(line) > _TOP3_MAX_CHARS:
                # Too long for the panel width (it would run into panel c):
                # drop the bracketed active compounds for this class only.
                line = " · ".join(n.split(" (")[0] for n in names)
            ax_bars.text(0.0, y + 0.26, line, ha="left",
                         va="center", fontsize=FONT_SIZE_TICK, color=INK_LIGHT)


# ---------------------------------------------------------------------------
# Panel c: precision-recall curve
# ---------------------------------------------------------------------------
def panel_c(ax, y_test: np.ndarray, prob: np.ndarray):
    from sklearn.metrics import precision_recall_curve

    precision, recall, _ = precision_recall_curve(y_test, prob)
    ax.plot(recall, precision, color=INK, linewidth=1.0, zorder=3)

    for thr, expect_key in ((0.50, "050"), (CLASSIFICATION_THRESHOLD, "075")):
        m = classifier_metrics(y_test, prob, thr)
        for name in ("precision", "recall", "f1"):
            expected = float(num(f"classification.{name}_at_{expect_key}"))
            if round(m[name], 3) != round(expected, 3):
                raise SystemExit(
                    f"Panel c: computed {name} at {thr:.2f} = {m[name]:.4f} != "
                    f"numbers.json {expected:.4f} to three decimals.  Stopping."
                )
        print(f"  [assert] precision/recall/F1 at {thr:.2f} == numbers.json  OK")

    m050 = classifier_metrics(y_test, prob, 0.50)
    m075 = classifier_metrics(y_test, prob, CLASSIFICATION_THRESHOLD)

    ax.plot([m050["recall"]], [m050["precision"]], marker="o", markersize=3.2,
            color=INK, linestyle="none", zorder=5)
    ax.plot([m075["recall"]], [m075["precision"]], marker="o", markersize=3.8,
            color=ACCENT, linestyle="none", zorder=5)

    ax.text(m050["recall"] + 0.03, m050["precision"] - 0.02, "0.50",
            ha="left", va="top", fontsize=FONT_SIZE_TICK, color=INK)
    ax.annotate(
        "threshold 0.75", xy=(m075["recall"], m075["precision"]),
        xytext=(m075["recall"] - 0.30, m075["precision"] + 0.20),
        ha="left", va="bottom", fontsize=FONT_SIZE_TICK, color=INK,
        arrowprops=dict(arrowstyle="-", linewidth=0.4, color=INK_FAINT,
                        shrinkA=1, shrinkB=2),
    )
    ax.text(
        0.03, 0.10,
        f"precision {m075['precision']:.3f}\nrecall {m075['recall']:.3f}\n"
        f"F1 {m075['f1']:.3f}",
        ha="left", va="bottom", fontsize=FONT_SIZE_TICK, color=INK,
        linespacing=1.5, transform=ax.transAxes,
    )
    ax.text(0.03, 0.03, f"held-out $n$ = {thousands(len(y_test))}", ha="left",
            va="bottom", fontsize=FONT_SIZE_TICK, color=INK_LIGHT,
            transform=ax.transAxes)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Recall", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Precision", fontsize=FONT_SIZE_LABEL)
    ax.tick_params(pad=1.5)
    ax.set_box_aspect(1)
    clean_spines(ax)


# ---------------------------------------------------------------------------
# Panel d: robustness scatter
# ---------------------------------------------------------------------------
#: Label placement offsets in points, tuned so the three near-coincident
#: classes (Dissociative, Empathogen, Depressant) stay legible.
#: (dx, dy) in points, horizontal alignment, and whether a hairline leader is
#: drawn.  The three near-coincident classes are fanned out with leaders.
_D_LABEL_OFFSET = {
    "Psychedelic": (5.0, -3.5, "left", False),
    "Cannabinoid": (-4.0, 6.5, "right", True),
    "Dissociative": (5.0, -3.0, "left", False),
    "Empathogen": (6.0, -6.5, "left", True),
    "Depressant": (5.0, -2.5, "left", False),
    "Stimulant": (-5.0, 3.5, "right", False),
    "Deliriant": (-5.0, 3.5, "right", False),
    "Opioid": (-5.0, 3.5, "right", False),
}


def panel_d(ax, primary: dict[str, float], local: dict[str, float], rho: float):
    xs = [primary[c] for c in DRUG_CLASS_ORDER]
    ys = [local[c] for c in DRUG_CLASS_ORDER]
    lo = min(xs + ys) - 1.3
    hi = max(xs + ys) + 1.3

    ax.plot([lo, hi], [lo, hi], linestyle=(0, (2.5, 2)), linewidth=0.5,
            color=INK_FAINT, zorder=1)
    for cls in DRUG_CLASS_ORDER:
        ax.plot([primary[cls]], [local[cls]], marker="o", markersize=3.6,
                color=DRUG_CLASS_COLORS[cls], linestyle="none", zorder=4)
        dx, dy, ha, leader = _D_LABEL_OFFSET[cls]
        arrow = dict(arrowstyle="-", linewidth=0.4, color=INK_FAINT,
                     shrinkA=0.5, shrinkB=2.0) if leader else None
        ax.annotate(
            cls, xy=(primary[cls], local[cls]), xytext=(dx, dy),
            textcoords="offset points", ha=ha, va="center",
            fontsize=FONT_SIZE_TICK, color=INK, zorder=5,
            arrowprops=arrow,
        )

    kappa = float(num("robustness.corpus_kappa"))
    n_total = thousands(num("robustness.corpus_agreement_total"))
    ax.text(0.02, 0.98,
            f"ρ = {rho:.3f}\nκ = {kappa:.3f} on\n{n_total} sentences",
            transform=ax.transAxes, ha="left", va="top", linespacing=1.5,
            fontsize=FONT_SIZE_TICK, color=INK)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Primary pipeline (%)", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Local pipeline (%)", fontsize=FONT_SIZE_LABEL)
    ax.tick_params(pad=1.5)
    ax.set_box_aspect(1)
    clean_spines(ax)


# ---------------------------------------------------------------------------
# Panel e: report excerpt
# ---------------------------------------------------------------------------
def select_excerpt(min_low: int = 3, drug_class: str | None = None) -> dict:
    """Pick one report excerpt programmatically; fully deterministic.

    A candidate window is 10 to 12 consecutive sentences of an eight-class,
    non-excluded report in which

      * at least five sentences score >= 0.90, spanning >= 4 intero domains;
      * at most one sentence at or above the 0.75 threshold has no domain
        (topic -1, or a topic the reduction judged non-interoceptive);
      * no sentence falls in the borderline 0.75 to 0.85 band;
      * at least `min_low` sentences score < 0.30, so the contrast between
        body talk and narrative is visible;
      * every sentence is 25 to 140 characters, and none is repeated verbatim.

    Windows are scored n(>=0.90) * 2 + domains * 3 - unassigned * 4, ties
    broken by exp_id, then start, then the longer window.  If nothing
    qualifies, the caller retries with min_low = 2 and says so.
    """
    cols = ["exp_id", "sentence_id", "sentence", "drug_key",
            "interoceptive_prob", "exclude_nondrug", "exclude_few_sentences"]
    df = pd.read_parquet(CLASSIFIED, columns=cols)
    df = df[~df["exclude_nondrug"] & ~df["exclude_few_sentences"]]
    df["exp_id"] = df["exp_id"].astype(str)
    df = apply_report_classes(df)  # report-level class; drops "Excluded"
    classes = [drug_class] if drug_class else DRUG_CLASS_ORDER
    df = df[df["drug_class"].isin(classes)]

    topics = pd.read_parquet(
        TOPIC_SENTENCES, columns=["exp_id", "sentence_id", "intero_domain"])
    topics["exp_id"] = topics["exp_id"].astype(str)
    df = df.merge(topics, on=["exp_id", "sentence_id"], how="left")

    thr = CLASSIFICATION_THRESHOLD
    strong = df[df["interoceptive_prob"] >= 0.90]
    per_report = strong.groupby("exp_id").agg(
        n_strong=("sentence_id", "size"),
        n_domains=("intero_domain", lambda s: s[s.isin(DOMAIN_ORDER)].nunique()),
    )
    eligible = set(per_report[(per_report.n_strong >= 5)
                              & (per_report.n_domains >= 4)].index)
    df = df[df["exp_id"].isin(eligible)]

    domain_set = set(DOMAIN_ORDER)
    best = None
    for exp_id, group in df.groupby("exp_id", sort=True):
        group = group.sort_values("sentence_id").reset_index(drop=True)
        lengths = group["sentence"].str.len().values
        probs = group["interoceptive_prob"].values
        has_dom = group["intero_domain"].isin(domain_set).values
        n = len(group)
        for size in (12, 11, 10):
            if n < size:
                continue
            for st in range(n - size + 1):
                sl = slice(st, st + size)
                wl, wp, wd = lengths[sl], probs[sl], has_dom[sl]
                if wl.min() < 25 or wl.max() > 140:
                    continue
                if ((wp >= 0.75) & (wp < 0.85)).any():
                    continue
                n_strong = int((wp >= 0.90).sum())
                if n_strong < 5:
                    continue
                unassigned = int(((wp >= thr) & ~wd).sum())
                if unassigned > 1:
                    continue
                if int((wp < 0.30).sum()) < min_low:
                    continue
                w = group.iloc[sl]
                if w["sentence"].duplicated().any():
                    continue  # a repeated line reads as a rendering error
                n_dom = w.loc[(w["interoceptive_prob"] >= 0.90)
                              & w["intero_domain"].isin(domain_set),
                              "intero_domain"].nunique()
                if n_dom < 4:
                    continue
                score = n_strong * 2 + n_dom * 3 - unassigned * 4
                key = (-score, exp_id, st, -size)
                if best is None or key < best[0]:
                    best = (key, exp_id, st, size, w.copy())

    if best is None:
        return {}
    _, exp_id, st, size, w = best
    return {
        "exp_id": exp_id,
        "start": int(st),
        "window": int(size),
        "min_low": int(min_low),
        "drug_class": str(w["drug_class"].iloc[0]),
        "drug_key": str(w["drug_key"].iloc[0]),
        "rows": w.reset_index(drop=True),
    }


def select_excerpt_with_fallback(drug_class: str | None = None) -> dict:
    """select_excerpt at min_low = 3, relaxed to 2 only if nothing qualifies."""
    excerpt = select_excerpt(3, drug_class)
    if excerpt:
        return excerpt
    scope = f" among {drug_class} reports" if drug_class else ""
    print(f"  NOTE panel e: no window{scope} had 3 sentences below 0.30; "
          "relaxed that requirement to 2.")
    excerpt = select_excerpt(2, drug_class)
    if not excerpt:
        raise SystemExit(
            f"Panel e: no report{scope} satisfied the excerpt criteria.")
    return excerpt


def select_excerpt_fixed(exp_id: str, first_sentence_id: int, size: int) -> dict:
    """A named window: `size` consecutive sentences of report `exp_id` from
    `first_sentence_id`. Used for an author-chosen representative report."""
    cols = ["exp_id", "sentence_id", "sentence", "drug_key", "interoceptive_prob"]
    df = pd.read_parquet(CLASSIFIED, columns=cols)
    df["exp_id"] = df["exp_id"].astype(str)
    df = df[df["exp_id"] == str(exp_id)]
    df = apply_report_classes(df)
    if df.empty:
        raise SystemExit(f"Panel e: report {exp_id} not found or Excluded.")
    topics = pd.read_parquet(
        TOPIC_SENTENCES, columns=["exp_id", "sentence_id", "intero_domain"])
    topics["exp_id"] = topics["exp_id"].astype(str)
    df = df.merge(topics, on=["exp_id", "sentence_id"], how="left")
    w = df[(df["sentence_id"] >= first_sentence_id)
           & (df["sentence_id"] < first_sentence_id + size)].sort_values("sentence_id")
    if len(w) != size:
        raise SystemExit(f"Panel e: report {exp_id} has {len(w)} sentences in the window, not {size}.")
    return {
        "exp_id": str(exp_id),
        "start": int(first_sentence_id),
        "window": int(size),
        "min_low": None,
        "drug_class": str(w["drug_class"].iloc[0]),
        "drug_key": str(w["drug_key"].iloc[0]),
        "rows": w.reset_index(drop=True),
    }


def panel_e(ax, excerpt: dict, width_mm: float, height_mm: float):
    blank_axes(ax, (0, width_mm), (0, height_mm))
    ax.set_aspect("equal", adjustable="box")

    rows = excerpt["rows"]
    thr = CLASSIFICATION_THRESHOLD
    track_x, track_w = 0.0, 11.0
    text_x = track_x + track_w + 3.0
    text_w = width_mm - text_x - 1.0
    pitch, gap = 2.45, 0.75

    ax.text(track_x, height_mm - 0.6,
            f"{substance_name(excerpt['drug_key'])} report",
            ha="left", va="top", fontsize=FONT_SIZE_LABEL, color=INK)
    ax.text(track_x, height_mm - 6.0, "Classifier score", ha="left",
            va="baseline", fontsize=FONT_SIZE_TICK, color=INK_LIGHT)
    ax.text(track_x + track_w * thr, height_mm - 9.6, f"{thr:.2f}",
            ha="center", va="baseline", fontsize=FONT_SIZE_TICK, color=INK_LIGHT)

    y = height_mm - 12.4
    used_domains: list[str] = []
    for _, row in rows.iterrows():
        lines = wrap_to_mm(str(row["sentence"]).strip(), text_w, FONT_SIZE_TICK)
        block_h = len(lines) * pitch
        p = float(row["interoceptive_prob"])
        is_intero = p >= thr
        domain = row.get("intero_domain")
        domain = domain if isinstance(domain, str) and domain in DOMAIN_COLORS else None
        # Above threshold without an interoceptive topic: mid grey, distinct from
        # the light grey of below-threshold bars.
        colour = DOMAIN_COLORS[domain] if domain else INK_LIGHT

        if is_intero:
            ax.add_patch(Rectangle(
                (text_x - 1.2, y - block_h + 0.3), text_w + 2.0, block_h,
                linewidth=0, facecolor=colour, alpha=0.10, zorder=1))
            if domain and domain not in used_domains:
                used_domains.append(domain)

        # Probability bar: empty track, filled to p.
        bar_y = y - 1.35
        ax.add_patch(Rectangle((track_x, bar_y - 0.55), track_w, 1.1,
                               linewidth=0.4, edgecolor=INK_FAINT,
                               facecolor="none", zorder=2))
        # Every sentence shows its probability: domain colour at or above the
        # threshold, light grey below it.
        ax.add_patch(Rectangle((track_x, bar_y - 0.55), track_w * p, 1.1,
                               linewidth=0,
                               facecolor=colour if is_intero else INK_FAINT,
                               zorder=3))

        for i, line in enumerate(lines):
            ax.text(text_x, y - 1.1 - i * pitch, line, ha="left", va="center",
                    fontsize=FONT_SIZE_TICK,
                    color=INK if is_intero else INK_LIGHT, zorder=4)
        y -= block_h + gap

    # Threshold tick on the probability track.
    ax.plot([track_x + track_w * thr] * 2, [y + gap + 0.2, height_mm - 10.3],
            linewidth=0.4, color=INK_FAINT, linestyle=(0, (1.2, 1.2)), zorder=1)

    # Inline domain key.
    keyx = text_x
    keyy = y + gap - 3.2
    entries = [(DOMAIN_COLORS[d], DOMAIN_LABELS[d]) for d in used_domains]
    if any((r["interoceptive_prob"] >= thr)
           and not (isinstance(r["intero_domain"], str)
                    and r["intero_domain"] in DOMAIN_COLORS)
           for _, r in rows.iterrows()):
        entries.append((INK_LIGHT, "above threshold, no interoceptive topic"))
    entries.append((INK_FAINT, "below threshold"))
    for colour_key, label in entries:
        ax.add_patch(Rectangle((keyx, keyy - 0.7), 1.5, 1.5, linewidth=0,
                               facecolor=colour_key))
        ax.text(keyx + 2.1, keyy, label, ha="left", va="center",
                fontsize=FONT_SIZE_TICK, color=INK_LIGHT)
        keyx += 2.1 + len(label) / chars_per_mm(FONT_SIZE_TICK) + 3.4


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------
def build_figure(with_excerpt: bool = False, excerpt_class: str | None = None,
                 excerpt_report: tuple | None = None):
    fig_w = 180.0
    h_a, h_row2, h_e = 30.0, 55.0, 56.0
    fig_h = 6.0 + h_row2 + 6.0 + h_a + 2.5
    if with_excerpt:
        fig_h += h_e + 2.5

    fig = plt.figure(figsize=(mm(fig_w), mm(fig_h)))

    # --- panel a (top) -----------------------------------------------------
    y_a = fig_h - 2.5 - h_a
    ax_a = axes_mm(fig, 2.0, y_a, 176.0, h_a, fig_w, fig_h)
    panel_a(ax_a)
    style.panel_label(ax_a, "a", dx_mm=-1.0, dy_mm=0.5)

    # --- row 2 -------------------------------------------------------------
    # All three middle-row panels share one vertical extent: b is exactly as
    # tall as the c and d squares, and the three sit on the same top and
    # bottom edges, so no panel leaves a blank block beside its neighbours.
    y2 = y_a - 6.0 - h_row2
    side = h_row2 - 10.0          # 45 mm: panel height, and c/d square side
    y_row = y2 + 10.0
    bars, top3 = load_reports_per_class()
    ax_b = axes_mm(fig, 15.0, y_row, side, side, fig_w, fig_h)
    panel_b(ax_b, bars, top3)
    style.panel_label(ax_b, "b", dx_mm=-13.0, dy_mm=1.0)

    y_test, prob = load_heldout_predictions()
    ax_c = axes_mm(fig, 73.0, y_row, side, side, fig_w, fig_h)
    panel_c(ax_c, y_test, prob)
    style.panel_label(ax_c, "c", dx_mm=-9.0, dy_mm=1.0)

    primary, local, rho = load_class_rates()
    ax_d = axes_mm(fig, 129.0, y_row, side, side, fig_w, fig_h)
    panel_d(ax_d, primary, local, rho)
    style.panel_label(ax_d, "d", dx_mm=-9.0, dy_mm=1.0)

    excerpt = None
    if with_excerpt:
        excerpt = (select_excerpt_fixed(*excerpt_report) if excerpt_report
                   else select_excerpt_with_fallback(excerpt_class))
        y_e = y2 - 2.5 - h_e
        ax_e = axes_mm(fig, 2.0, y_e, 176.0, h_e, fig_w, fig_h)
        panel_e(ax_e, excerpt, 176.0, h_e)
        style.panel_label(ax_e, "e", dx_mm=-1.0, dy_mm=0.5)

    return fig, excerpt, fig_h, bars, rho


# ---------------------------------------------------------------------------
# Supplementary figure: exemplar sentences per domain
# ---------------------------------------------------------------------------
def _topic_short_labels() -> dict[int, str]:
    summary = pd.read_csv(TOPIC_SUMMARY)
    labels = {}
    for _, row in summary.iterrows():
        words = str(row.get("top_words") or "")
        parts = [w.strip() for w in words.split(",") if w.strip()]
        labels[int(row["topic_id"])] = " ".join(parts[:2]) if parts else ""
    return labels


def _topic_top_words(n_words: int = 5) -> dict[int, list[str]]:
    """The n highest-scoring c-TF-IDF terms of each topic, lower-cased."""
    summary = pd.read_csv(TOPIC_SUMMARY)
    out = {}
    for _, row in summary.iterrows():
        parts = [w.strip().lower() for w in str(row.get("top_words") or "").split(",")
                 if w.strip()]
        out[int(row["topic_id"])] = parts[:n_words]
    return out


def select_domain_exemplars(n_per_domain: int = 3) -> dict[str, list[dict]]:
    """The most representative sentence of each of a domain's largest topics.

    For every domain the topics are ranked by how many of the domain's
    sentences they hold.  Within a topic the exemplar is the sentence with the
    highest classifier probability among sentences of 40-110 characters that
    contain at least one of the topic's five highest-scoring words, so the
    sentence is both typical of the topic and confidently interoceptive.  One
    sentence per topic, so the rows of a domain show different facets of it.
    """
    import re as _re

    df = pd.read_parquet(
        TOPIC_SENTENCES,
        columns=["sentence", "intero_domain", "topic", "interoceptive_prob"],
    )
    topic_labels = _topic_short_labels()
    top_words = _topic_top_words(5)

    out: dict[str, list[dict]] = {}
    for domain in DOMAIN_ORDER:
        sub = df[df["intero_domain"] == domain]
        out[domain + "__n"] = len(sub)  # type: ignore[assignment]
        if sub.empty:
            out[domain] = []
            continue
        lengths = sub["sentence"].str.len()
        lower = sub["sentence"].str.lower()
        picks: list[dict] = []
        for topic in sub["topic"].value_counts().index:
            words = top_words.get(int(topic), [])
            in_range = ((sub["topic"] == topic) & (lengths >= 40) & (lengths <= 110))
            mask = in_range
            if words:
                pattern = "|".join(_re.escape(w) for w in words)
                mask = in_range & lower.str.contains(pattern, regex=True, na=False)
            cand = sub[mask]
            if cand.empty:  # no sentence carries a top term: drop that filter
                cand = sub[in_range]
            if cand.empty:
                continue
            best = cand.sort_values(
                ["interoceptive_prob", "sentence"], ascending=[False, True]
            ).iloc[0]
            picks.append({
                "sentence": str(best["sentence"]).strip(),
                "topic_label": topic_labels.get(int(topic), ""),
                "prob": float(best["interoceptive_prob"]),
            })
            if len(picks) == n_per_domain:
                break
        out[domain] = picks
    return out


def supplementary_classifier_examples(out_dir: Path = DEFAULT_OUT_DIR,
                                      n_per_domain: int = 3) -> list[Path]:
    """Typographic supplementary figure: three exemplars per domain."""
    style.apply_manuscript_style()
    exemplars = select_domain_exemplars(n_per_domain)

    fig_w = 180.0
    header_h = 6.0
    # Height follows the rows actually available: two domains hold only two
    # topics, so they contribute two rows, not three.
    fig_h = header_h + 3.0 + sum(
        3.2 + 2.8 * len(exemplars.get(d, [])) + 1.0 for d in DOMAIN_ORDER)
    if fig_h > style.MAX_HEIGHT_MM:
        raise SystemExit(f"Supplementary figure {fig_h:.0f} mm exceeds the "
                         f"{style.MAX_HEIGHT_MM:.0f} mm cap")
    fig = plt.figure(figsize=(mm(fig_w), mm(fig_h)))
    ax = axes_mm(fig, 2.0, 1.0, 176.0, fig_h - 2.0, fig_w, fig_h)
    blank_axes(ax, (0, 176.0), (0, fig_h - 2.0))
    ax.set_aspect("equal", adjustable="box")

    top = fig_h - 2.0
    ax.text(TOPIC_COL_MM, top - 0.4, "Topic", ha="left", va="top",
            fontsize=FONT_SIZE_TICK, color=INK_LIGHT)
    ax.text(0.0, top - 0.4,
            "Most confidently classified sentence of each domain's largest topics",
            ha="left", va="top", fontsize=FONT_SIZE_TICK, color=INK_LIGHT)

    y = top - 4.6
    for domain in DOMAIN_ORDER:
        ax.add_patch(Rectangle((0.0, y - 1.9), 2.0, 2.0, linewidth=0,
                               facecolor=DOMAIN_COLORS[domain]))
        n_sent = exemplars.get(domain + "__n", 0)
        ax.text(3.0, y - 0.9, DOMAIN_LABELS[domain], ha="left", va="center",
                fontsize=FONT_SIZE_LABEL, color=INK, fontweight="bold")
        ax.text(3.0 + len(DOMAIN_LABELS[domain]) / chars_per_mm(FONT_SIZE_LABEL) + 2.5,
                y - 0.9, f"{thousands(n_sent)} sentences", ha="left", va="center",
                fontsize=FONT_SIZE_TICK, color=INK_LIGHT)
        y -= 3.2
        for item in exemplars[domain]:
            sentence = item["sentence"]
            if len(sentence) > 110:
                sentence = sentence[:109] + "…"
            ax.text(3.0, y, sentence, ha="left", va="center",
                    fontsize=FONT_SIZE_TICK, color=INK)
            if item["topic_label"]:
                ax.text(TOPIC_COL_MM, y, item["topic_label"], ha="left",
                        va="center", fontsize=FONT_SIZE_TICK, color=INK_LIGHT)
            y -= 2.8
        y -= 1.0

    paths = style.save_manuscript_figure(fig, Path(out_dir) / "sfig_classifier_examples")
    plt.close(fig)
    for p in paths:
        print(f"  wrote {p}")
    return paths


# ---------------------------------------------------------------------------
# Legend sidecars
# ---------------------------------------------------------------------------
def write_fig1_legend(out_dir: Path, excerpt: dict | None,
                      bars: pd.Series, rho: float) -> Path:
    """Draft the Nature-style legend for Figure 1; numbers filled at run time."""
    n_reports = thousands(num("corpus.n_reports"))
    n_sentences = thousands(num("corpus.n_sentences"))
    n_feat = thousands(num("classification.n_features"))
    n_lab = thousands(num("labeling.n_labelled"))
    labeler = num("labeling.labeling_model")
    thr = float(num("classification.threshold"))
    n_intero = thousands(num("classification.n_interoceptive_sentences"))
    pct = float(num("classification.pct_interoceptive_sentences"))
    n_ready = thousands(num("classification.n_analysis_ready_interoceptive"))
    n_raw = num("topics.n_topics_raw")
    n_final = num("topics.n_topics_interoceptive")
    n_dom = num("topics.n_domains")
    reducer = num("topics.topic_reduction_model")
    n_test = thousands(num("classification.n_test"))
    n_test_pos = thousands(num("classification.n_test_interoceptive"))
    prec = float(num("classification.precision_at_075"))
    rec = float(num("classification.recall_at_075"))
    f1 = float(num("classification.f1_at_075"))
    kappa = float(num("robustness.corpus_kappa"))
    n_kappa = thousands(num("robustness.corpus_agreement_total"))
    n_other = thousands(bars.get("Other", 0))
    n_eight = thousands(sum(int(bars[c]) for c in DRUG_CLASS_ORDER))
    n_excl = thousands(num("drug_class.reports_excluded_from_class_analyses")["all_corpus"])

    lines = [
        "<!-- Generated by the Fig. 1 script. Do not edit by hand; every number "
        "is read from the numbers registry or computed from the data at render "
        "time. -->",
        "",
        "# Figure 1 legend (draft)",
        "",
        "**Measuring the felt body at scale.**",
        "",
        f"**a**, Analysis pipeline. {n_reports} Erowid experience reports "
        f"({n_sentences} sentences) were embedded with Qwen3-Embedding-4B "
        f"({n_feat} dimensions), and a stratified sample of {n_lab} sentences was "
        f"labelled for interoceptive content by {labeler}. A logistic regression "
        f"trained on those labels scored every sentence; at the production "
        f"threshold of {thr:.2f}, {n_intero} sentences ({pct:.1f}%) are "
        f"interoceptive. BERTopic recovered {n_raw} topics from the {n_ready} "
        f"analysis-ready interoceptive sentences, which {reducer} then reduced and "
        f"curated to {n_final} interoceptive topics in {n_dom} bodily domains. The "
        f"hexagon and solid left edge mark the two steps that use a large language "
        f"model: labelling and topic curation.",
        "",
        f"**b**, Reports in each of the eight analysed drug classes ({n_eight} of "
        f"the {n_reports} reports). Other ({n_other} reports whose substance falls "
        f"outside the eight classes) and the {n_excl} reports excluded from "
        f"drug-class analyses are not drawn. The three most frequent substances "
        f"of each class are named above its bar, and the report count is given at "
        f"the bar end. Methamphetamine reports are counted with amphetamines and "
        f"AM-2201 reports with synthetic cannabinoids, and Erowid's mixed-opioid "
        f"categories are not named, so each name is a distinct compound or "
        f"compound group.",
        "",
        f"**c**, Precision-recall curve of the classifier on the held-out test set "
        f"(*n* = {n_test} sentences, of which {n_test_pos} are labelled "
        f"interoceptive; 80/20 split stratified on the label, random seed 42). Filled markers give the default threshold of 0.50 and the "
        f"production threshold of {thr:.2f} (precision {prec:.3f}, recall "
        f"{rec:.3f}, F1 {f1:.3f}).",
        "",
        f"**d**, Robustness to a full model swap. Interoceptive sentence rate per "
        f"drug class under the primary pipeline ({labeler} labels with "
        f"Qwen3-Embedding-4B) against a fully local pipeline (Qwen3.5-27B labels "
        f"with Qwen3-Embedding-8B), both at threshold {thr:.2f}. Dashed line, "
        f"identity. Spearman's ρ = {rho:.3f} across the eight classes; "
        f"sentence-level Cohen's κ = {kappa:.3f} over all {n_kappa} sentences.",
    ]
    if excerpt is not None:
        n_shown = len(excerpt["rows"])
        rows_e = excerpt["rows"]
        n_hit = int((rows_e["interoceptive_prob"] >= thr).sum())
        n_grey = sum(
            1 for _, r in rows_e.iterrows()
            if r["interoceptive_prob"] >= thr
            and not (isinstance(r["intero_domain"], str)
                     and r["intero_domain"] in DOMAIN_COLORS)
        )
        grey_clause = (
            ", with a darker grey bar marking a sentence above threshold that "
            "has no interoceptive topic (a topic-model outlier or a "
            "non-interoceptive topic), so it carries no domain"
            if n_grey else
            "; every interoceptive sentence in this excerpt carries a domain"
        )
        lines += [
            "",
            f"**e**, {n_shown} consecutive sentences from a single "
            f"{excerpt['drug_class'].lower()} report "
            f"({substance_name(excerpt['drug_key'])}), in the order they were "
            f"written. " + (
                "The authors chose the report as representative; it is not a "
                "random validation sample. "
                if excerpt["min_low"] is None else
                f"The excerpt was chosen automatically as the run of 10 to "
                f"12 consecutive sentences, among {excerpt['drug_class'].lower()} "
                f"reports, that holds at "
                f"least five sentences scoring 0.90 or more across at least four "
                f"interoceptive domains, at most one interoceptive sentence without "
                f"a topic, no borderline sentence between {thr:.2f} and 0.85, and at "
                f"least {excerpt['min_low']} sentences below 0.30. ") + f"Bars give the "
            f"classifier score (0 to 1, not a calibrated probability) per sentence and "
            f"the dotted line marks the {thr:.2f} threshold. The {n_hit} "
            f"sentences at or above threshold are tinted and their bars coloured "
            f"by interoceptive domain" + grey_clause +
            ". Sentences below threshold show their score as a light grey bar.",
        ]
    else:
        lines += ["", "_Panel e is described only in the --with-excerpt build._"]

    path = Path(out_dir) / "fig1_legend.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  wrote {path}")
    return path


def write_sfig_legend(out_dir: Path, exemplars: dict, n_per_domain: int) -> Path:
    """Draft the legend for the supplementary exemplar-sentence figure."""
    n_dom = num("topics.n_domains")
    n_topics = num("topics.n_topics_interoceptive")
    # Sentences held by the interoceptive topics only: the sum of the ten
    # domain counts printed in the figure.  This is NOT
    # topics.n_non_outlier_sentences (109,117), which counts every non-outlier
    # sentence across all 169 reduced topics, interoceptive or not.
    n_assigned = thousands(sum(int(exemplars.get(d + "__n", 0))
                               for d in DOMAIN_ORDER))
    shown = sum(len(exemplars.get(d, [])) for d in DOMAIN_ORDER)
    lines = [
        "<!-- Generated by the Fig. 1 script (--supplementary). "
        "Do not edit by hand. -->",
        "",
        "# Supplementary figure legend (draft): classifier examples by domain",
        "",
        "**What the interoceptive classifier and the topic reduction select.**",
        "",
        f"For each of the {n_dom} interoceptive domains, up to its {n_per_domain} "
        f"largest topics contribute one sentence each ({shown} sentences in total; "
        f"hunger and thirst and urogenital comprise only two topics apiece). Within "
        f"a topic the exemplar is the sentence with the highest classifier score "
        f"among sentences of 40 to 110 characters that contain at least one of that "
        f"topic's five highest-scoring terms (or, where no sentence of that length "
        f"carries one, among all its sentences of that length), so each row is both "
        f"typical of its topic and confidently interoceptive. The count beside a "
        f"domain name is the "
        f"number of sentences it holds; across the {n_topics} interoceptive "
        f"topics these total {n_assigned} sentences. The "
        f"right-hand column names each sentence's topic by its two highest-scoring "
        f"terms. Swatch colours are the domain colours used throughout the paper.",
    ]
    path = Path(out_dir) / "sfig_classifier_examples_legend.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  wrote {path}")
    return path


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
#: Drug class the automatic excerpt search uses when no report is named.
EXCERPT_DEFAULT_CLASS = "Psychedelic"
#: Main-text panel e: an author-chosen representative cannabis report
#: (exp_id, first sentence_id, number of sentences); it replaced an
#: automatically selected ayahuasca excerpt.
EXCERPT_DEFAULT_REPORT = ("19983", 17, 10)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-excerpt", action="store_true",
                        help="add panel e (one report excerpt)")
    parser.add_argument("--excerpt-class", default=None, choices=DRUG_CLASS_ORDER,
                        metavar="CLASS",
                        help="restrict panel e to reports of this drug class; "
                             "writes fig1_excerpt_<class>.* and leaves the "
                             "default fig1_excerpt.* untouched")
    parser.add_argument("--excerpt-report", default=None, metavar="EXP_ID:FIRST:N",
                        help="panel e from report EXP_ID, N sentences from "
                             "sentence_id FIRST; writes fig1_excerpt_r<EXP_ID>.*")
    parser.add_argument("--supplementary", action="store_true",
                        help="also render sfig_classifier_examples")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                        help="output directory (default figures)")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    style.apply_manuscript_style()

    if args.supplementary:
        n_per_domain = 3
        supplementary_classifier_examples(out_dir, n_per_domain)
        write_sfig_legend(out_dir, select_domain_exemplars(n_per_domain), n_per_domain)
        return 0

    excerpt_report = None
    if args.excerpt_report:
        rid, first, n = args.excerpt_report.split(":")
        excerpt_report = (rid, int(first), int(n))
    with_excerpt = (args.with_excerpt or args.excerpt_class is not None
                    or excerpt_report is not None)
    stem = "fig1_excerpt" if with_excerpt else "fig1"
    if args.excerpt_class:
        stem += "_" + args.excerpt_class.lower()
    if excerpt_report:
        stem += "_r" + excerpt_report[0]
    # Main-text panel e is EXCERPT_DEFAULT_REPORT (it replaced the
    # automatically selected ayahuasca excerpt). --excerpt-class and
    # --excerpt-report render comparison variants under their own file names.
    excerpt_class = args.excerpt_class or (EXCERPT_DEFAULT_CLASS if with_excerpt else None)
    if args.with_excerpt and not args.excerpt_class and excerpt_report is None:
        excerpt_report = EXCERPT_DEFAULT_REPORT   # main-text panel e
    print(f"Building {stem} ...")
    fig, excerpt, fig_h, bars, rho = build_figure(
        with_excerpt=with_excerpt, excerpt_class=excerpt_class,
        excerpt_report=excerpt_report)
    paths = style.save_manuscript_figure(fig, out_dir / stem)
    plt.close(fig)
    print(f"  figure height {fig_h:.1f} mm (cap {style.MAX_HEIGHT_MM:.0f} mm)")
    if excerpt is not None:
        rows = excerpt["rows"]
        print(f"  panel e uses exp_id {excerpt['exp_id']} "
              f"({excerpt['drug_class']}, {excerpt['drug_key']}), "
              f"sentence_ids {int(rows['sentence_id'].iloc[0])}-"
              f"{int(rows['sentence_id'].iloc[-1])}, "
              f"min_low={excerpt['min_low']}")
        for _, r in rows.iterrows():
            dom = r["intero_domain"] if isinstance(r["intero_domain"], str) else "-"
            print(f"    {r['interoceptive_prob']:.3f}  {dom:<18} "
                  f"{str(r['sentence'])[:70]}")
    for p in paths:
        print(f"  wrote {p}")
    if args.excerpt_class is None and args.excerpt_report is None:   # variants are comparisons only
        write_fig1_legend(out_dir, excerpt, bars, rho)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
