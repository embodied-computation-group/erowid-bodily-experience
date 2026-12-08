"""Manuscript Figure 2 -- "The interoceptive landscape".

Four panels on a 180 mm double-column canvas:

    a  hero UMAP of every topic-assigned interoceptive sentence, coloured by
       body-system domain, domain names set on the density peak of each
       domain's point cloud (no legend box).
    b  2 x 5 domain tiles: a thumbnail UMAP with the domain highlighted, plus
       the domain's vocabulary.  Two interchangeable vocabulary renderings,
       chosen with ``--tiles``:
         ``wordcloud``  raster word mark, one hue, lightness by weight
         ``terms``      top-8 terms as editable vector text, size by weight
    c  domain prevalence, bars segmented by their constituent topics.
    d  the LLM reduction as a three-column flow:
       224 raw topics -> 169 merged -> 95 interoceptive kept + 74 excluded
       from the domain shares.

Every printed count is computed from the results files and asserted against
``registry/numbers.json``; a mismatch aborts the render.

Usage::

    .venv/Scripts/python.exe src/visualization/manuscript/fig2_landscape.py
    .venv/Scripts/python.exe src/visualization/manuscript/fig2_landscape.py --tiles terms
"""

from __future__ import annotations

import argparse
import colorsys
import json
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Rectangle
from scipy.ndimage import gaussian_filter, label as cc_label

_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import (  # noqa: E402
    DOMAIN_COLORS,
    DOMAIN_LABELS,
    DOMAIN_LABELS_SHORT,
    DOMAIN_ORDER,
    FONT_SIZE_MIN,
    FONT_SIZE_TICK,
    INK,
    INK_FAINT,
    INK_LIGHT,
    apply_manuscript_style,
    mm,
    panel_label,
    save_manuscript_figure,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
INPUT_DIR = _root / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
PARENT_DIR = _root / "results" / "topic_analysis" / "pos-repr"
NUMBERS_JSON = _root / "registry" / "numbers.json"
DEFAULT_OUT_DIR = _root / "figures"

# ---------------------------------------------------------------------------
# Canvas geometry, in millimetres (origin top-left, y grows downward)
# ---------------------------------------------------------------------------
FIG_W_MM = 180.0
FIG_H_MM = 155.0

# panel a (hero UMAP)
A_RECT = (7.0, 5.0, 90.0, 88.0)
# panel b (2 x 5 domain tiles)
B_RECT = (104.0, 6.0, 74.0, 87.0)
# panel c (segmented prevalence bars) -- x0 leaves room for domain names
C_RECT = (25.0, 106.0, 71.0, 40.0)
# panel d (reduction flow)
D_RECT = (105.0, 102.0, 73.0, 46.0)

TILE_MAX_WORDS = 25      # spec cap; the 5 pt floor prunes what will not fit
TILE_N_TERMS = 8         # terms variant
TERM_PT_MIN, TERM_PT_MAX = 6.0, 7.0   # terms variant: smallest term 6 pt
TERM_SPILL_PT = 9.0      # terms may run this far below the tile axes


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _frac(rect_mm: tuple[float, float, float, float]) -> dict:
    """mm rect (x, y_from_top, w, h) -> GridSpec left/right/bottom/top fractions."""
    x, y, w, h = rect_mm
    return dict(
        left=x / FIG_W_MM,
        right=(x + w) / FIG_W_MM,
        top=1.0 - y / FIG_H_MM,
        bottom=1.0 - (y + h) / FIG_H_MM,
    )


def _lighten(color, frac: float):
    """Blend ``color`` towards white; frac 1.0 = full colour, 0.0 = white."""
    r, g, b = mcolors.to_rgb(color)
    return (r * frac + (1 - frac), g * frac + (1 - frac), b * frac + (1 - frac))


def _lightness_ramp(color, t: float):
    """Domain colour at relative weight ``t`` in [0, 1]: hue fixed, lightness varies."""
    r, g, b = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    # t = 1 (heaviest word) -> darkest; t = 0 -> light tint of the same hue
    l_out = np.clip(l + (1.0 - t) * (0.88 - l) * 0.80, 0.0, 0.95)
    s_out = np.clip(s * (0.55 + 0.45 * t), 0.0, 1.0)
    return colorsys.hls_to_rgb(h, float(l_out), float(s_out))


def _aspect_limits(x, y, w_mm: float, h_mm: float, qlo=0.001, qhi=0.999):
    """Data limits that fill a w_mm x h_mm box without distorting the embedding."""
    x0, x1 = np.quantile(x, qlo), np.quantile(x, qhi)
    y0, y1 = np.quantile(y, qlo), np.quantile(y, qhi)
    pad_x, pad_y = 0.03 * (x1 - x0), 0.03 * (y1 - y0)
    x0, x1, y0, y1 = x0 - pad_x, x1 + pad_x, y0 - pad_y, y1 + pad_y
    box = h_mm / w_mm
    data = (y1 - y0) / (x1 - x0)
    if data < box:                      # data too wide -> grow y
        cy, half = (y0 + y1) / 2, (x1 - x0) * box / 2
        y0, y1 = cy - half, cy + half
    else:                               # data too tall -> grow x
        cx, half = (x0 + x1) / 2, (y1 - y0) / box / 2
        x0, x1 = cx - half, cx + half
    return (x0, x1), (y0, y1)


def _bare(ax):
    """Strip every axis decoration (used for the UMAP panels)."""
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data() -> dict:
    """Load the columns Fig 2 needs and verify every count against numbers.json."""
    df = pd.read_parquet(
        INPUT_DIR / "sentences_with_topics.parquet",
        columns=["topic", "umap_x", "umap_y", "intero_domain"],
    )
    summary = pd.read_csv(INPUT_DIR / "topic_summary.csv")
    pre_summary = pd.read_csv(PARENT_DIR / "topic_summary.csv")
    with open(INPUT_DIR / "reduction_config.json") as fh:
        config = json.load(fh)
    with open(NUMBERS_JSON) as fh:
        numbers = json.load(fh)

    topics = summary[summary["topic_id"] != -1].copy()
    intero = topics[topics["domain"].isin(DOMAIN_ORDER)].copy()
    non_intero = topics[topics["domain"] == "non_interoceptive"]

    computed = {
        "n_topics_raw": int(config["topics_before"]),
        "n_topics_reduced": int(len(topics)),
        "n_topics_interoceptive": int(len(intero)),
        "n_topics_non_interoceptive": int(len(non_intero)),
        "n_domains": int(intero["domain"].nunique()),
        "n_outlier_sentences": int((df["topic"] == -1).sum()),
        "n_non_outlier_sentences": int((df["topic"] != -1).sum()),
        "n_sentences_in_topic_model": int(len(df)),
    }
    computed["pct_outlier_sentences"] = round(
        100.0 * computed["n_outlier_sentences"] / computed["n_sentences_in_topic_model"], 2
    )

    print("  assertions against registry/numbers.json")
    failures = []
    for key, got in computed.items():
        want = numbers["topics"][key]["value"]
        ok = (abs(got - want) < 1e-9)
        print(f"    {key:<32} computed={got:<10} numbers.json={want:<10} "
              f"{'OK' if ok else 'MISMATCH'}")
        if not ok:
            failures.append(f"{key}: computed {got} != numbers.json {want}")
    # cross-check: raw topic count also equals the pre-merge summary
    n_pre = int((pre_summary["topic_id"] != -1).sum())
    ok = n_pre == computed["n_topics_raw"]
    print(f"    {'n_topics_raw (pre_summary)':<32} computed={n_pre:<10} "
          f"config={computed['n_topics_raw']:<10} {'OK' if ok else 'MISMATCH'}")
    if not ok:
        failures.append(f"pre-merge summary has {n_pre} topics, config says "
                        f"{computed['n_topics_raw']}")
    if failures:
        raise AssertionError("numbers.json mismatch:\n  " + "\n  ".join(failures))

    return {
        "df": df,
        "summary": summary,
        "intero": intero,
        "pre_summary": pre_summary,
        "config": config,
        "computed": computed,
    }


def domain_word_weights(intero: pd.DataFrame, domain: str) -> dict:
    """c-TF-IDF word scores summed over a domain's topics, weighted by topic size."""
    weights: dict[str, float] = {}
    for _, row in intero[intero["domain"] == domain].iterrows():
        words = [w.strip() for w in str(row["top_words"]).split(",")]
        try:
            scores = [float(s) for s in str(row["word_scores"]).split(",")]
        except ValueError:
            scores = [1.0] * len(words)
        n = int(row["count"])
        for w, s in zip(words, scores):
            if w:
                weights[w] = weights.get(w, 0.0) + s * n
    return weights


#: Inflections and spelling variants collapsed into one display term in the
#: panel-b tiles.  Each token maps to its lemma;
#: terms sharing a lemma are one concept.
TERM_LEMMA = {
    "sweating": "sweat", "sweaty": "sweat", "sweats": "sweat",
    "nauseous": "nausea", "nauseated": "nausea", "nauseating": "nausea",
    "breathe": "breath", "breathing": "breath", "breaths": "breath",
    "peeing": "pee", "pees": "pee",
    "heartbeat": "heart", "heartbeats": "heart", "hearts": "heart",
    "itchy": "itch", "itching": "itch", "itches": "itch",
    "eaten": "eat", "eating": "eat", "ate": "eat", "eats": "eat",
    "hungry": "hunger",
    "slept": "sleep", "sleeping": "sleep",
    "vomiting": "vomit", "vomited": "vomit", "vomits": "vomit",
    "puking": "puke", "puked": "puke",
    "dizziness": "dizzy",
    "shaking": "shake", "shakes": "shake", "shaky": "shake",
    "twitching": "twitch", "twitches": "twitch",
    "clenching": "clench", "clenched": "clench",
    "numbness": "numb",
    "tingling": "tingle", "tingles": "tingle", "tingly": "tingle",
    "headaches": "headache", "cramps": "cramp", "cramping": "cramp",
    "lungs": "lung", "urinating": "urinate", "urination": "urinate",
    "yawning": "yawn", "yawns": "yawn",
    "threw": "throw", "throwing": "throw",
    # In this vocabulary "beating" is always the heartbeat (heart beating).
    "beating": "heart", "beat": "heart",
}


#: Words that mark a multi-word c-TF-IDF term as a stop-word residue
#: ("went bathroom", "hadn eaten"); such terms are never shown.
BIGRAM_FILLER = {"went", "going", "use", "used", "feel", "felt", "day", "hadn",
                 "minutes", "thought", "times", "having", "started", "got"}


def _lemmas(term: str) -> list[str]:
    return [TERM_LEMMA.get(t, t) for t in term.lower().split()]


def dedupe_terms(weights: dict, n_show: int = TILE_N_TERMS) -> list[tuple[str, float]]:
    """The n_show highest-ranked terms of a domain, each concept shown once.

    One greedy pass down the ranked terms:
      * a term whose lemmas (TERM_LEMMA) are all covered by a term already
        shown is an inflection or part of it and is skipped (sweating after
        sweat; nauseous after nausea);
      * a multi-word term that contains a shown single word replaces that word
        in its place, and any other shown single word it contains is dropped
        (heart, rate -> heart rate), so no shown word repeats inside a shown
        bigram;
      * a multi-word term that only overlaps a shown multi-word term, that
        repeats a word ("cough cough") or that is a stop-word residue
        (BIGRAM_FILLER: "went bathroom") is skipped.
    Ranking is otherwise unchanged; a replaced word keeps its rank and weight.
    """
    ranked = sorted(weights.items(), key=lambda kv: -kv[1])
    shown: list[list] = []          # [term, weight, lemma set]
    for term, w in ranked:
        if len(shown) >= n_show:
            break                  # only shown terms can absorb later ones
        lem = _lemmas(term)
        lset = set(lem)
        if len(lset) < len(lem) or (len(lem) > 1 and lset & BIGRAM_FILLER):
            continue                   # repeated word, or a stop-word residue
        if any(lset <= item[2] for item in shown):
            continue                                   # inflection / contained
        overlap = [i for i, item in enumerate(shown) if lset & item[2]]
        if overlap:
            if len(lem) > 1 and all(len(shown[i][2]) == 1 for i in overlap):
                first = overlap[0]
                shown[first] = [term, shown[first][1], lset]
                for i in reversed(overlap[1:]):
                    del shown[i]
            continue
        shown.append([term, w, lset])
    return [(t, w) for t, w, _ in shown]


# ---------------------------------------------------------------------------
# Panel a: hero UMAP
# ---------------------------------------------------------------------------

def _density_peak(x, y, xlim, ylim, bins=80, sigma=2.5, thr=0.15):
    """Label anchor on the *bulk* of a domain's point cloud.

    A plain argmax of the smoothed 2-D histogram picks the sharpest spike,
    which for a bimodal domain (gastrointestinal, respiratory, pain) is often
    a small tight satellite rather than the main cluster.  So: smooth, keep
    the bins above ``thr`` of the maximum, take the connected component with
    the greatest total mass, and return the peak inside that component.
    """
    hist, xe, ye = np.histogram2d(x, y, bins=bins, range=[list(xlim), list(ylim)])
    hist = gaussian_filter(hist, sigma=sigma)
    labels, n = cc_label(hist > thr * hist.max())
    best_mask, best_mass = None, -1.0
    for k in range(1, n + 1):
        mask = labels == k
        mass = float(hist[mask].sum())
        if mass > best_mass:
            best_mass, best_mask = mass, mask
    masked = np.where(best_mask, hist, 0.0) if best_mask is not None else hist
    i, j = np.unravel_index(np.argmax(masked), masked.shape)
    return (xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2


def _relax_labels(pos_mm, half_w, half_h, bounds_mm, n_iter=400, step=0.35):
    """Nudge label anchors apart in millimetre space until bounding boxes clear.

    pos_mm     (n, 2) label centres in mm within the panel
    half_w     (n,)   half text width in mm
    half_h     scalar half text height in mm
    """
    pos = np.asarray(pos_mm, dtype=float).copy()
    n = len(pos)
    w_mm, h_mm = bounds_mm
    for _ in range(n_iter):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos[j, 0] - pos[i, 0]
                dy = pos[j, 1] - pos[i, 1]
                need_x = half_w[i] + half_w[j] + 1.0
                need_y = 2 * half_h + 0.7
                ox = need_x - abs(dx)
                oy = need_y - abs(dy)
                if ox <= 0 or oy <= 0:
                    continue
                moved = True
                # push along the axis needing the smaller correction
                if oy / need_y <= ox / need_x:
                    s = np.sign(dy) or 1.0
                    pos[i, 1] -= s * step * oy
                    pos[j, 1] += s * step * oy
                else:
                    s = np.sign(dx) or 1.0
                    pos[i, 0] -= s * step * ox
                    pos[j, 0] += s * step * ox
        pos[:, 0] = np.clip(pos[:, 0], half_w + 0.5, w_mm - half_w - 0.5)
        pos[:, 1] = np.clip(pos[:, 1], half_h + 0.5, h_mm - half_h - 0.5)
        if not moved:
            break
    return pos


def panel_a(fig, data: dict) -> None:
    gs = GridSpec(1, 1, figure=fig, **_frac(A_RECT))
    ax = fig.add_subplot(gs[0, 0])
    df = data["df"]
    w_mm, h_mm = A_RECT[2], A_RECT[3]

    xlim, ylim = _aspect_limits(df["umap_x"], df["umap_y"], w_mm, h_mm)

    ground = ~df["intero_domain"].isin(DOMAIN_ORDER)      # outliers + non-intero topics
    ax.scatter(df.loc[ground, "umap_x"], df.loc[ground, "umap_y"],
               s=0.5, alpha=0.05, c=INK_FAINT, linewidths=0, rasterized=True)

    for domain in DOMAIN_ORDER:
        m = df["intero_domain"] == domain
        ax.scatter(df.loc[m, "umap_x"], df.loc[m, "umap_y"],
                   s=1.1, alpha=0.32, c=DOMAIN_COLORS[domain],
                   linewidths=0, rasterized=True)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    _bare(ax)

    # --- direct labels on each domain's density peak -----------------------
    anchors, widths, names = [], [], []
    fs = 6.5
    for domain in DOMAIN_ORDER:
        m = df["intero_domain"] == domain
        px, py = _density_peak(df.loc[m, "umap_x"].values,
                               df.loc[m, "umap_y"].values, xlim, ylim)
        label = DOMAIN_LABELS_SHORT.get(domain, domain)
        names.append(label)
        # mm within the panel, y measured downward from the top
        anchors.append([(px - xlim[0]) / (xlim[1] - xlim[0]) * w_mm,
                        (ylim[1] - py) / (ylim[1] - ylim[0]) * h_mm])
        widths.append(0.5 * len(label) * fs * 0.56 * 25.4 / 72.0)

    placed = _relax_labels(anchors, np.array(widths),
                           0.5 * fs * 1.25 * 25.4 / 72.0, (w_mm, h_mm))

    for domain, label, (mx, my) in zip(DOMAIN_ORDER, names, placed):
        dx = xlim[0] + mx / w_mm * (xlim[1] - xlim[0])
        dy = ylim[1] - my / h_mm * (ylim[1] - ylim[0])
        ax.text(dx, dy, label, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=INK, zorder=6,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])

    # The sentence and topic counts live in the figure legend
    # (fig2_legend.md), not in a corner note on the map.
    ax.text(0.005, 0.995, "UMAP 2", transform=ax.transAxes, ha="left", va="top",
            fontsize=FONT_SIZE_TICK, color=INK_LIGHT, rotation=90)
    ax.text(0.995, 0.995, "UMAP 1", transform=ax.transAxes, ha="right", va="top",
            fontsize=FONT_SIZE_TICK, color=INK_LIGHT)

    panel_label(ax, "a", dx_mm=-6.0, dy_mm=0.5)


# ---------------------------------------------------------------------------
# Panel b: domain tiles
# ---------------------------------------------------------------------------

def _draw_wordmark(ax, weights: dict, color, renderer) -> None:
    """Top-N de-duplicated terms as vector text, 6-7.5 pt by weight, packed into lines."""
    top = dedupe_terms(weights, TILE_N_TERMS)
    if not top:
        return
    vals = np.array([v for _, v in top], dtype=float)
    rel = (vals - vals.min()) / (np.ptp(vals) or 1.0)
    sizes = TERM_PT_MIN + (TERM_PT_MAX - TERM_PT_MIN) * rel

    fig = ax.figure
    bbox = ax.get_window_extent(renderer)
    w_pt = bbox.width / fig.dpi * 72.0
    h_pt = bbox.height / fig.dpi * 72.0
    ax.set_xlim(0, w_pt)
    ax.set_ylim(h_pt, 0)
    _bare(ax)

    # Lay out with measured text widths, not a character-count estimate.
    artists = []
    for (word, _), size in zip(top, sizes):
        t = float((size - TERM_PT_MIN) / (TERM_PT_MAX - TERM_PT_MIN))
        art = ax.text(0.0, 0.0, word, ha="left", va="center", fontsize=size,
                      color=_lightness_ramp(color, 0.35 + 0.65 * t),
                      fontweight="bold" if t > 0.60 else "normal")
        w = art.get_window_extent(renderer).width / fig.dpi * 72.0
        artists.append([art, size, w])

    pad_left = 2.0                       # clears the domain swatch rule
    gap = 3.0
    lines, cur, cur_w = [], [], 0.0
    for item in artists:
        need = item[2] + (gap if cur else 0.0)
        if cur and cur_w + need > w_pt - pad_left:
            lines.append(cur)
            cur, cur_w = [], 0.0
            need = item[2]
        cur.append(item)
        cur_w += need
    if cur:
        lines.append(cur)

    # Top-aligned block that may run TERM_SPILL_PT into the gap below the
    # tile but never into the next tile's title; whole lines that do not fit
    # are dropped (lowest-ranked terms go first).
    leads = [max(it[1] for it in ln) * 1.25 for ln in lines]
    limit = h_pt + TERM_SPILL_PT
    y = leads[0] / 2.0
    for ln, lead in zip(lines, leads):
        if y + lead / 2.0 > limit:
            for art, _, _ in ln:
                art.remove()
            continue
        x = pad_left
        for art, size, w in ln:
            art.set_position((x, y))
            art.set_clip_on(False)
            x += w + gap
        y += lead


def _draw_wordcloud(ax, weights: dict, color, renderer) -> None:
    """Single-hue horizontal word cloud rendered into the tile as a raster image."""
    from wordcloud import WordCloud

    if not weights:
        _bare(ax)
        return
    bbox = ax.get_window_extent(renderer)
    aspect = bbox.width / bbox.height
    px_h = 400
    px_w = int(round(px_h * aspect))
    # Word clouds are rendered in pixels and then scaled into the tile, so
    # convert the 5-7 pt text rule into pixel font limits.  WordCloud drops
    # any word that no longer fits above min_font_size, which is what keeps
    # the tile legible at print size.
    h_pt = bbox.height / ax.figure.dpi * 72.0
    px_per_pt = px_h / h_pt

    top = dict(sorted(weights.items(), key=lambda kv: -kv[1])[:TILE_MAX_WORDS])
    vmax = max(top.values())
    vmin = min(top.values())
    span = (vmax - vmin) or 1.0

    def color_func(word, **kwargs):
        t = (top.get(word, vmin) - vmin) / span
        r, g, b = _lightness_ramp(color, 0.30 + 0.70 * t)
        return int(r * 255), int(g * 255), int(b * 255)

    wc = WordCloud(
        width=px_w, height=px_h, background_color="white",
        max_words=TILE_MAX_WORDS, prefer_horizontal=1.0,
        color_func=color_func, relative_scaling=0.55,
        min_font_size=max(2, int(round(5.0 * px_per_pt))),
        max_font_size=int(round(8.0 * px_per_pt)),
        margin=4, random_state=42,
    ).generate_from_frequencies(top)

    ax.imshow(wc, interpolation="bilinear", rasterized=True)
    _bare(ax)


def panel_b(fig, data: dict, mode: str, renderer) -> None:
    df, intero = data["df"], data["intero"]
    gs = GridSpec(5, 4, figure=fig, width_ratios=[1.0, 1.85, 1.0, 1.85],
                  wspace=0.22, hspace=0.85, **_frac(B_RECT))

    tile_w = B_RECT[2] / 2.0
    tile_h = B_RECT[3] / 5.0
    xlim, ylim = _aspect_limits(df["umap_x"], df["umap_y"], tile_w * 0.30, tile_h * 0.62)

    sub = df.sample(n=min(60_000, len(df)), random_state=42)
    first_ax = None

    for k, domain in enumerate(DOMAIN_ORDER):
        row, col = k % 5, (k // 5) * 2
        ax_u = fig.add_subplot(gs[row, col])
        ax_v = fig.add_subplot(gs[row, col + 1])
        if first_ax is None:
            first_ax = ax_u

        ax_u.scatter(sub["umap_x"], sub["umap_y"], s=0.25, alpha=0.10,
                     c=INK_FAINT, linewidths=0, rasterized=True)
        m = df["intero_domain"] == domain
        ax_u.scatter(df.loc[m, "umap_x"], df.loc[m, "umap_y"], s=0.55, alpha=0.40,
                     c=DOMAIN_COLORS[domain], linewidths=0, rasterized=True)
        ax_u.set_xlim(*xlim)
        ax_u.set_ylim(*ylim)
        _bare(ax_u)

        n_topics = int((intero["domain"] == domain).sum())
        n_sent = int(m.sum())
        ax_u.text(0.0, 1.55, DOMAIN_LABELS.get(domain, domain),
                  transform=ax_u.transAxes, ha="left", va="top",
                  fontsize=FONT_SIZE_TICK, fontweight="bold", color=INK)
        ax_u.text(0.0, 1.55, f"\n{n_topics} topics · {n_sent:,} sentences",
                  transform=ax_u.transAxes, ha="left", va="top",
                  fontsize=FONT_SIZE_TICK, color=INK_LIGHT)

        weights = domain_word_weights(intero, domain)
        if mode == "wordcloud":
            _draw_wordcloud(ax_v, weights, DOMAIN_COLORS[domain], renderer)
        else:
            ax_v.add_patch(Rectangle((-0.035, 0.10), 0.012, 0.80,
                                     transform=ax_v.transAxes,
                                     color=DOMAIN_COLORS[domain], clip_on=False))
            _draw_wordmark(ax_v, weights, DOMAIN_COLORS[domain], renderer)

    panel_label(first_ax, "b", dx_mm=-4.5, dy_mm=4.0)


# ---------------------------------------------------------------------------
# Panel c: prevalence bars segmented by topic
# ---------------------------------------------------------------------------

def panel_c(fig, data: dict) -> None:
    gs = GridSpec(1, 1, figure=fig, **_frac(C_RECT))
    ax = fig.add_subplot(gs[0, 0])
    intero = data["intero"]

    totals = intero.groupby("domain")["count"].sum().sort_values(ascending=False)
    order = totals.index.tolist()

    for i, domain in enumerate(order):
        rows = intero[intero["domain"] == domain].sort_values("count", ascending=False)
        base = DOMAIN_COLORS[domain]
        left = 0.0
        n = len(rows)
        for j, (_, r) in enumerate(rows.iterrows()):
            frac = 1.0 - 0.62 * (j / max(n - 1, 1))
            w = r["count"] / 1000.0
            ax.barh(i, w, left=left, height=0.66, color=_lighten(base, frac),
                    edgecolor="white", linewidth=0.3, zorder=3)
            left += w
        ax.text(left + totals.max() / 1000.0 * 0.015, i, f"{n} topics",
                va="center", ha="left", fontsize=FONT_SIZE_TICK, color=INK_LIGHT)

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([DOMAIN_LABELS_SHORT.get(d, d) for d in order],
                       fontsize=FONT_SIZE_TICK)
    ax.invert_yaxis()
    ax.set_xlim(0, totals.max() / 1000.0 * 1.16)
    ax.set_xlabel("Sentences (thousands)", fontsize=FONT_SIZE_TICK)
    ax.tick_params(axis="both", length=2, pad=1.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    panel_label(ax, "c", dx_mm=-18.0, dy_mm=1.0)


# ---------------------------------------------------------------------------
# Panel d: the reduction as a three-column flow
# ---------------------------------------------------------------------------

def _band(ax, x0, x1, y0a, y1a, y0b, y1b, color, alpha=0.55):
    """Bezier ribbon from segment [y0a, y1a] at x0 to [y0b, y1b] at x1."""
    xm0, xm1 = x0 + (x1 - x0) * 0.42, x0 + (x1 - x0) * 0.58
    verts = [(x0, y0a), (xm0, y0a), (xm1, y0b), (x1, y0b),
             (x1, y1b), (xm1, y1b), (xm0, y1a), (x0, y1a), (x0, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, alpha=alpha,
                           edgecolor="none", zorder=2))


def panel_d(fig, data: dict) -> None:
    gs = GridSpec(1, 1, figure=fig, **_frac(D_RECT))
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _bare(ax)
    ax.set_facecolor("none")

    intero = data["intero"]
    cfg = data["config"]
    c = data["computed"]

    pre = cfg["domain_counts"]                       # per-domain topics before merging
    post = intero["domain"].value_counts().to_dict()  # after merging
    n_non = c["n_topics_non_interoceptive"]
    n_raw, n_red, n_keep = (c["n_topics_raw"], c["n_topics_reduced"],
                            c["n_topics_interoceptive"])

    scale = 0.62 / n_raw            # topics -> axes height
    x_cols = [0.085, 0.40, 0.715]
    bar_w = 0.035
    gap3 = 0.045                    # gap between kept and dropped in column 3
    top1 = 0.5 + n_raw * scale / 2
    top2 = 0.5 + n_red * scale / 2
    top3 = 0.5 + (n_red * scale + gap3) / 2

    # stacked segment extents, measured downward from each column's top
    seg1, seg2, seg3 = {}, {}, {}
    y = top1
    for d in DOMAIN_ORDER:
        h = pre[d] * scale
        seg1[d] = (y - h, y)
        y -= h
    seg1["non"] = (y - n_non * scale, y)

    y = top2
    for d in DOMAIN_ORDER:
        h = post[d] * scale
        seg2[d] = (y - h, y)
        y -= h
    seg2["non"] = (y - n_non * scale, y)

    y = top3
    for d in DOMAIN_ORDER:
        h = post[d] * scale
        seg3[d] = (y - h, y)
        y -= h
    y -= gap3
    seg3["non"] = (y - n_non * scale, y)

    def col_bar(x, seg, key, color):
        lo, hi = seg[key]
        ax.add_patch(Rectangle((x - bar_w / 2, lo), bar_w, hi - lo,
                               facecolor=color, edgecolor="white",
                               linewidth=0.3, zorder=4))

    for d in DOMAIN_ORDER:
        col = DOMAIN_COLORS[d]
        for x, seg in zip(x_cols, (seg1, seg2, seg3)):
            col_bar(x, seg, d, col)
        _band(ax, x_cols[0] + bar_w / 2, x_cols[1] - bar_w / 2,
              seg1[d][0], seg1[d][1], seg2[d][0], seg2[d][1], col, alpha=0.45)
        _band(ax, x_cols[1] + bar_w / 2, x_cols[2] - bar_w / 2,
              seg2[d][0], seg2[d][1], seg3[d][0], seg3[d][1], col, alpha=0.45)

    for x, seg in zip(x_cols, (seg1, seg2, seg3)):
        col_bar(x, seg, "non", INK_FAINT)
    _band(ax, x_cols[0] + bar_w / 2, x_cols[1] - bar_w / 2,
          seg1["non"][0], seg1["non"][1], seg2["non"][0], seg2["non"][1],
          INK_FAINT, alpha=0.55)
    _band(ax, x_cols[1] + bar_w / 2, x_cols[2] - bar_w / 2,
          seg2["non"][0], seg2["non"][1], seg3["non"][0], seg3["non"][1],
          INK_FAINT, alpha=0.55)

    # column headers: count above, one-line description below it, both clear
    # of the column top
    heads = [(x_cols[0], top1, f"{n_raw}", "BERTopic topics"),
             (x_cols[1], top2, f"{n_red}", "after LLM merge"),
             (x_cols[2], top3, f"{n_keep} + {n_non}", "curated")]
    for x, top, big, sub in heads:
        ax.text(x, top + 0.020, sub, ha="center", va="bottom",
                fontsize=FONT_SIZE_TICK, color=INK_LIGHT)
        ax.text(x, top + 0.075, big, ha="center", va="bottom",
                fontsize=FONT_SIZE_TICK, fontweight="bold", color=INK)

    # right-hand outcome labels
    lo, hi = seg3[DOMAIN_ORDER[0]][1], seg3[DOMAIN_ORDER[-1]][0]
    ax.text(x_cols[2] + bar_w, (lo + hi) / 2,
            f"{n_keep} interoceptive\ntopics kept\n({c['n_domains']} domains)",
            ha="left", va="center", fontsize=FONT_SIZE_TICK, color=INK,
            linespacing=1.3)
    lo_n, hi_n = seg3["non"]
    ax.text(x_cols[2] + bar_w, (lo_n + hi_n) / 2,
            f"{n_non} non-interoceptive\ntopics excluded\nfrom domain shares",
            ha="left", va="center", fontsize=FONT_SIZE_TICK, color=INK_LIGHT,
            linespacing=1.3)

    panel_label(ax, "d", dx_mm=-4.0, dy_mm=-2.0)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def build_figure(data: dict, mode: str):
    apply_manuscript_style()
    fig = plt.figure(figsize=(mm(FIG_W_MM), mm(FIG_H_MM)))
    renderer = fig.canvas.get_renderer()

    panel_a(fig, data)
    panel_b(fig, data, mode, renderer)
    panel_c(fig, data)
    panel_d(fig, data)
    return fig


def write_legend(data: dict, out_dir: Path) -> Path:
    """Draft Nature-style legend; every count formatted from the data at run time."""
    c = data["computed"]
    df, intero = data["df"], data["intero"]
    n_col = int(df["intero_domain"].isin(DOMAIN_ORDER).sum())
    n_grey = c["n_non_outlier_sentences"] - n_col
    totals = intero.groupby("domain")["count"].sum().sort_values(ascending=False)
    top3 = ", ".join(
        f"{DOMAIN_LABELS[d].lower()} ({totals[d] / 1000:.1f}k)" for d in totals.index[:3]
    )
    n_pre_intero = sum(data["config"]["domain_counts"][d] for d in DOMAIN_ORDER)

    text = f"""# Figure 2 -- The interoceptive landscape (draft legend)

<!-- Generated by the Fig. 2 script; counts are formatted from the results
files at render time and asserted against the numbers registry. Do not edit by
hand. -->

**Interoceptive language is structured: {c['n_topics_interoceptive']} topics in \
{c['n_domains']} body-system domains.**
**a**, UMAP of all {c['n_sentences_in_topic_model']:,} sentences entering topic \
modelling; {c['n_non_outlier_sentences']:,} received a topic assignment \
({c['n_topics_reduced']} topics). Of these, {n_col:,} fall in the \
{c['n_topics_interoceptive']} interoceptive topics and are coloured by domain, \
while {n_grey:,} sentences in non-interoceptive topics and \
{c['n_outlier_sentences']:,} sentences HDBSCAN left unassigned \
({c['pct_outlier_sentences']:.0f}% of the {c['n_sentences_in_topic_model']:,} \
sentences entering the topic model) are drawn in pale grey. Domain names are set \
directly on the map rather than in a legend: each name marks the density peak of \
the largest connected high-density component of that domain's points (smoothed \
two-dimensional histogram, 80 bins, Gaussian sigma 2.5 bins, component threshold \
15% of the maximum), so the label sits on the bulk of the domain rather than on a \
small satellite cluster; overlapping names were then separated by bounding-box \
repulsion. Axes are arbitrary UMAP coordinates.
**b**, One tile per domain: the domain's sentences highlighted on the same UMAP \
(all other points grey), with the domain's characteristic vocabulary. Terms are \
the highest-weighted words of the domain's topics, aggregating each word's \
c-TF-IDF score weighted by the sentence count of the topic it comes from; term \
size encodes that aggregated weight (6 to 7 pt; up to eight terms, as many as fit the tile), and lightness within the single \
domain hue carries the same ranking. Each concept is shown once: a word is \
dropped when a shown two-word term contains it, and inflections are merged \
(for example sweat, sweating and sweaty), the merged term keeping the highest \
weight of its forms. Tile subtitles give the number of topics and sentences in \
the domain.
**c**, Sentences per domain, each bar segmented into its constituent topics \
(segments ordered by size, lightening with rank); the number of topics is printed \
at the end of each bar. The three largest domains are {top3} sentences.
**d**, LLM-guided topic curation. BERTopic returned \
{c['n_topics_raw']} topics; within-domain merging by the LLM reduced the \
{n_pre_intero} interoceptive topics to {c['n_topics_interoceptive']}, leaving \
{c['n_topics_reduced']} topics in total, of which \
{c['n_topics_interoceptive']} interoceptive topics in {c['n_domains']} domains \
were kept as domain numerators and {c['n_topics_non_interoceptive']} non-interoceptive topics (drug \
identity, route, dose, timing, setting) were excluded from the domain shares \
but remained in their denominator. Ribbon heights are \
proportional to topic counts and coloured by domain, matching **c**.
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "fig2_legend.md"
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tiles", choices=["wordcloud", "terms", "both"],
                    default="both", help="vocabulary rendering for panel b")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    print("Loading Fig 2 data ...")
    data = load_data()

    modes = ["wordcloud", "terms"] if args.tiles == "both" else [args.tiles]
    for mode in modes:
        print(f"Rendering fig2 ({mode}) ...")
        fig = build_figure(data, mode)
        stem = args.out_dir / f"fig2_{mode}"
        for p in save_manuscript_figure(fig, stem):
            print(f"  wrote {p}  ({p.stat().st_size / 1e6:.2f} MB)")
        plt.close(fig)

    print(f"  wrote {write_legend(data, args.out_dir)}")


if __name__ == "__main__":
    main()
