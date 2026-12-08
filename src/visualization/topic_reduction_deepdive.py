"""
Deep-dive visualizations for LLM-guided topic reduction results.

Generates 8 publication-quality figure pairs (PNG + PDF) exploring the
domain-guided merge process, topic structure, and interoceptive domains.

Usage:
    .venv/Scripts/python.exe src/visualization/topic_reduction_deepdive.py
"""

import json
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import (  # noqa: E402
    DOMAIN_COLORS,
    DOMAIN_LABELS,
    DRUG_CLASS_COLORS,
    INTERO_DOMAINS,
    apply_figure_style,
)
# The cross-tab panels plot the catch-all class too, so use the ..._ALL order.
from src.core.style import DRUG_CLASS_ORDER_ALL as DRUG_CLASS_ORDER  # noqa: E402
from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
apply_figure_style()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
INPUT_DIR = _root / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
PARENT_DIR = _root / "results" / "topic_analysis" / "pos-repr"
OUTPUT_DIR = INPUT_DIR / "deepdive"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data() -> dict:
    """Load all data artifacts needed for deep-dive figures."""
    data = {}

    path = INPUT_DIR / "sentences_with_topics.parquet"
    # Report-level class.  "Excluded" rows stay for the class-independent domain
    # and UMAP figures; every class panel indexes by DRUG_CLASS_ORDER, so they
    # never enter a class output.
    data["df"] = apply_report_classes(pd.read_parquet(path), drop_excluded=False)
    print(f"  Loaded {len(data['df']):,} sentences")

    path = INPUT_DIR / "topic_summary.csv"
    data["topic_summary"] = pd.read_csv(path)
    print(f"  Loaded post-merge topic summary: {len(data['topic_summary'])} topics")

    path = PARENT_DIR / "topic_summary.csv"
    data["pre_summary"] = pd.read_csv(path)
    print(f"  Loaded pre-merge topic summary: {len(data['pre_summary'])} topics")

    path = INPUT_DIR / "reduction_config.json"
    with open(path) as f:
        data["config"] = json.load(f)
    print(f"  Loaded reduction config")

    # Topic embeddings (safetensors)
    emb_path = INPUT_DIR / "topic_model" / "topic_embeddings.safetensors"
    if emb_path.exists():
        from safetensors.numpy import load_file
        tensors = load_file(str(emb_path))
        # safetensors stores as a dict; the key is typically "weight"
        key = list(tensors.keys())[0]
        data["topic_embeddings"] = tensors[key]
        print(f"  Loaded topic embeddings: {data['topic_embeddings'].shape}")
    else:
        data["topic_embeddings"] = None
        print(f"  Topic embeddings not found, skipping network similarity edges")

    # Drug class proportions
    path = INPUT_DIR / "drug_class_topic_proportions.csv"
    if path.exists():
        data["drug_proportions"] = pd.read_csv(path, index_col=0)
    else:
        data["drug_proportions"] = None

    return data


def _save_fig(fig, path_stem: Path, dpi: int = 300):
    """Save a matplotlib figure as PNG and PDF."""
    for fmt in ["png", "pdf"]:
        fig.savefig(
            f"{path_stem}.{fmt}",
            dpi=dpi, bbox_inches="tight", facecolor="white",
        )
    print(f"  Saved {path_stem.name}.png/pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 1: UMAP by Domain
# ---------------------------------------------------------------------------

def fig1_umap_by_domain(data: dict, output_dir: Path):
    """Full UMAP scatter colored by interoceptive domain."""
    print("Creating fig1_umap_by_domain ...")

    df = data["df"].copy()

    # Subsample to ~50K for performance
    if len(df) > 50_000:
        df = df.sample(n=50_000, random_state=42).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(14, 10))

    # Plot outliers first (intero_domain == "")
    mask_outlier = df["intero_domain"] == ""
    if mask_outlier.sum() > 0:
        ax.scatter(
            df.loc[mask_outlier, "umap_x"], df.loc[mask_outlier, "umap_y"],
            s=0.8, alpha=0.08, c="#dddddd", rasterized=True, label=None,
        )

    # Plot non_interoceptive
    mask_non = df["intero_domain"] == "non_interoceptive"
    if mask_non.sum() > 0:
        ax.scatter(
            df.loc[mask_non, "umap_x"], df.loc[mask_non, "umap_y"],
            s=0.8, alpha=0.12, c="#aaaaaa", rasterized=True,
            label=f"Non-interoceptive (n={mask_non.sum():,})",
        )

    # Plot each domain
    for domain in INTERO_DOMAINS:
        mask = df["intero_domain"] == domain
        n = mask.sum()
        if n == 0:
            continue
        color = DOMAIN_COLORS[domain]
        label_text = DOMAIN_LABELS.get(domain, domain)
        ax.scatter(
            df.loc[mask, "umap_x"], df.loc[mask, "umap_y"],
            s=0.8, alpha=0.35, c=color, rasterized=True,
            label=f"{label_text} (n={n:,})",
        )

    # Add outlier count to legend manually
    n_outlier = (data["df"]["intero_domain"] == "").sum()
    ax.scatter([], [], s=10, c="#dddddd", label=f"Outlier (n={n_outlier:,})")

    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)
    ax.set_title(
        "UMAP of Interoceptive Sentences by Domain",
        fontsize=14, fontweight="bold", pad=15,
    )

    legend = ax.legend(
        fontsize=9, markerscale=6, loc="upper left",
        bbox_to_anchor=(1.01, 1.0), frameon=True, fancybox=False,
        edgecolor="#cccccc",
    )
    legend.get_frame().set_linewidth(0.5)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig1_umap_by_domain")


# ---------------------------------------------------------------------------
# Fig 2: UMAP Domain Small Multiples
# ---------------------------------------------------------------------------

def fig2_umap_domain_multiples(data: dict, output_dir: Path):
    """2x5 grid: each panel highlights one interoceptive domain."""
    print("Creating fig2_umap_domain_multiples ...")

    df = data["df"].copy()

    # Subsample for performance
    if len(df) > 50_000:
        df = df.sample(n=50_000, random_state=42).reset_index(drop=True)

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()

    xlim = (df["umap_x"].quantile(0.001), df["umap_x"].quantile(0.999))
    ylim = (df["umap_y"].quantile(0.001), df["umap_y"].quantile(0.999))

    for idx, domain in enumerate(INTERO_DOMAINS):
        ax = axes[idx]
        mask = df["intero_domain"] == domain
        n = mask.sum()

        # Background: all sentences in light gray
        ax.scatter(
            df["umap_x"], df["umap_y"],
            s=0.3, alpha=0.05, c="#dddddd", rasterized=True,
        )

        # Foreground: domain sentences highlighted
        if n > 0:
            color = DOMAIN_COLORS[domain]
            ax.scatter(
                df.loc[mask, "umap_x"], df.loc[mask, "umap_y"],
                s=1.0, alpha=0.4, c=color, rasterized=True,
            )

        label_text = DOMAIN_LABELS.get(domain, domain)
        ax.set_title(f"{label_text}\n(n={n:,})", fontsize=10, fontweight="bold",
                     color=DOMAIN_COLORS[domain])
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "UMAP — Interoceptive Domains Highlighted",
        fontsize=14, fontweight="bold", y=1.02,
    )

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig2_umap_domain_multiples")


# ---------------------------------------------------------------------------
# Fig 3: Domain-Topic Bubble Chart
# ---------------------------------------------------------------------------

def fig3_domain_topic_bubbles(data: dict, output_dir: Path):
    """Bubble chart of interoceptive topics grouped by domain."""
    print("Creating fig3_domain_topic_bubbles ...")

    summary = data["topic_summary"]

    intero = summary[
        (summary["topic_id"] != -1) &
        (summary["domain"].isin(INTERO_DOMAINS))
    ].copy()

    if len(intero) == 0:
        print("  No interoceptive topics found, skipping.")
        return

    # Sort domains by total sentence count (largest at top)
    domain_totals = intero.groupby("domain")["count"].sum().sort_values(ascending=False)
    domains_ordered = domain_totals.index.tolist()

    max_topics = max(
        len(intero[intero["domain"] == d]) for d in domains_ordered
    )
    fig, ax = plt.subplots(figsize=(max(18, max_topics * 0.9 + 4), 10))

    # Size scaling: map counts to bubble areas
    all_counts = intero["count"].values
    max_count = all_counts.max()
    min_area, max_area = 40, 1400

    for row_idx, domain in enumerate(domains_ordered):
        domain_topics = intero[intero["domain"] == domain].sort_values(
            "count", ascending=False
        )
        color = DOMAIN_COLORS[domain]

        for col_idx, (_, row) in enumerate(domain_topics.iterrows()):
            count = int(row["count"])
            area = min_area + (count / max_count) * (max_area - min_area)

            x = col_idx
            y = row_idx

            ax.scatter(
                x, y, s=area, c=color, alpha=0.75,
                edgecolors="#333333", linewidths=0.5, zorder=3,
            )

            # Label every bubble — scale font and word count by bubble size
            words = str(row["top_words"])
            word_list = words.split(", ")
            if count > max_count * 0.15:
                short = ", ".join(word_list[:2])
                fs = 6.5
            elif count > max_count * 0.04:
                short = ", ".join(word_list[:2])
                fs = 5.5
            else:
                short = word_list[0] if word_list else ""
                fs = 5.0

            label = f"{short}\n({count:,})"
            ax.annotate(
                label, (x, y),
                textcoords="offset points",
                xytext=(0, -np.sqrt(area) / 2 - 8),
                ha="center", va="top", fontsize=fs,
                color="#333333",
            )

    # Y-axis: domain labels
    ax.set_yticks(range(len(domains_ordered)))
    ax.set_yticklabels(
        [f"{DOMAIN_LABELS.get(d, d)}  ({domain_totals[d]:,})"
         for d in domains_ordered],
        fontsize=10,
    )

    # X-axis: topic rank
    ax.set_xlim(-0.8, max_topics - 0.2)
    ax.set_xlabel("Topic rank within domain (by sentence count)", fontsize=11)

    ax.set_title(
        "Interoceptive Topics by Domain\n"
        "(bubble size = sentence count)",
        fontsize=14, fontweight="bold", pad=15,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.invert_yaxis()

    # Size legend
    for ref_count, ref_label in [(500, "500"), (2000, "2K"), (5000, "5K")]:
        ref_area = min_area + (ref_count / max_count) * (max_area - min_area)
        ax.scatter([], [], s=ref_area, c="#cccccc", edgecolors="#333333",
                   linewidths=0.5, label=f"{ref_label} sentences")

    legend = ax.legend(
        fontsize=9, loc="lower right", frameon=True,
        fancybox=False, edgecolor="#cccccc", title="Bubble size",
        title_fontsize=9,
    )
    legend.get_frame().set_linewidth(0.5)

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig3_domain_topic_bubbles")


# ---------------------------------------------------------------------------
# Fig 4: Domain Composition Bars
# ---------------------------------------------------------------------------

def fig4_domain_composition(data: dict, output_dir: Path):
    """Horizontal bars per domain, subdivided by individual topics."""
    print("Creating fig4_domain_composition ...")

    summary = data["topic_summary"]

    # Interoceptive topics only
    intero = summary[
        (summary["topic_id"] != -1) &
        (summary["domain"].isin(INTERO_DOMAINS))
    ].copy()

    if len(intero) == 0:
        print("  No interoceptive topics found, skipping.")
        return

    # Group by domain, sorted by total count
    domain_totals = intero.groupby("domain")["count"].sum().sort_values(ascending=True)
    domains_ordered = domain_totals.index.tolist()

    fig, ax = plt.subplots(figsize=(14, 8))

    for i, domain in enumerate(domains_ordered):
        domain_topics = intero[intero["domain"] == domain].sort_values("count", ascending=False)
        base_color = DOMAIN_COLORS[domain]

        # Create color gradient within domain
        base_rgb = mcolors.to_rgb(base_color)
        n_topics = len(domain_topics)

        left = 0
        annotation_slots = []
        for j, (_, row) in enumerate(domain_topics.iterrows()):
            # Lighten color progressively for smaller topics
            frac = 0.3 + 0.7 * (1 - j / max(n_topics, 1))
            r = base_rgb[0] * frac + (1 - frac)
            g = base_rgb[1] * frac + (1 - frac)
            b = base_rgb[2] * frac + (1 - frac)

            width = row["count"]
            ax.barh(i, width, left=left, height=0.7,
                    color=(r, g, b), edgecolor="white", linewidth=0.3)
            annotation_slots.append((left, width, row))
            left += width

        # Annotate top 2 topics per domain — only if segment is wide enough
        min_width_for_text = domain_totals[domain] * 0.12
        for k, (slot_left, slot_width, row) in enumerate(annotation_slots[:2]):
            if slot_width < min_width_for_text:
                continue
            words = str(row["top_words"])
            short_words = ", ".join(words.split(", ")[:2])
            ax.text(
                slot_left + slot_width / 2, i,
                short_words, ha="center", va="center",
                fontsize=6.5, color="white", fontweight="bold",
                clip_on=True,
            )

    # Labels
    domain_labels = [f"{DOMAIN_LABELS.get(d, d)} ({domain_totals[d]:,})" for d in domains_ordered]
    ax.set_yticks(range(len(domains_ordered)))
    ax.set_yticklabels(domain_labels, fontsize=10)
    ax.set_xlabel("Number of Sentences", fontsize=11)
    ax.set_title(
        "Domain Composition — Topics Within Each Interoceptive Domain",
        fontsize=14, fontweight="bold", pad=15,
    )

    # Topic count annotation on right
    for i, domain in enumerate(domains_ordered):
        n_topics = len(intero[intero["domain"] == domain])
        ax.text(
            domain_totals[domain] + domain_totals.max() * 0.01, i,
            f"{n_topics} topics", va="center", fontsize=8, color="#666666",
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig4_domain_composition")


# ---------------------------------------------------------------------------
# Fig 5: Word Clouds per Domain
# ---------------------------------------------------------------------------

def fig5_word_clouds(data: dict, output_dir: Path):
    """2x5 grid of word clouds, one per interoceptive domain."""
    print("Creating fig5_word_clouds ...")

    try:
        from wordcloud import WordCloud
    except ImportError:
        print("  wordcloud not installed — run: pip install wordcloud")
        print("  Skipping fig5_word_clouds.")
        return

    summary = data["topic_summary"]

    intero = summary[
        (summary["topic_id"] != -1) &
        (summary["domain"].isin(INTERO_DOMAINS))
    ].copy()

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()

    for idx, domain in enumerate(INTERO_DOMAINS):
        ax = axes[idx]
        domain_topics = intero[intero["domain"] == domain]

        # Aggregate words weighted by topic sentence count
        word_weights = {}
        for _, row in domain_topics.iterrows():
            words_str = str(row["top_words"])
            scores_str = str(row["word_scores"])
            count = int(row["count"])

            words = [w.strip() for w in words_str.split(",")]
            try:
                scores = [float(s.strip()) for s in scores_str.split(",")]
            except (ValueError, AttributeError):
                scores = [1.0] * len(words)

            for w, s in zip(words, scores):
                if w:
                    word_weights[w] = word_weights.get(w, 0) + s * count

        if not word_weights:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=12, color="#999")
            ax.set_title(DOMAIN_LABELS.get(domain, domain), fontsize=10)
            ax.axis("off")
            continue

        # Generate word cloud with domain color
        base_color = DOMAIN_COLORS[domain]
        base_rgb = mcolors.to_rgb(base_color)
        base_hsv = mcolors.rgb_to_hsv(base_rgb)

        def color_func(word, font_size, position, orientation, random_state=None, **kwargs):
            # Vary saturation and value around the domain's hue
            rng = random_state or np.random.RandomState()
            h = base_hsv[0]
            s = max(0.3, min(1.0, base_hsv[1] + rng.uniform(-0.2, 0.1)))
            v = max(0.3, min(0.9, base_hsv[2] + rng.uniform(-0.2, 0.1)))
            rgb = mcolors.hsv_to_rgb([h, s, v])
            return tuple(int(c * 255) for c in rgb)

        wc = WordCloud(
            width=400, height=300,
            background_color="white",
            max_words=50,
            color_func=color_func,
            prefer_horizontal=0.7,
            # Seeded: WordCloud lays words out stochastically, so without a
            # fixed seed this figure differs on every run (2026-09 cleanup).
            random_state=42,
        ).generate_from_frequencies(word_weights)

        ax.imshow(wc, interpolation="bilinear")
        label_text = DOMAIN_LABELS.get(domain, domain)
        n = int(domain_topics["count"].sum())
        ax.set_title(f"{label_text}\n({n:,} sentences)", fontsize=10,
                     fontweight="bold", color=DOMAIN_COLORS[domain])
        ax.axis("off")

    fig.suptitle(
        "Word Clouds by Interoceptive Domain",
        fontsize=14, fontweight="bold", y=1.02,
    )

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig5_word_clouds")


# ---------------------------------------------------------------------------
# Fig 6: Exemplar Sentences
# ---------------------------------------------------------------------------

def fig6_exemplar_sentences(data: dict, output_dir: Path):
    """Table-figure showing 5 exemplar sentences per domain."""
    print("Creating fig6_exemplar_sentences ...")

    df = data["df"]

    fig, ax = plt.subplots(figsize=(16, 18))
    ax.axis("off")

    y = 0.98
    line_height = 0.009
    domain_gap = 0.012

    ax.text(0.5, y, "Exemplar Sentences by Interoceptive Domain",
            ha="center", va="top", fontsize=14, fontweight="bold",
            transform=ax.transAxes)
    y -= 0.03

    ax.text(0.5, y, "(short, representative sentences near domain centroid in UMAP space)",
            ha="center", va="top", fontsize=10, color="#666666",
            transform=ax.transAxes)
    y -= 0.025

    for domain in INTERO_DOMAINS:
        mask = df["intero_domain"] == domain
        domain_df = df[mask].copy()

        if len(domain_df) == 0:
            continue

        # Compute centroid in UMAP space
        cx = domain_df["umap_x"].mean()
        cy = domain_df["umap_y"].mean()

        # Distance to centroid
        domain_df = domain_df.assign(
            _dist=np.sqrt((domain_df["umap_x"].values - cx) ** 2 +
                          (domain_df["umap_y"].values - cy) ** 2),
            _slen=domain_df["sentence"].str.len(),
        )

        # Prefer sentences 20-110 chars (fully displayable, not fragments)
        short_candidates = domain_df[
            (domain_df["_slen"] >= 20) & (domain_df["_slen"] <= 110)
        ].nsmallest(50, "_dist")

        if len(short_candidates) >= 5:
            # From the closest short candidates, pick 5 diverse ones
            exemplars = short_candidates.head(5)
        else:
            # Fall back: closest to centroid regardless of length
            exemplars = domain_df.nsmallest(5, "_dist")

        label_text = DOMAIN_LABELS.get(domain, domain)
        color = DOMAIN_COLORS[domain]

        # Domain header
        ax.text(0.02, y, f"{label_text} ({len(domain_df):,} sentences)",
                ha="left", va="top", fontsize=11, fontweight="bold",
                color=color, transform=ax.transAxes)
        y -= line_height * 1.8

        # Exemplar sentences
        for i, (_, row) in enumerate(exemplars.iterrows()):
            sentence = str(row["sentence"]).strip()
            if len(sentence) > 115:
                sentence = sentence[:112] + "..."
            text = f"  {i+1}. {sentence}"
            ax.text(0.03, y, text,
                    ha="left", va="top", fontsize=8.5,
                    color="#333333", transform=ax.transAxes,
                    family="monospace")
            y -= line_height * 1.5

        y -= domain_gap

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig6_exemplar_sentences")


# ---------------------------------------------------------------------------
# Fig 7: Merge Flow Diagram
# ---------------------------------------------------------------------------

def fig7_domain_topic_inventory(data: dict, output_dir: Path):
    """Clean listing of all topics organized by interoceptive domain."""
    print("Creating fig7_domain_topic_inventory ...")

    summary = data["topic_summary"]
    config = data["config"]
    merge_groups = config.get("domain_merge_groups", {})

    intero = summary[
        (summary["topic_id"] != -1) &
        (summary["domain"].isin(INTERO_DOMAINS))
    ].copy()

    if len(intero) == 0:
        print("  No interoceptive topics found, skipping.")
        return

    # Sort domains by total count
    domain_totals = intero.groupby("domain")["count"].sum().sort_values(ascending=False)
    domains_ordered = domain_totals.index.tolist()

    # Count how many rows we need
    total_rows = 0
    for domain in domains_ordered:
        n_topics = len(intero[intero["domain"] == domain])
        total_rows += 1 + n_topics  # header + topics

    fig_height = max(12, total_rows * 0.3 + 3)
    fig, ax = plt.subplots(figsize=(14, fig_height))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Title
    y = 0.99
    row_h = 0.98 / (total_rows + 4)

    ax.text(0.5, y, "Interoceptive Topic Inventory by Domain",
            ha="center", va="top", fontsize=14, fontweight="bold",
            transform=ax.transAxes)
    y -= row_h * 2

    # Column headers
    ax.text(0.03, y, "Topic", ha="left", va="top", fontsize=9,
            fontweight="bold", color="#666666", transform=ax.transAxes)
    ax.text(0.42, y, "Top Keywords", ha="left", va="top", fontsize=9,
            fontweight="bold", color="#666666", transform=ax.transAxes)
    ax.text(0.85, y, "Sentences", ha="right", va="top", fontsize=9,
            fontweight="bold", color="#666666", transform=ax.transAxes)
    ax.text(0.95, y, "Merged", ha="center", va="top", fontsize=9,
            fontweight="bold", color="#666666", transform=ax.transAxes)
    y -= row_h * 0.6

    # Separator line (use plot in axes coords)
    ax.plot([0.02, 0.98], [y, y], color="#cccccc", linewidth=0.5,
            transform=ax.transAxes, clip_on=False)
    y -= row_h * 0.5

    # Build merge lookup: which post-merge topics absorbed others
    merged_into = {}  # surviving_id -> number of topics merged
    for domain, groups in merge_groups.items():
        for group in groups:
            surviving = min(group)
            merged_into[surviving] = len(group)

    for domain in domains_ordered:
        color = DOMAIN_COLORS[domain]
        label_text = DOMAIN_LABELS.get(domain, domain)
        domain_topics = intero[intero["domain"] == domain].sort_values(
            "count", ascending=False
        )
        n_topics = len(domain_topics)
        total = int(domain_totals[domain])

        # Domain header with background
        from matplotlib.patches import FancyBboxPatch
        import matplotlib.transforms as mtransforms
        bbox = mtransforms.Bbox([[0.02, y - row_h * 0.1], [0.98, y + row_h * 0.6]])
        rect = plt.Rectangle(
            (0.02, y - row_h * 0.1), 0.96, row_h * 0.7,
            facecolor=mcolors.to_rgba(color, 0.1), edgecolor="none",
            transform=ax.transAxes, clip_on=False,
        )
        ax.add_patch(rect)
        ax.text(0.03, y, f"{label_text}", ha="left", va="top",
                fontsize=11, fontweight="bold", color=color,
                transform=ax.transAxes)
        ax.text(0.85, y, f"{total:,}", ha="right", va="top",
                fontsize=10, fontweight="bold", color=color,
                transform=ax.transAxes)
        ax.text(0.95, y, f"{n_topics} topics", ha="center", va="top",
                fontsize=8, color="#888888", transform=ax.transAxes)
        y -= row_h * 1.1

        # Individual topics
        for _, row in domain_topics.iterrows():
            tid = int(row["topic_id"])
            count = int(row["count"])
            words = str(row["top_words"])
            keywords = ", ".join(words.split(", ")[:5])

            ax.text(0.05, y, f"#{tid}", ha="left", va="top",
                    fontsize=8.5, color="#555555", transform=ax.transAxes)
            ax.text(0.42, y, keywords, ha="left", va="top",
                    fontsize=8.5, color="#333333", transform=ax.transAxes,
                    style="italic")
            ax.text(0.85, y, f"{count:,}", ha="right", va="top",
                    fontsize=8.5, color="#555555", transform=ax.transAxes)

            n_merged = merged_into.get(tid, 0)
            if n_merged > 1:
                ax.text(0.95, y, f"{n_merged}\u2192 1", ha="center", va="top",
                        fontsize=7.5, color=color, fontweight="bold",
                        transform=ax.transAxes)

            # Size indicator bar
            bar_width = (count / domain_totals.max()) * 0.3
            bar_rect = plt.Rectangle(
                (0.05, y - row_h * 0.35), bar_width, row_h * 0.25,
                facecolor=mcolors.to_rgba(color, 0.3), edgecolor="none",
                transform=ax.transAxes, clip_on=False,
            )
            ax.add_patch(bar_rect)

            y -= row_h

        # Gap between domains
        y -= row_h * 0.3

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig7_domain_topic_inventory")


# ---------------------------------------------------------------------------
# Fig 8: Domain Summary Dashboard
# ---------------------------------------------------------------------------

def fig8_domain_dashboard(data: dict, output_dir: Path):
    """2x2 dashboard: counts, heatmap, pre/post merge bars, keywords."""
    print("Creating fig8_domain_dashboard ...")

    summary = data["topic_summary"]
    pre_summary = data["pre_summary"]
    config = data["config"]
    df = data["df"]

    intero = summary[
        (summary["topic_id"] != -1) &
        (summary["domain"].isin(INTERO_DOMAINS))
    ].copy()

    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    # --- Panel A: Domain sentence counts (horizontal bar) ---
    ax_a = fig.add_subplot(gs[0, 0])

    domain_counts = intero.groupby("domain")["count"].sum().reindex(INTERO_DOMAINS).fillna(0)
    domain_counts_sorted = domain_counts.sort_values(ascending=True)

    colors_a = [DOMAIN_COLORS.get(d, "#808080") for d in domain_counts_sorted.index]
    labels_a = [DOMAIN_LABELS.get(d, d) for d in domain_counts_sorted.index]

    bars = ax_a.barh(range(len(domain_counts_sorted)), domain_counts_sorted.values,
                     color=colors_a, edgecolor="#333333", linewidth=0.5, alpha=0.85)
    ax_a.set_yticks(range(len(labels_a)))
    ax_a.set_yticklabels(labels_a, fontsize=9)
    ax_a.set_xlabel("Sentences", fontsize=10)
    ax_a.set_title("A. Sentences per Domain", fontsize=12, fontweight="bold", loc="left")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    for bar, val in zip(bars, domain_counts_sorted.values):
        ax_a.text(bar.get_width() + domain_counts_sorted.max() * 0.01,
                  bar.get_y() + bar.get_height() / 2,
                  f"{int(val):,}", va="center", fontsize=8, color="#555555")

    # --- Panel B: Domain x drug class heatmap ---
    ax_b = fig.add_subplot(gs[0, 1])

    # Compute proportions: for each drug class, what fraction goes to each domain
    cross = pd.crosstab(
        df.loc[df["intero_domain"].isin(INTERO_DOMAINS), "drug_class"],
        df.loc[df["intero_domain"].isin(INTERO_DOMAINS), "intero_domain"],
    )

    # Normalize by drug class (row)
    cross_norm = cross.div(cross.sum(axis=1), axis=0)

    # Reorder
    drug_order = [d for d in DRUG_CLASS_ORDER if d in cross_norm.index]
    domain_order = [d for d in INTERO_DOMAINS if d in cross_norm.columns]
    cross_norm = cross_norm.reindex(index=drug_order, columns=domain_order).fillna(0)

    im = ax_b.imshow(cross_norm.values, cmap="YlOrRd", aspect="auto")

    ax_b.set_xticks(range(len(domain_order)))
    ax_b.set_xticklabels([DOMAIN_LABELS.get(d, d) for d in domain_order],
                         rotation=45, ha="right", fontsize=8)
    ax_b.set_yticks(range(len(drug_order)))
    ax_b.set_yticklabels(drug_order, fontsize=9)

    # Cell values
    for i in range(cross_norm.shape[0]):
        for j in range(cross_norm.shape[1]):
            val = cross_norm.values[i, j]
            text_color = "white" if val > 0.15 else "black"
            ax_b.text(j, i, f"{val:.0%}", ha="center", va="center",
                      fontsize=7, color=text_color)

    cbar = plt.colorbar(im, ax=ax_b, shrink=0.8, pad=0.02)
    cbar.set_label("Proportion", fontsize=9)
    ax_b.set_title("B. Domain Distribution by Drug Class", fontsize=12,
                   fontweight="bold", loc="left")

    # --- Panel C: Topics per domain pre vs post merge ---
    ax_c = fig.add_subplot(gs[1, 0])

    domain_assignments = config.get("domain_assignments", {})

    # Pre-merge counts per domain
    pre_counts = {}
    for tid_str, domain in domain_assignments.items():
        if domain in INTERO_DOMAINS:
            pre_counts[domain] = pre_counts.get(domain, 0) + 1

    # Post-merge counts per domain
    post_counts = {}
    for domain in INTERO_DOMAINS:
        post_counts[domain] = len(intero[intero["domain"] == domain])

    x = np.arange(len(INTERO_DOMAINS))
    width = 0.35
    pre_vals = [pre_counts.get(d, 0) for d in INTERO_DOMAINS]
    post_vals = [post_counts.get(d, 0) for d in INTERO_DOMAINS]

    ax_c.bar(x - width / 2, pre_vals, width, label="Pre-merge",
             color="#bbbbbb", edgecolor="#333333", linewidth=0.5)
    ax_c.bar(x + width / 2, post_vals, width, label="Post-merge",
             color=[DOMAIN_COLORS.get(d, "#808080") for d in INTERO_DOMAINS],
             edgecolor="#333333", linewidth=0.5)

    ax_c.set_xticks(x)
    ax_c.set_xticklabels([DOMAIN_LABELS.get(d, d) for d in INTERO_DOMAINS],
                         rotation=45, ha="right", fontsize=8)
    ax_c.set_ylabel("Number of Topics", fontsize=10)
    ax_c.set_title("C. Topics per Domain: Pre vs Post Merge", fontsize=12,
                   fontweight="bold", loc="left")
    ax_c.legend(fontsize=9, frameon=True, fancybox=False, edgecolor="#cccccc")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # --- Panel D: Top 3 keywords per domain ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axis("off")
    ax_d.set_title("D. Top Keywords per Domain", fontsize=12,
                   fontweight="bold", loc="left")

    y_pos = 0.95
    for domain in INTERO_DOMAINS:
        domain_topics = intero[intero["domain"] == domain].nlargest(3, "count")
        label_text = DOMAIN_LABELS.get(domain, domain)
        color = DOMAIN_COLORS[domain]

        ax_d.text(0.02, y_pos, f"{label_text}:", fontsize=10, fontweight="bold",
                  color=color, transform=ax_d.transAxes, va="top")

        keywords_parts = []
        for _, row in domain_topics.iterrows():
            words = str(row["top_words"])
            top3 = ", ".join(words.split(", ")[:3])
            keywords_parts.append(top3)

        keywords_line = "  |  ".join(keywords_parts)
        ax_d.text(0.02, y_pos - 0.03, keywords_line, fontsize=8,
                  color="#444444", transform=ax_d.transAxes, va="top",
                  style="italic")

        y_pos -= 0.09

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig8_domain_dashboard")


# ---------------------------------------------------------------------------
# Composite A: Domain Landscape (UMAP multiples + word clouds)
# ---------------------------------------------------------------------------

def composite_a_domain_landscape(data: dict, output_dir: Path):
    """Top row: 5 UMAP domain panels, bottom row: 5 word clouds. 2 rows x 5 cols."""
    print("Creating composite_a_domain_landscape ...")

    try:
        from wordcloud import WordCloud
    except ImportError:
        print("  wordcloud not installed, skipping composite A.")
        return

    df = data["df"].copy()
    summary = data["topic_summary"]

    if len(df) > 50_000:
        df = df.sample(n=50_000, random_state=42).reset_index(drop=True)

    intero = summary[
        (summary["topic_id"] != -1) &
        (summary["domain"].isin(INTERO_DOMAINS))
    ].copy()

    # Top 5 domains by sentence count
    domain_totals = intero.groupby("domain")["count"].sum().sort_values(ascending=False)
    top5 = domain_totals.index[:5].tolist()

    fig, axes = plt.subplots(2, 5, figsize=(22, 9))

    xlim = (df["umap_x"].quantile(0.001), df["umap_x"].quantile(0.999))
    ylim = (df["umap_y"].quantile(0.001), df["umap_y"].quantile(0.999))

    # Row 1: UMAP panels
    for idx, domain in enumerate(top5):
        ax = axes[0, idx]
        mask = df["intero_domain"] == domain
        n = mask.sum()

        ax.scatter(df["umap_x"], df["umap_y"],
                   s=0.3, alpha=0.05, c="#dddddd", rasterized=True)
        if n > 0:
            ax.scatter(df.loc[mask, "umap_x"], df.loc[mask, "umap_y"],
                       s=1.0, alpha=0.4, c=DOMAIN_COLORS[domain], rasterized=True)

        label_text = DOMAIN_LABELS.get(domain, domain)
        ax.set_title(f"{label_text} (n={n:,})", fontsize=10, fontweight="bold",
                     color=DOMAIN_COLORS[domain])
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Row 2: Word clouds
    for idx, domain in enumerate(top5):
        ax = axes[1, idx]
        domain_topics = intero[intero["domain"] == domain]

        word_weights = {}
        for _, row in domain_topics.iterrows():
            words = [w.strip() for w in str(row["top_words"]).split(",")]
            try:
                scores = [float(s.strip()) for s in str(row["word_scores"]).split(",")]
            except (ValueError, AttributeError):
                scores = [1.0] * len(words)
            count = int(row["count"])
            for w, s in zip(words, scores):
                if w:
                    word_weights[w] = word_weights.get(w, 0) + s * count

        if not word_weights:
            ax.axis("off")
            continue

        base_rgb = mcolors.to_rgb(DOMAIN_COLORS[domain])
        base_hsv = mcolors.rgb_to_hsv(base_rgb)

        def color_func(word, font_size, position, orientation,
                       random_state=None, _hsv=base_hsv, **kwargs):
            rng = random_state or np.random.RandomState()
            h = _hsv[0]
            s = max(0.3, min(1.0, _hsv[1] + rng.uniform(-0.2, 0.1)))
            v = max(0.3, min(0.9, _hsv[2] + rng.uniform(-0.2, 0.1)))
            rgb = mcolors.hsv_to_rgb([h, s, v])
            return tuple(int(c * 255) for c in rgb)

        wc = WordCloud(
            width=400, height=300, background_color="white",
            max_words=40, color_func=color_func, prefer_horizontal=0.7,
            # Seeded: see the note on the other WordCloud call above.
            random_state=42,
        ).generate_from_frequencies(word_weights)

        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")

    fig.suptitle(
        "Domain Landscape — UMAP Distribution and Key Vocabulary (Top 5 Domains)",
        fontsize=14, fontweight="bold", y=1.01,
    )

    plt.tight_layout()
    _save_fig(fig, output_dir / "composite_a_domain_landscape")


# ---------------------------------------------------------------------------
# Composite B: Domain Structure (composition + heatmap + merge counts)
# ---------------------------------------------------------------------------

def composite_b_domain_structure(data: dict, output_dir: Path):
    """3-panel composite: composition bars, drug-class heatmap, pre/post merge."""
    print("Creating composite_b_domain_structure ...")

    summary = data["topic_summary"]
    config = data["config"]
    df = data["df"]

    intero = summary[
        (summary["topic_id"] != -1) &
        (summary["domain"].isin(INTERO_DOMAINS))
    ].copy()

    fig = plt.figure(figsize=(20, 8))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35,
                           width_ratios=[1.2, 1.0, 0.8])

    # --- Panel A: Domain composition bars ---
    ax_a = fig.add_subplot(gs[0, 0])
    domain_totals = intero.groupby("domain")["count"].sum().sort_values(ascending=True)
    domains_ordered = domain_totals.index.tolist()

    for i, domain in enumerate(domains_ordered):
        domain_topics = intero[intero["domain"] == domain].sort_values(
            "count", ascending=False)
        base_rgb = mcolors.to_rgb(DOMAIN_COLORS[domain])
        n_topics = len(domain_topics)
        left = 0

        for j, (_, row) in enumerate(domain_topics.iterrows()):
            frac = 0.3 + 0.7 * (1 - j / max(n_topics, 1))
            r = base_rgb[0] * frac + (1 - frac)
            g = base_rgb[1] * frac + (1 - frac)
            b = base_rgb[2] * frac + (1 - frac)
            width = row["count"]
            ax_a.barh(i, width, left=left, height=0.7,
                      color=(r, g, b), edgecolor="white", linewidth=0.3)
            left += width

    labels_a = [f"{DOMAIN_LABELS.get(d, d)} ({domain_totals[d]:,})"
                for d in domains_ordered]
    ax_a.set_yticks(range(len(domains_ordered)))
    ax_a.set_yticklabels(labels_a, fontsize=9)
    ax_a.set_xlabel("Sentences", fontsize=10)
    ax_a.set_title("A. Topic Composition by Domain", fontsize=12,
                   fontweight="bold", loc="left")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    for i, domain in enumerate(domains_ordered):
        n_t = len(intero[intero["domain"] == domain])
        ax_a.text(domain_totals[domain] + domain_totals.max() * 0.01, i,
                  f"{n_t} topics", va="center", fontsize=8, color="#666666")

    # --- Panel B: Drug-class x domain heatmap ---
    ax_b = fig.add_subplot(gs[0, 1])

    cross = pd.crosstab(
        df.loc[df["intero_domain"].isin(INTERO_DOMAINS), "drug_class"],
        df.loc[df["intero_domain"].isin(INTERO_DOMAINS), "intero_domain"],
    )
    cross_norm = cross.div(cross.sum(axis=1), axis=0)
    drug_order = [d for d in DRUG_CLASS_ORDER if d in cross_norm.index]
    domain_order = [d for d in INTERO_DOMAINS if d in cross_norm.columns]
    cross_norm = cross_norm.reindex(index=drug_order, columns=domain_order).fillna(0)

    im = ax_b.imshow(cross_norm.values, cmap="YlOrRd", aspect="auto")
    ax_b.set_xticks(range(len(domain_order)))
    ax_b.set_xticklabels([DOMAIN_LABELS.get(d, d) for d in domain_order],
                         rotation=45, ha="right", fontsize=8)
    ax_b.set_yticks(range(len(drug_order)))
    ax_b.set_yticklabels(drug_order, fontsize=9)

    for i in range(cross_norm.shape[0]):
        for j in range(cross_norm.shape[1]):
            val = cross_norm.values[i, j]
            tc = "white" if val > 0.15 else "black"
            ax_b.text(j, i, f"{val:.0%}", ha="center", va="center",
                      fontsize=7, color=tc)

    cbar = plt.colorbar(im, ax=ax_b, shrink=0.8, pad=0.02)
    cbar.set_label("Proportion", fontsize=9)
    ax_b.set_title("B. Domain Profile by Drug Class", fontsize=12,
                   fontweight="bold", loc="left")

    # --- Panel C: Pre vs post merge topic counts ---
    ax_c = fig.add_subplot(gs[0, 2])
    domain_assignments = config.get("domain_assignments", {})

    pre_counts = {}
    for tid_str, dom in domain_assignments.items():
        if dom in INTERO_DOMAINS:
            pre_counts[dom] = pre_counts.get(dom, 0) + 1

    post_counts = {}
    for dom in INTERO_DOMAINS:
        post_counts[dom] = len(intero[intero["domain"] == dom])

    # Horizontal grouped bars
    y = np.arange(len(INTERO_DOMAINS))
    height = 0.35
    pre_vals = [pre_counts.get(d, 0) for d in INTERO_DOMAINS]
    post_vals = [post_counts.get(d, 0) for d in INTERO_DOMAINS]

    ax_c.barh(y + height / 2, pre_vals, height, label="Pre-merge",
              color="#bbbbbb", edgecolor="#333333", linewidth=0.5)
    ax_c.barh(y - height / 2, post_vals, height, label="Post-merge",
              color=[DOMAIN_COLORS.get(d, "#808080") for d in INTERO_DOMAINS],
              edgecolor="#333333", linewidth=0.5)

    ax_c.set_yticks(y)
    ax_c.set_yticklabels([DOMAIN_LABELS.get(d, d) for d in INTERO_DOMAINS], fontsize=8)
    ax_c.set_xlabel("Topics", fontsize=10)
    ax_c.set_title("C. Pre vs Post Merge", fontsize=12,
                   fontweight="bold", loc="left")
    ax_c.legend(fontsize=8, frameon=True, fancybox=False, edgecolor="#cccccc")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.invert_yaxis()

    fig.suptitle(
        "Domain Structure Overview",
        fontsize=15, fontweight="bold", y=1.02,
    )

    plt.tight_layout()
    _save_fig(fig, output_dir / "composite_b_domain_structure")


# ---------------------------------------------------------------------------
# Nature composite: 4-panel overview figure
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


def _cohens_d(g1, g2):
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return 0.0
    s1, s2 = g1.std(ddof=1), g2.std(ddof=1)
    pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    if pooled == 0:
        return 0.0
    return (g1.mean() - g2.mean()) / pooled


def composite_nature(data: dict, output_dir: Path):
    """Nature-style 4-panel composite figure.

    a — UMAP coloured by interoceptive domain
    b — Stacked domain-composition bars
    c — Drug-class × domain heatmap
    d — Difficult-vs-Positive domain shift (Cohen's d)
    """
    print("Creating composite_nature ...")

    from scipy import stats as sp_stats

    df = data["df"]
    summary = data["topic_summary"]

    intero = summary[
        (summary["topic_id"] != -1) &
        (summary["domain"].isin(INTERO_DOMAINS))
    ].copy()

    # ── layout ───────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(7.08, 7.8))          # ~180 mm wide
    gs = gridspec.GridSpec(
        2, 2, figure=fig, hspace=0.38, wspace=0.34,
        height_ratios=[1, 1],
    )

    panel_label_kw = dict(
        fontsize=12, fontweight="bold", ha="left", va="top",
        transform=None,                             # set per-axis below
    )

    # ── a: UMAP by domain ────────────────────────────────────────────────
    ax_a = fig.add_subplot(gs[0, 0])

    umap_df = df.copy()
    if len(umap_df) > 50_000:
        umap_df = umap_df.sample(n=50_000, random_state=42).reset_index(drop=True)

    # outliers + non-intero background
    bg_mask = ~umap_df["intero_domain"].isin(INTERO_DOMAINS)
    ax_a.scatter(
        umap_df.loc[bg_mask, "umap_x"], umap_df.loc[bg_mask, "umap_y"],
        s=0.3, alpha=0.06, c="#cccccc", rasterized=True,
    )
    for domain in INTERO_DOMAINS:
        mask = umap_df["intero_domain"] == domain
        n = mask.sum()
        if n == 0:
            continue
        ax_a.scatter(
            umap_df.loc[mask, "umap_x"], umap_df.loc[mask, "umap_y"],
            s=0.5, alpha=0.35, c=DOMAIN_COLORS[domain], rasterized=True,
            label=DOMAIN_LABELS[domain],
        )

    ax_a.set_xlabel("UMAP 1", fontsize=7, labelpad=2)
    ax_a.set_ylabel("UMAP 2", fontsize=7, labelpad=2)
    ax_a.tick_params(labelsize=6, length=2, pad=2)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    leg = ax_a.legend(
        fontsize=5.5, markerscale=5, loc="upper left",
        bbox_to_anchor=(0.0, 1.0), frameon=True, fancybox=False,
        edgecolor="#cccccc", handletextpad=0.3, borderpad=0.3,
        labelspacing=0.25, ncol=2, columnspacing=0.6,
    )
    leg.get_frame().set_linewidth(0.4)

    ax_a.text(-0.08, 1.08, "a", transform=ax_a.transAxes, **{
        k: v for k, v in panel_label_kw.items() if k != "transform"})

    # ── b: domain composition bars ───────────────────────────────────────
    ax_b = fig.add_subplot(gs[0, 1])

    domain_totals = intero.groupby("domain")["count"].sum().sort_values(ascending=True)
    domains_ordered = domain_totals.index.tolist()

    for i, domain in enumerate(domains_ordered):
        domain_topics = intero[intero["domain"] == domain].sort_values(
            "count", ascending=False)
        base_rgb = mcolors.to_rgb(DOMAIN_COLORS[domain])
        n_topics = len(domain_topics)
        left = 0
        for j, (_, row) in enumerate(domain_topics.iterrows()):
            frac = 0.3 + 0.7 * (1 - j / max(n_topics, 1))
            r = base_rgb[0] * frac + (1 - frac)
            g = base_rgb[1] * frac + (1 - frac)
            b = base_rgb[2] * frac + (1 - frac)
            w = row["count"]
            ax_b.barh(i, w, left=left, height=0.7,
                      color=(r, g, b), edgecolor="white", linewidth=0.2)
            left += w

    ax_b.set_yticks(range(len(domains_ordered)))
    ax_b.set_yticklabels(
        [DOMAIN_LABELS.get(d, d) for d in domains_ordered], fontsize=6.5)
    ax_b.set_xlabel("Sentences", fontsize=7, labelpad=2)
    ax_b.tick_params(labelsize=6, length=2, pad=2)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    for i, domain in enumerate(domains_ordered):
        n_t = len(intero[intero["domain"] == domain])
        ax_b.text(
            domain_totals[domain] + domain_totals.max() * 0.015, i,
            f"{n_t}", va="center", fontsize=5.5, color="#888888")

    ax_b.text(-0.08, 1.08, "b", transform=ax_b.transAxes, **{
        k: v for k, v in panel_label_kw.items() if k != "transform"})

    # ── c: drug-class × domain heatmap ───────────────────────────────────
    ax_c = fig.add_subplot(gs[1, 0])

    cross = pd.crosstab(
        df.loc[df["intero_domain"].isin(INTERO_DOMAINS), "drug_class"],
        df.loc[df["intero_domain"].isin(INTERO_DOMAINS), "intero_domain"],
    )
    cross_norm = cross.div(cross.sum(axis=1), axis=0)
    drug_order = [d for d in DRUG_CLASS_ORDER if d in cross_norm.index]
    domain_order = [d for d in INTERO_DOMAINS if d in cross_norm.columns]
    cross_norm = cross_norm.reindex(index=drug_order, columns=domain_order).fillna(0)

    im_c = ax_c.imshow(cross_norm.values, cmap="YlOrRd", aspect="auto")
    ax_c.set_xticks(range(len(domain_order)))
    ax_c.set_xticklabels(
        [DOMAIN_LABELS.get(d, d) for d in domain_order],
        rotation=45, ha="right", fontsize=5.5)
    ax_c.set_yticks(range(len(drug_order)))
    ax_c.set_yticklabels(drug_order, fontsize=6.5)
    ax_c.tick_params(length=2, pad=2)

    for i in range(cross_norm.shape[0]):
        for j in range(cross_norm.shape[1]):
            val = cross_norm.values[i, j]
            tc = "white" if val > 0.16 else "black"
            ax_c.text(j, i, f"{val:.0%}", ha="center", va="center",
                      fontsize=5, color=tc)

    cbar_c = plt.colorbar(im_c, ax=ax_c, shrink=0.75, pad=0.03, aspect=20)
    cbar_c.ax.tick_params(labelsize=5, length=2)
    cbar_c.set_label("Proportion", fontsize=6, labelpad=3)

    ax_c.text(-0.08, 1.08, "c", transform=ax_c.transAxes, **{
        k: v for k, v in panel_label_kw.items() if k != "transform"})

    # ── d: difficulty vs positive — Cohen's d heatmap ────────────────────
    ax_d = fig.add_subplot(gs[1, 1])

    # Build report-level domain proportions
    sdf_valid = df[df["topic"] != -1].copy()
    sdf_domain = sdf_valid[sdf_valid["intero_domain"].isin(INTERO_DOMAINS)]
    report_totals = sdf_valid.groupby("exp_id").size().rename("total")
    domain_counts_rpt = (
        sdf_domain.groupby(["exp_id", "intero_domain"]).size().unstack(fill_value=0)
    )
    for d in INTERO_DOMAINS:
        if d not in domain_counts_rpt.columns:
            domain_counts_rpt[d] = 0
    domain_counts_rpt = domain_counts_rpt[INTERO_DOMAINS]
    domain_props = domain_counts_rpt.div(report_totals, axis=0).fillna(0)
    domain_cols = [f"prop_{d}" for d in INTERO_DOMAINS]
    domain_props.columns = domain_cols

    meta = sdf_valid.drop_duplicates("exp_id")[
        ["exp_id", "drug_class", "categories"]].copy()
    rdf = meta.set_index("exp_id").join(domain_props, how="inner").reset_index()

    diff_set = set(DIFFICULTY_CATS["Difficult"])
    pos_set = set(DIFFICULTY_CATS["Positive"])

    def _parse_cats(cats):
        if cats is None:
            return []
        if isinstance(cats, str):
            return [c.strip() for c in cats.split(",")]
        if hasattr(cats, "__iter__"):
            return list(cats)
        return []

    labels = []
    for cats in rdf["categories"]:
        cs = set(_parse_cats(cats))
        if cs & diff_set:
            labels.append("Difficult")
        elif cs & pos_set:
            labels.append("Positive")
        else:
            labels.append(None)
    rdf["difficulty"] = labels
    rdf = rdf.dropna(subset=["difficulty"])

    # Compute Cohen's d per drug class × domain
    drug_classes_d = [c for c in DRUG_CLASS_ORDER
                      if c in rdf["drug_class"].unique() and c != "Other"]
    min_n = 30
    keep_cls = []
    for cls in drug_classes_d:
        n_diff = ((rdf["drug_class"] == cls) & (rdf["difficulty"] == "Difficult")).sum()
        n_pos = ((rdf["drug_class"] == cls) & (rdf["difficulty"] == "Positive")).sum()
        if n_diff >= min_n and n_pos >= min_n:
            keep_cls.append(cls)

    d_matrix = np.zeros((len(keep_cls), len(domain_cols)))
    p_vals = []
    for i, cls in enumerate(keep_cls):
        for j, col in enumerate(domain_cols):
            g_diff = rdf.loc[(rdf["drug_class"] == cls) &
                             (rdf["difficulty"] == "Difficult"), col]
            g_pos = rdf.loc[(rdf["drug_class"] == cls) &
                            (rdf["difficulty"] == "Positive"), col]
            d_matrix[i, j] = _cohens_d(g_diff, g_pos)
            _, p = sp_stats.ttest_ind(g_diff, g_pos, equal_var=False)
            p_vals.append(p)

    # FDR correction
    p_arr = np.array(p_vals)
    n_tests = len(p_arr)
    sorted_idx = np.argsort(p_arr)
    fdr = np.empty(n_tests)
    for rank, idx in enumerate(sorted_idx, 1):
        fdr[idx] = p_arr[idx] * n_tests / rank
    # Enforce monotonicity
    fdr_sorted = fdr[sorted_idx]
    for k in range(n_tests - 2, -1, -1):
        fdr_sorted[k] = min(fdr_sorted[k], fdr_sorted[k + 1])
    fdr[sorted_idx] = fdr_sorted
    fdr = np.minimum(fdr, 1.0)
    p_matrix = fdr.reshape(d_matrix.shape)

    vmax = max(0.3, np.abs(d_matrix).max())
    im_d = ax_d.imshow(d_matrix, cmap="RdBu_r", aspect="auto",
                       vmin=-vmax, vmax=vmax)

    ax_d.set_xticks(range(len(INTERO_DOMAINS)))
    ax_d.set_xticklabels(
        [DOMAIN_LABELS.get(d, d) for d in INTERO_DOMAINS],
        rotation=45, ha="right", fontsize=5.5)
    ax_d.set_yticks(range(len(keep_cls)))
    ax_d.set_yticklabels(keep_cls, fontsize=6.5)
    ax_d.tick_params(length=2, pad=2)

    for i in range(d_matrix.shape[0]):
        for j in range(d_matrix.shape[1]):
            dv = d_matrix[i, j]
            pv = p_matrix[i, j]
            star = ""
            if pv < 0.001:
                star = "***"
            elif pv < 0.01:
                star = "**"
            elif pv < 0.05:
                star = "*"
            tc = "white" if abs(dv) > vmax * 0.55 else "black"
            ax_d.text(j, i, f"{dv:+.2f}{star}", ha="center", va="center",
                      fontsize=4.5, color=tc)

    cbar_d = plt.colorbar(im_d, ax=ax_d, shrink=0.75, pad=0.03, aspect=20)
    cbar_d.ax.tick_params(labelsize=5, length=2)
    cbar_d.set_label("Cohen's d  (Difficult − Positive)", fontsize=6, labelpad=3)

    ax_d.text(-0.08, 1.08, "d", transform=ax_d.transAxes, **{
        k: v for k, v in panel_label_kw.items() if k != "transform"})

    # ── save ─────────────────────────────────────────────────────────────
    plt.tight_layout()
    _save_fig(fig, output_dir / "composite_nature")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("TOPIC REDUCTION DEEP DIVE")
    print("=" * 60)
    print(f"  Input:  {INPUT_DIR}")
    print(f"  Output: {OUTPUT_DIR}")
    print()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    data = load_data()
    print()

    fig1_umap_by_domain(data, OUTPUT_DIR)
    fig2_umap_domain_multiples(data, OUTPUT_DIR)
    fig3_domain_topic_bubbles(data, OUTPUT_DIR)
    fig4_domain_composition(data, OUTPUT_DIR)
    fig5_word_clouds(data, OUTPUT_DIR)
    fig6_exemplar_sentences(data, OUTPUT_DIR)
    fig7_domain_topic_inventory(data, OUTPUT_DIR)
    fig8_domain_dashboard(data, OUTPUT_DIR)

    print()
    print("--- Composites ---")
    composite_a_domain_landscape(data, OUTPUT_DIR)
    composite_b_domain_structure(data, OUTPUT_DIR)
    composite_nature(data, OUTPUT_DIR)

    print()
    print("=" * 60)
    print(f"All figures saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
