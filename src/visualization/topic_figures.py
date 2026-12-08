"""
Publication-quality visualizations for BERTopic analysis results.

Generates static figures (PNG + PDF via matplotlib) and interactive HTMLs
(Plotly) from the outputs of topic_analysis.py.

Usage:
    .venv/Scripts/python.exe src/visualization/topic_figures.py
    .venv/Scripts/python.exe src/visualization/topic_figures.py --input results/topic_analysis/pos-repr/
    .venv/Scripts/python.exe src/visualization/topic_figures.py --figures fig1 fig2 fig6
    .venv/Scripts/python.exe src/visualization/topic_figures.py --no-interactive
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import warnings

warnings.filterwarnings("ignore")

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import (  # noqa: E402
    DRUG_CLASS_COLORS,
    TOPIC_PALETTE_20,
    apply_figure_style,
)
# This script plots the catch-all class too, so it uses the ..._ALL order.
from src.core.style import DRUG_CLASS_ORDER_ALL as DRUG_CLASS_ORDER  # noqa: E402
from src.pipeline.pipeline_config import EXCLUDED_CLASS, apply_report_classes  # noqa: E402

apply_figure_style()

ALL_STATIC_FIGS = ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6"]
ALL_INTERACTIVE = ["interactive"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_topic_data(input_dir: Path) -> dict:
    """Load all artifacts produced by topic_analysis.py."""
    data = {}

    path = input_dir / "sentences_with_topics.parquet"
    # Report-level class.  "Excluded" rows are kept so the frame stays row-aligned
    # with embeddings_2d.npy; class-coloured figures drop them in _prepare_umap_df.
    data["df"] = apply_report_classes(pd.read_parquet(path), drop_excluded=False)
    print(f"  Loaded {len(data['df']):,} sentences from {path.name}")

    path = input_dir / "embeddings_2d.npy"
    data["embeddings_2d"] = np.load(path)
    print(f"  Loaded 2D embeddings: {data['embeddings_2d'].shape}")

    path = input_dir / "topic_summary.csv"
    data["topic_summary"] = pd.read_csv(path)
    print(f"  Loaded topic summary: {len(data['topic_summary'])} topics")

    path = input_dir / "drug_class_topic_proportions.csv"
    data["drug_proportions"] = pd.read_csv(path, index_col=0)

    path = input_dir / "drug_class_topic_counts.csv"
    data["drug_counts"] = pd.read_csv(path, index_col=0)

    return data


def _get_top_topics(data: dict, top_n: int) -> list:
    """Return top N non-outlier topic IDs by count."""
    summary = data["topic_summary"]
    return (
        summary[summary["topic_id"] != -1]
        .nlargest(top_n, "count")["topic_id"]
        .tolist()
    )


def _prepare_umap_df(data: dict, max_points: int, drop_excluded: bool = True) -> pd.DataFrame:
    """Attach UMAP coords to dataframe, drop "Excluded" reports (class figures)
    and optionally subsample."""
    df = data["df"].copy()
    coords = data["embeddings_2d"]
    df["umap_x"] = coords[:, 0]
    df["umap_y"] = coords[:, 1]
    if drop_excluded:
        df = df[df["drug_class"] != EXCLUDED_CLASS].reset_index(drop=True)
    if max_points > 0 and len(df) > max_points:
        df = df.sample(n=max_points, random_state=42).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Figure 1: Topic bar chart
# ---------------------------------------------------------------------------

def fig_topic_barchart(data: dict, output_dir: Path, dpi: int, top_n: int):
    """Horizontal bar chart of top N topics with word labels."""
    print("Creating fig1_topic_barchart ...")

    summary = data["topic_summary"]
    topics = summary[summary["topic_id"] != -1].nlargest(top_n, "count")

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.35)))

    y_pos = range(len(topics))
    colors = [TOPIC_PALETTE_20[i % len(TOPIC_PALETTE_20)] for i in range(len(topics))]

    bars = ax.barh(
        y_pos, topics["count"].values,
        color=colors, edgecolor="#333333", linewidth=0.5, alpha=0.85,
    )

    # Labels: topic words (truncated)
    labels = []
    for _, row in topics.iterrows():
        words = row["top_words"]
        if isinstance(words, str) and len(words) > 50:
            words = words[:50] + "..."
        labels.append(f"#{int(row['topic_id'])}: {words}")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()

    ax.set_xlabel("Number of Sentences", fontsize=11)
    ax.set_title(f"Top {top_n} Interoceptive Topics", fontsize=14, fontweight="bold", pad=15)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Count labels on bars
    for bar, count in zip(bars, topics["count"].values):
        ax.text(
            bar.get_width() + bar.get_width() * 0.01, bar.get_y() + bar.get_height() / 2,
            f"{count:,}", va="center", fontsize=8, color="#555555",
        )

    # Add outlier info
    outlier_row = data["topic_summary"][data["topic_summary"]["topic_id"] == -1]
    if not outlier_row.empty:
        n_outliers = outlier_row.iloc[0]["count"]
        total = data["topic_summary"]["count"].sum()
        ax.text(
            0.98, 0.02,
            f"Outliers: {n_outliers:,} ({n_outliers / total * 100:.1f}%)",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, color="#888888", style="italic",
        )

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig1_topic_barchart", dpi)


# ---------------------------------------------------------------------------
# Figure 2: UMAP by topic
# ---------------------------------------------------------------------------

def fig_umap_by_topic(data: dict, output_dir: Path, dpi: int, top_n: int, max_points: int):
    """2D UMAP scatter colored by topic."""
    print("Creating fig2_umap_by_topic ...")

    df = _prepare_umap_df(data, max_points, drop_excluded=False)
    top_topics = _get_top_topics(data, top_n)

    fig, ax = plt.subplots(figsize=(10, 8))

    # Plot "other" and outlier points first (gray)
    mask_other = ~df["topic"].isin(top_topics)
    ax.scatter(
        df.loc[mask_other, "umap_x"], df.loc[mask_other, "umap_y"],
        s=1, alpha=0.15, c="#cccccc", rasterized=True,
    )

    # Plot top topics
    for i, topic_id in enumerate(top_topics):
        mask = df["topic"] == topic_id
        color = TOPIC_PALETTE_20[i % len(TOPIC_PALETTE_20)]
        n = mask.sum()
        ax.scatter(
            df.loc[mask, "umap_x"], df.loc[mask, "umap_y"],
            s=1.5, alpha=0.3, c=color, label=f"#{topic_id} (n={n:,})",
            rasterized=True,
        )

    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)
    ax.set_title("UMAP of Interoceptive Sentences by Topic", fontsize=14, fontweight="bold", pad=15)

    # Compact legend
    legend = ax.legend(
        fontsize=7, markerscale=5, loc="upper left",
        bbox_to_anchor=(1.01, 1.0), frameon=True, fancybox=False,
        edgecolor="#cccccc", ncol=1,
    )
    legend.get_frame().set_linewidth(0.5)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig2_umap_by_topic", dpi)


# ---------------------------------------------------------------------------
# Figure 3: UMAP by drug class
# ---------------------------------------------------------------------------

def fig_umap_by_drug_class(data: dict, output_dir: Path, dpi: int, max_points: int):
    """2D UMAP scatter colored by drug class."""
    print("Creating fig3_umap_by_drug_class ...")

    df = _prepare_umap_df(data, max_points)

    # Order drug classes by frequency
    class_order = df["drug_class"].value_counts().index.tolist()

    fig, ax = plt.subplots(figsize=(10, 8))

    # Plot each class (largest first for z-order)
    for drug_class in reversed(class_order):
        mask = df["drug_class"] == drug_class
        color = DRUG_CLASS_COLORS.get(drug_class, "#808080")
        n = mask.sum()
        ax.scatter(
            df.loc[mask, "umap_x"], df.loc[mask, "umap_y"],
            s=1.5, alpha=0.3, c=color, label=f"{drug_class} (n={n:,})",
            rasterized=True,
        )

    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)
    ax.set_title("UMAP of Interoceptive Sentences by Drug Class", fontsize=14, fontweight="bold", pad=15)

    legend = ax.legend(
        fontsize=9, markerscale=5, loc="upper left",
        bbox_to_anchor=(1.01, 1.0), frameon=True, fancybox=False,
        edgecolor="#cccccc",
    )
    legend.get_frame().set_linewidth(0.5)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig3_umap_by_drug_class", dpi)


# ---------------------------------------------------------------------------
# Figure 4: Drug-class x topic heatmap
# ---------------------------------------------------------------------------

def fig_drug_topic_heatmap(data: dict, output_dir: Path, dpi: int, top_n: int):
    """Heatmap of drug class x topic proportions (z-score normalized)."""
    print("Creating fig4_drug_topic_heatmap ...")

    proportions = data["drug_proportions"].copy()

    # Keep only non-outlier topics
    if "-1" in proportions.columns:
        proportions = proportions.drop(columns=["-1"])
    if -1 in proportions.columns:
        proportions = proportions.drop(columns=[-1])

    # Ensure columns are integers for sorting
    proportions.columns = [int(c) for c in proportions.columns]
    proportions = proportions.sort_index(axis=1)

    # Keep top N topics by total count
    summary = data["topic_summary"]
    top_topic_ids = (
        summary[summary["topic_id"] != -1]
        .nlargest(top_n, "count")["topic_id"]
        .values
    )
    available = [t for t in top_topic_ids if t in proportions.columns]
    proportions = proportions[available]

    # Z-score normalize within each topic (column) to show relative enrichment
    z_scores = (proportions - proportions.mean()) / proportions.std()

    # Drop 'Other' class if present for cleaner heatmap
    if "Other" in z_scores.index:
        z_scores = z_scores.drop("Other")

    # Column labels: topic id + top words
    topic_labels = {}
    for tid in available:
        row = summary[summary["topic_id"] == tid]
        if not row.empty:
            words = row.iloc[0]["top_words"]
            if isinstance(words, str):
                # Take first 3 words
                short_words = ", ".join(words.split(", ")[:3])
            else:
                short_words = ""
            topic_labels[tid] = f"#{tid}: {short_words}"
        else:
            topic_labels[tid] = f"#{tid}"

    fig, ax = plt.subplots(figsize=(max(10, len(available) * 0.6 + 2), max(5, len(z_scores) * 0.6)))

    finite_vals = z_scores.values[np.isfinite(z_scores.values)]
    vmax = max(abs(finite_vals.min()), abs(finite_vals.max())) if len(finite_vals) > 0 else 1
    im = ax.imshow(z_scores.values, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)

    # Labels
    col_labels = [topic_labels.get(c, str(c)) for c in z_scores.columns]
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(z_scores.index)))
    ax.set_yticklabels(z_scores.index, fontsize=10)

    # Cell values (proportions as %)
    raw_proportions = proportions.loc[z_scores.index, available]
    for i in range(z_scores.shape[0]):
        for j in range(z_scores.shape[1]):
            z_val = z_scores.values[i, j]
            raw_val = raw_proportions.values[i, j]
            if np.isfinite(z_val):
                text_color = "white" if abs(z_val) > vmax * 0.6 else "black"
                ax.text(j, i, f"{raw_val:.1%}", ha="center", va="center",
                        fontsize=7, color=text_color)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Z-score (within topic)", fontsize=10)

    ax.set_title(
        "Drug Class Enrichment Across Interoceptive Topics\n"
        "(z-score normalized; values show proportion of drug class in topic)",
        fontsize=13, fontweight="bold", pad=15,
    )

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig4_drug_topic_heatmap", dpi)


# ---------------------------------------------------------------------------
# Figure 5: Topic hierarchy dendrogram
# ---------------------------------------------------------------------------

def fig_topic_hierarchy(data: dict, model_dir: Path, output_dir: Path, dpi: int):
    """Dendrogram from BERTopic hierarchical clustering."""
    print("Creating fig5_topic_hierarchy ...")

    try:
        from bertopic import BERTopic
        model = BERTopic.load(str(model_dir))
        hier_fig = model.visualize_hierarchy()

        # Save as HTML (plotly figure)
        html_path = output_dir / "fig5_topic_hierarchy.html"
        hier_fig.write_html(str(html_path))
        print(f"  Saved hierarchy HTML to {html_path}")

        # Also try to save as static image
        try:
            hier_fig.write_image(str(output_dir / "fig5_topic_hierarchy.png"), scale=2)
            hier_fig.write_image(str(output_dir / "fig5_topic_hierarchy.pdf"))
            print("  Saved fig5_topic_hierarchy.png/pdf")
        except Exception as e:
            print(f"  Could not save static hierarchy image: {e}")
            print("  (HTML version was saved successfully)")

    except Exception as e:
        print(f"  Skipping hierarchy: {e}")


# ---------------------------------------------------------------------------
# Figure 6: UMAP small multiples (3x3 grid, one panel per drug class)
# ---------------------------------------------------------------------------

def fig_umap_small_multiples(data: dict, output_dir: Path, dpi: int,
                              top_n: int, max_points: int):
    """3x3 grid of UMAP panels, one per drug class, colored by topic."""
    print("Creating fig6_umap_small_multiples ...")

    df = _prepare_umap_df(data, max_points)
    top_topics = _get_top_topics(data, top_n)

    # Build a topic color column
    topic_color_map = {}
    for i, tid in enumerate(top_topics):
        topic_color_map[tid] = TOPIC_PALETTE_20[i % len(TOPIC_PALETTE_20)]

    # Drug classes to plot (ordered, excluding Other if < 9)
    classes = [c for c in DRUG_CLASS_ORDER if c != "Other"
               and (df["drug_class"] == c).sum() > 0]
    # Pad to 9 if fewer
    if len(classes) < 9 and (df["drug_class"] == "Other").sum() > 0:
        classes.append("Other")
    classes = classes[:9]

    nrows, ncols = 3, 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 15))
    axes = axes.flatten()

    xlim = (df["umap_x"].quantile(0.001), df["umap_x"].quantile(0.999))
    ylim = (df["umap_y"].quantile(0.001), df["umap_y"].quantile(0.999))

    for idx in range(nrows * ncols):
        ax = axes[idx]
        if idx >= len(classes):
            ax.set_visible(False)
            continue

        cls = classes[idx]
        cls_mask = df["drug_class"] == cls
        n_cls = cls_mask.sum()
        df_cls = df[cls_mask]

        # Background: all other points in light gray
        df_bg = df[~cls_mask]
        ax.scatter(df_bg["umap_x"], df_bg["umap_y"],
                   s=0.3, alpha=0.05, c="#dddddd", rasterized=True)

        # Foreground: this drug class, colored by topic
        for tid in top_topics:
            mask = df_cls["topic"] == tid
            if mask.sum() == 0:
                continue
            color = topic_color_map[tid]
            ax.scatter(df_cls.loc[mask, "umap_x"], df_cls.loc[mask, "umap_y"],
                       s=1.5, alpha=0.4, c=color, rasterized=True)

        # Non-top-topic points for this class in darker gray
        mask_other = ~df_cls["topic"].isin(top_topics)
        if mask_other.sum() > 0:
            ax.scatter(df_cls.loc[mask_other, "umap_x"],
                       df_cls.loc[mask_other, "umap_y"],
                       s=0.8, alpha=0.15, c="#999999", rasterized=True)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(f"{cls} (n={n_cls:,})", fontsize=11, fontweight="bold",
                     color=DRUG_CLASS_COLORS.get(cls, "#333333"))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("UMAP by Drug Class — Topic Distribution\n"
                 f"(top {top_n} topics colored; others gray)",
                 fontsize=14, fontweight="bold", y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, output_dir / "fig6_umap_small_multiples", dpi)


# ---------------------------------------------------------------------------
# Interactive: UMAP explorer (enhanced with drug class dropdown + topic color)
# ---------------------------------------------------------------------------

def interactive_umap(data: dict, output_dir: Path, max_points: int, top_n: int):
    """Interactive UMAP with dropdown to filter by drug class, colored by topic."""
    print("Creating umap_interactive.html ...")

    import plotly.graph_objects as go

    df = _prepare_umap_df(data, max_points)

    # Truncate sentences for hover
    df["sentence_short"] = df["sentence"].str[:120]

    # Topic names
    summary = data["topic_summary"]
    topic_name_map = dict(zip(summary["topic_id"], summary["name"]))
    df["topic_name"] = df["topic"].map(topic_name_map).fillna("Unknown")

    top_topics = _get_top_topics(data, top_n)
    topic_color_map = {}
    for i, tid in enumerate(top_topics):
        topic_color_map[tid] = TOPIC_PALETTE_20[i % len(TOPIC_PALETTE_20)]

    # Assign colors per point
    df["point_color"] = df["topic"].map(topic_color_map).fillna("#cccccc")

    # Build traces: one per drug class + "All"
    drug_classes = ["All"] + [c for c in DRUG_CLASS_ORDER
                              if (df["drug_class"] == c).sum() > 0]

    fig = go.Figure()

    # For each drug class, create traces (visible only for selected class)
    for dc_idx, dc in enumerate(drug_classes):
        if dc == "All":
            sub = df
        else:
            sub = df[df["drug_class"] == dc]

        # Foreground (this class)
        fig.add_trace(go.Scattergl(
            x=sub["umap_x"], y=sub["umap_y"],
            mode="markers",
            marker=dict(size=2, color=sub["point_color"], opacity=0.5),
            text=sub.apply(
                lambda r: (f"<b>{r['topic_name']}</b><br>"
                           f"Drug: {r['drug_class']}<br>"
                           f"Sentence: {r['sentence_short']}<br>"
                           f"exp_id: {r.get('exp_id', 'N/A')}"),
                axis=1,
            ),
            hoverinfo="text",
            name=dc,
            visible=(dc_idx == 0),
        ))

        # If not "All", also add a gray background trace for context
        if dc != "All":
            bg = df[df["drug_class"] != dc]
            fig.add_trace(go.Scattergl(
                x=bg["umap_x"], y=bg["umap_y"],
                mode="markers",
                marker=dict(size=1, color="#eeeeee", opacity=0.15),
                hoverinfo="skip",
                name=f"{dc}_bg",
                showlegend=False,
                visible=False,
            ))

    # Build dropdown buttons
    buttons = []
    trace_idx = 0
    for dc_idx, dc in enumerate(drug_classes):
        n_traces = 1 if dc == "All" else 2
        visibility = [False] * len(fig.data)

        # Turn on traces for this selection
        target = trace_idx
        for t in range(n_traces):
            visibility[target + t] = True

        buttons.append(dict(
            label=dc,
            method="update",
            args=[{"visible": visibility}],
        ))
        trace_idx += n_traces

    fig.update_layout(
        title="UMAP of Interoceptive Sentences (colored by topic)",
        xaxis_title="UMAP 1",
        yaxis_title="UMAP 2",
        width=1100, height=850,
        updatemenus=[dict(
            type="dropdown",
            direction="down",
            x=0.01, y=0.99,
            xanchor="left", yanchor="top",
            buttons=buttons,
            bgcolor="white",
            bordercolor="#cccccc",
            font=dict(size=12),
        )],
        annotations=[dict(
            text="Drug Class:", x=0.01, y=1.04,
            xref="paper", yref="paper",
            showarrow=False, font=dict(size=12),
        )],
    )

    html_path = output_dir / "umap_interactive.html"
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    print(f"  Saved {html_path}")


# ---------------------------------------------------------------------------
# Interactive: Topic explorer (enhanced with drug filter + 20 samples)
# ---------------------------------------------------------------------------

def interactive_topic_explorer(data: dict, output_dir: Path):
    """Self-contained HTML topic browser with drug filter, sort, 20 samples, drug bars."""
    print("Creating topic_explorer.html ...")

    df = data["df"]
    summary = data["topic_summary"]
    # Class breakdowns leave out "Excluded" reports; sample sentences do not.
    df_cls = df[df["drug_class"] != EXCLUDED_CLASS]

    # All drug classes present
    all_drug_classes = sorted(df_cls["drug_class"].dropna().unique().tolist())

    topics_data = []
    for _, row in summary.iterrows():
        tid = int(row["topic_id"])
        if tid == -1:
            continue

        topic_df = df[df["topic"] == tid]
        sample_sentences = topic_df["sentence"].sample(
            n=min(20, len(topic_df)), random_state=42
        ).tolist()

        # Full drug breakdown (not just top 5)
        topic_cls = df_cls.loc[df_cls["topic"] == tid, "drug_class"]
        drug_breakdown = topic_cls.value_counts(normalize=True).to_dict()

        # Drug class counts (absolute)
        drug_counts = topic_cls.value_counts().to_dict()

        topics_data.append({
            "id": tid,
            "name": str(row["name"]),
            "count": int(row["count"]),
            "words": str(row["top_words"]),
            "samples": sample_sentences,
            "drugs": {k: round(v * 100, 1) for k, v in drug_breakdown.items()},
            "drug_counts": {k: int(v) for k, v in drug_counts.items()},
        })

    topics_json = json.dumps(topics_data, indent=2)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Topic Explorer — Interoceptive Sentences</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: Arial, sans-serif; margin: 20px; background: #fafafa; }}
  h1 {{ color: #333; margin-bottom: 4px; }}
  .subtitle {{ color: #888; margin-bottom: 16px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
               margin-bottom: 16px; padding: 12px; background: white;
               border: 1px solid #ddd; border-radius: 8px; }}
  .controls label {{ font-size: 0.85em; color: #555; cursor: pointer; }}
  .controls input[type="text"] {{ padding: 8px 12px; width: 280px; font-size: 14px;
               border: 1px solid #ccc; border-radius: 4px; }}
  .controls select {{ padding: 6px 10px; font-size: 13px; border: 1px solid #ccc;
               border-radius: 4px; }}
  .drug-filters {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .drug-filters label {{ font-size: 0.82em; padding: 3px 8px; background: #f0f0f0;
               border-radius: 12px; cursor: pointer; }}
  .drug-filters label:hover {{ background: #e0e0e0; }}
  .drug-filters input {{ margin-right: 3px; }}
  .topic-card {{ background: white; border: 1px solid #ddd; border-radius: 8px;
                 padding: 16px; margin: 12px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
  .topic-card h2 {{ margin-top: 0; color: #2c3e50; cursor: pointer; font-size: 1.05em; }}
  .topic-card h2:hover {{ color: #3498db; }}
  .words {{ color: #666; font-style: italic; margin-bottom: 8px; font-size: 0.9em; }}
  .count {{ color: #888; font-size: 0.9em; }}
  .details {{ display: none; margin-top: 12px; }}
  .details.open {{ display: block; }}
  .samples {{ margin-top: 8px; }}
  .samples li {{ margin: 4px 0; color: #444; font-size: 0.88em; line-height: 1.4; }}
  .drug-bar {{ display: flex; margin: 3px 0; align-items: center; }}
  .drug-bar .label {{ width: 110px; font-size: 0.82em; }}
  .drug-bar .bar {{ height: 14px; border-radius: 3px; }}
  .drug-bar .pct {{ margin-left: 6px; font-size: 0.78em; color: #666; }}
  .no-results {{ color: #999; font-style: italic; padding: 20px; }}
</style>
</head>
<body>
<h1>Topic Explorer — Interoceptive Sentences</h1>
<p class="subtitle">Click a topic to expand. Filter by drug class or keyword. {len(topics_data)} topics total.</p>

<div class="controls">
  <input type="text" id="search" placeholder="Filter by keyword..." oninput="render()">
  <select id="sort" onchange="render()">
    <option value="size-desc">Sort: Size (largest first)</option>
    <option value="size-asc">Sort: Size (smallest first)</option>
    <option value="id-asc">Sort: Topic ID</option>
  </select>
  <div class="drug-filters" id="drugFilters"></div>
</div>

<div id="topics"></div>

<script>
const TOPICS = {topics_json};
const DRUG_COLORS = {json.dumps(DRUG_CLASS_COLORS)};
const ALL_DRUGS = {json.dumps(all_drug_classes)};

// Build drug filter checkboxes
(function() {{
  const container = document.getElementById('drugFilters');
  ALL_DRUGS.forEach(d => {{
    const lbl = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox'; cb.checked = true; cb.value = d;
    cb.onchange = render;
    lbl.appendChild(cb);
    lbl.appendChild(document.createTextNode(d));
    const dot = document.createElement('span');
    dot.style.cssText = 'display:inline-block;width:8px;height:8px;border-radius:50%;margin-left:3px;background:' + (DRUG_COLORS[d]||'#808080');
    lbl.appendChild(dot);
    container.appendChild(lbl);
  }});
}})();

function getSelectedDrugs() {{
  return Array.from(document.querySelectorAll('#drugFilters input:checked')).map(c => c.value);
}}

function render() {{
  const container = document.getElementById('topics');
  container.innerHTML = '';
  const fl = (document.getElementById('search').value || '').toLowerCase();
  const sortMode = document.getElementById('sort').value;
  const selectedDrugs = new Set(getSelectedDrugs());

  let filtered = TOPICS.filter(t => {{
    if (fl && !t.words.toLowerCase().includes(fl) && !t.name.toLowerCase().includes(fl)) return false;
    // Check if topic has sentences from any selected drug class
    const topicDrugs = Object.keys(t.drug_counts);
    return topicDrugs.some(d => selectedDrugs.has(d));
  }});

  // Sort
  if (sortMode === 'size-desc') filtered.sort((a,b) => b.count - a.count);
  else if (sortMode === 'size-asc') filtered.sort((a,b) => a.count - b.count);
  else filtered.sort((a,b) => a.id - b.id);

  if (filtered.length === 0) {{
    container.innerHTML = '<div class="no-results">No topics match the current filters.</div>';
    return;
  }}

  filtered.forEach(t => {{
    const card = document.createElement('div');
    card.className = 'topic-card';

    // Filter drug breakdown to selected classes
    let drugsHtml = '';
    const drugEntries = Object.entries(t.drugs)
      .filter(([name]) => selectedDrugs.has(name))
      .sort((a,b) => b[1] - a[1]);
    drugEntries.forEach(([name, pct]) => {{
      const color = DRUG_COLORS[name] || '#808080';
      const cnt = t.drug_counts[name] || 0;
      drugsHtml += `<div class="drug-bar">
        <span class="label">${{name}}</span>
        <div class="bar" style="width:${{Math.max(2, pct*2.5)}}px;background:${{color}}"></div>
        <span class="pct">${{pct}}% (${{cnt.toLocaleString()}})</span>
      </div>`;
    }});

    let samplesHtml = t.samples.map(s => `<li>${{s.replace(/</g,'&lt;')}}</li>`).join('');
    card.innerHTML = `
      <h2 onclick="this.parentElement.querySelector('.details').classList.toggle('open')">
        #${{t.id}}: ${{t.words.substring(0,80)}}
      </h2>
      <span class="count">${{t.count.toLocaleString()}} sentences</span>
      <div class="details">
        <h4>Drug class breakdown</h4>
        ${{drugsHtml}}
        <h4>Sample sentences (${{t.samples.length}})</h4>
        <ul class="samples">${{samplesHtml}}</ul>
      </div>`;
    container.appendChild(card);
  }});
}}

render();
</script>
</body>
</html>"""

    html_path = output_dir / "topic_explorer.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  Saved {html_path}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_fig(fig, path_stem: Path, dpi: int):
    """Save a matplotlib figure as PNG and PDF."""
    for fmt in ["png", "pdf"]:
        fig.savefig(
            f"{path_stem}.{fmt}",
            dpi=dpi, bbox_inches="tight", facecolor="white",
        )
    print(f"  Saved {path_stem.name}.png/pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Visualize BERTopic analysis results",
    )
    parser.add_argument(
        "--input", type=str,
        default="results/topic_analysis/pos-repr/",
        help="Input directory from topic_analysis.py",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output directory for figures (default: <input>/figures/)",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--top-n", type=int, default=10,
                        help="Number of top topics to highlight (default: 10)")
    parser.add_argument("--sample-scatter", type=int, default=50000,
                        help="Max points for scatter plots (default: 50000)")
    parser.add_argument(
        "--figures", nargs="*", default=None,
        help="Select figures to generate (e.g., fig1 fig2 fig6 interactive)",
    )
    parser.add_argument("--no-interactive", action="store_true",
                        help="Skip interactive HTML generation")

    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output) if args.output else input_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    top_n = args.top_n

    # Determine which figures to generate
    if args.figures:
        requested = set(args.figures)
    else:
        requested = set(ALL_STATIC_FIGS)
        if not args.no_interactive:
            requested |= set(ALL_INTERACTIVE)

    if args.no_interactive:
        requested -= set(ALL_INTERACTIVE)

    print("=" * 60)
    print("TOPIC ANALYSIS FIGURES")
    print("=" * 60)
    print(f"  Input:      {input_dir}")
    print(f"  Output:     {output_dir}")
    print(f"  Top N:      {top_n}")
    print(f"  Figures:    {', '.join(sorted(requested))}")
    print()

    # Load data
    print("Loading data ...")
    data = load_topic_data(input_dir)
    print()

    # Static figures
    if "fig1" in requested:
        fig_topic_barchart(data, output_dir, args.dpi, top_n)
    if "fig2" in requested:
        fig_umap_by_topic(data, output_dir, args.dpi, top_n, args.sample_scatter)
    if "fig3" in requested:
        fig_umap_by_drug_class(data, output_dir, args.dpi, args.sample_scatter)
    if "fig4" in requested:
        fig_drug_topic_heatmap(data, output_dir, args.dpi, top_n)
    if "fig5" in requested:
        fig_topic_hierarchy(data, input_dir / "topic_model", output_dir, args.dpi)
    if "fig6" in requested:
        fig_umap_small_multiples(data, output_dir, args.dpi, top_n, args.sample_scatter)

    # Interactive
    if "interactive" in requested:
        print()
        interactive_umap(data, output_dir, args.sample_scatter, top_n)
        interactive_topic_explorer(data, output_dir)

    print()
    print("=" * 60)
    print(f"All figures saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
