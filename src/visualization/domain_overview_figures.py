"""
Overview figures showing interoceptive domain rates by drug class.

Computes report-level domain proportions (fraction of non-outlier sentences
assigned to each interoceptive domain) and visualises across drug classes.

Usage:
    .venv/Scripts/python.exe src/visualization/domain_overview_figures.py
"""

import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
import warnings

warnings.filterwarnings("ignore")

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import (  # noqa: E402
    DOMAIN_COLORS,
    DOMAIN_LABELS,
    DRUG_CLASS_COLORS,
    DRUG_CLASS_ORDER,
    INTERO_DOMAINS,
    apply_figure_style,
)
from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
apply_figure_style()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
INPUT_DIR = _root / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
OUTPUT_DIR = _root / "results" / "topic_analysis" / "domain_overview"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_report_domain_props() -> pd.DataFrame:
    """Load sentences, compute report-level domain proportions."""
    path = INPUT_DIR / "sentences_with_topics.parquet"
    sdf = apply_report_classes(pd.read_parquet(path))  # report-level class; drops "Excluded"
    print(f"  Loaded {len(sdf):,} sentences")

    valid = sdf[sdf["topic"] != -1].copy()
    report_totals = valid.groupby("exp_id").size().rename("total")

    domain_sents = valid[valid["intero_domain"].isin(INTERO_DOMAINS)]
    domain_counts = (
        domain_sents.groupby(["exp_id", "intero_domain"]).size().unstack(fill_value=0)
    )
    for d in INTERO_DOMAINS:
        if d not in domain_counts.columns:
            domain_counts[d] = 0
    domain_counts = domain_counts[INTERO_DOMAINS]
    domain_props = domain_counts.div(report_totals, axis=0).fillna(0)

    meta = valid.drop_duplicates("exp_id")[["exp_id", "drug_class"]].copy()
    rdf = meta.set_index("exp_id").join(domain_props, how="inner").reset_index()
    rdf = rdf[rdf["drug_class"].isin(DRUG_CLASS_ORDER)]

    print(f"  {len(rdf):,} reports across {rdf['drug_class'].nunique()} drug classes")
    return rdf


def _save_fig(fig, path_stem: Path, dpi: int = 300):
    for fmt in ["png", "pdf"]:
        fig.savefig(f"{path_stem}.{fmt}", dpi=dpi, bbox_inches="tight",
                    facecolor="white")
    print(f"  Saved {path_stem.name}.png/pdf")
    plt.close(fig)


def _ci95(vals):
    """Return (mean, lower, upper) for 95% CI."""
    n = len(vals)
    m = vals.mean()
    if n < 2:
        return m, m, m
    se = sp_stats.sem(vals)
    hw = se * sp_stats.t.ppf(0.975, n - 1)
    return m, m - hw, m + hw


# ---------------------------------------------------------------------------
# Fig 1: Overall domain rates bar chart
# ---------------------------------------------------------------------------

def fig1_overall_rates(rdf: pd.DataFrame, output_dir: Path):
    """Horizontal bar chart of overall domain proportions with 95% CIs."""
    print("Creating fig1_overall_rates ...")

    stats_rows = []
    for d in INTERO_DOMAINS:
        m, lo, hi = _ci95(rdf[d])
        stats_rows.append(dict(domain=d, mean=m, ci_lo=lo, ci_hi=hi))
    sdf = pd.DataFrame(stats_rows).sort_values("mean", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    y = np.arange(len(sdf))
    colors = [DOMAIN_COLORS[d] for d in sdf["domain"]]
    xerr = np.array([sdf["mean"] - sdf["ci_lo"], sdf["ci_hi"] - sdf["mean"]])

    bars = ax.barh(y, sdf["mean"] * 100, xerr=xerr * 100, height=0.7,
                   color=colors, edgecolor="#333333", linewidth=0.5,
                   alpha=0.85, capsize=3,
                   error_kw={"elinewidth": 1, "capthick": 1})

    labels = [DOMAIN_LABELS[d] for d in sdf["domain"]]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Proportion of Sentences (%)", fontsize=11)
    ax.set_title(
        f"Overall Interoceptive Domain Rates\n(N = {len(rdf):,} reports, 95% CI)",
        fontsize=14, fontweight="bold", pad=15,
    )

    for bar, mean_val in zip(bars, sdf["mean"]):
        ax.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
                f"{mean_val * 100:.1f}%", va="center", fontsize=9, color="#444444")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, sdf["ci_hi"].max() * 100 * 1.18)

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig1_overall_domain_rates")


# ---------------------------------------------------------------------------
# Fig 2: Domain rates heatmap by drug class
# ---------------------------------------------------------------------------

def fig2_domain_heatmap(rdf: pd.DataFrame, output_dir: Path):
    """Heatmap of mean domain proportions by drug class (raw %)."""
    print("Creating fig2_domain_heatmap ...")

    # Compute means
    means = rdf.groupby("drug_class")[INTERO_DOMAINS].mean()

    # Order: drug classes by DRUG_CLASS_ORDER, domains by overall mean desc
    domain_order = means.mean().sort_values(ascending=False).index.tolist()
    drug_order = [d for d in DRUG_CLASS_ORDER if d in means.index]
    means = means.reindex(index=drug_order, columns=domain_order)

    fig, ax = plt.subplots(figsize=(12, 6))

    vals = means.values * 100
    im = ax.imshow(vals, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(len(domain_order)))
    ax.set_xticklabels([DOMAIN_LABELS[d] for d in domain_order],
                       rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(drug_order)))

    # Y labels with report counts
    counts = rdf["drug_class"].value_counts()
    ylabels = [f"{d}  (n={counts.get(d, 0):,})" for d in drug_order]
    ax.set_yticklabels(ylabels, fontsize=10)

    # Cell annotations
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            tc = "white" if v > vals.max() * 0.55 else "black"
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    fontsize=8.5, color=tc)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Mean Proportion (%)", fontsize=10)

    ax.set_title(
        "Interoceptive Domain Rates by Drug Class",
        fontsize=14, fontweight="bold", pad=15,
    )

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig2_domain_drug_heatmap")


# ---------------------------------------------------------------------------
# Fig 3: Grouped bar chart — domain rates by drug class
# ---------------------------------------------------------------------------

def fig3_grouped_bars(rdf: pd.DataFrame, output_dir: Path):
    """Grouped bar chart: domains on x-axis, drug classes as groups."""
    print("Creating fig3_grouped_bars ...")

    # Order domains by overall mean descending
    overall_means = rdf[INTERO_DOMAINS].mean().sort_values(ascending=False)
    domain_order = overall_means.index.tolist()

    drug_classes = [d for d in DRUG_CLASS_ORDER if d in rdf["drug_class"].unique()]
    n_domains = len(domain_order)
    n_classes = len(drug_classes)
    bar_width = 0.85 / n_classes

    fig, ax = plt.subplots(figsize=(16, 7))

    for i, cls in enumerate(drug_classes):
        cls_df = rdf[rdf["drug_class"] == cls]
        means = [cls_df[d].mean() * 100 for d in domain_order]
        x = np.arange(n_domains) + i * bar_width

        color = DRUG_CLASS_COLORS.get(cls, "#808080")
        n = len(cls_df)
        ax.bar(x, means, bar_width * 0.9, label=f"{cls} (n={n:,})",
               color=color, alpha=0.85, edgecolor="white", linewidth=0.3)

    ax.set_xticks(np.arange(n_domains) + bar_width * (n_classes - 1) / 2)
    ax.set_xticklabels([DOMAIN_LABELS[d] for d in domain_order],
                       rotation=35, ha="right", fontsize=10)
    ax.set_ylabel("Proportion of Sentences (%)", fontsize=11)
    ax.set_title(
        "Interoceptive Domain Rates by Drug Class",
        fontsize=14, fontweight="bold", pad=15,
    )

    ax.legend(fontsize=8.5, ncol=2, loc="upper right",
              frameon=True, fancybox=False, edgecolor="#cccccc")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig3_domain_drug_grouped_bars")


# ---------------------------------------------------------------------------
# Fig 4: Radar chart overlay — top drug classes
# ---------------------------------------------------------------------------

def fig4_radar_overlay(rdf: pd.DataFrame, output_dir: Path):
    """Radar chart comparing domain profiles across drug classes."""
    print("Creating fig4_radar_overlay ...")

    # Use all 8 drug classes
    drug_classes = [d for d in DRUG_CLASS_ORDER if d in rdf["drug_class"].unique()]

    # Domain order for radar (keep consistent)
    domain_order = INTERO_DOMAINS
    n_domains = len(domain_order)
    angles = np.linspace(0, 2 * np.pi, n_domains, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    for cls in drug_classes:
        cls_df = rdf[rdf["drug_class"] == cls]
        means = [cls_df[d].mean() * 100 for d in domain_order]
        means += means[:1]  # close

        color = DRUG_CLASS_COLORS.get(cls, "#808080")
        ax.plot(angles, means, linewidth=1.8, alpha=0.8, label=cls, color=color)
        ax.fill(angles, means, alpha=0.06, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([DOMAIN_LABELS[d] for d in domain_order], fontsize=9)
    ax.set_ylabel("")
    ax.set_title(
        "Interoceptive Domain Profiles by Drug Class",
        fontsize=14, fontweight="bold", pad=25, y=1.08,
    )

    ax.legend(fontsize=8.5, loc="upper right", bbox_to_anchor=(1.3, 1.1),
              frameon=True, fancybox=False, edgecolor="#cccccc")

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig4_radar_overlay")


# ---------------------------------------------------------------------------
# Fig 5: Small multiples — one panel per drug class
# ---------------------------------------------------------------------------

def fig5_drug_class_panels(rdf: pd.DataFrame, output_dir: Path):
    """2x4 small multiples: horizontal bar per drug class, all on same scale."""
    print("Creating fig5_drug_class_panels ...")

    drug_classes = [d for d in DRUG_CLASS_ORDER if d in rdf["drug_class"].unique()]

    # Overall mean for reference line
    overall = rdf[INTERO_DOMAINS].mean() * 100

    # Shared domain order by overall mean
    domain_order = overall.sort_values(ascending=True).index.tolist()

    # Global max for shared x-axis
    xmax = 0
    for cls in drug_classes:
        cls_means = rdf[rdf["drug_class"] == cls][INTERO_DOMAINS].mean() * 100
        xmax = max(xmax, cls_means.max())
    xmax *= 1.15

    nrows, ncols = 2, 4
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 8), sharey=True)
    axes = axes.flatten()

    for idx, cls in enumerate(drug_classes):
        ax = axes[idx]
        cls_df = rdf[rdf["drug_class"] == cls]
        cls_means = cls_df[INTERO_DOMAINS].mean().reindex(domain_order) * 100
        n = len(cls_df)

        y = np.arange(len(domain_order))
        colors = [DOMAIN_COLORS[d] for d in domain_order]

        ax.barh(y, cls_means.values, height=0.7, color=colors,
                edgecolor="#333333", linewidth=0.4, alpha=0.85)

        # Overall reference lines
        for j, d in enumerate(domain_order):
            ax.plot([overall[d], overall[d]], [j - 0.4, j + 0.4],
                    color="#333333", linewidth=1, linestyle="--", alpha=0.4)

        ax.set_xlim(0, xmax)
        ax.set_title(f"{cls} (n={n:,})", fontsize=11, fontweight="bold",
                     color=DRUG_CLASS_COLORS.get(cls, "#333333"))

        if idx % ncols == 0:
            ax.set_yticks(y)
            ax.set_yticklabels([DOMAIN_LABELS[d] for d in domain_order], fontsize=9)
        else:
            ax.tick_params(axis="y", length=0)

        ax.tick_params(axis="x", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if idx >= ncols:
            ax.set_xlabel("Proportion (%)", fontsize=9)

    # Hide unused panels
    for idx in range(len(drug_classes), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        "Interoceptive Domain Rates by Drug Class\n"
        "(dashed lines = overall average)",
        fontsize=14, fontweight="bold", y=1.02,
    )

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig5_drug_class_panels")


# ---------------------------------------------------------------------------
# Fig 6: Deviation from overall mean
# ---------------------------------------------------------------------------

def fig6_deviation_heatmap(rdf: pd.DataFrame, output_dir: Path):
    """Heatmap showing deviation from overall mean per drug class × domain."""
    print("Creating fig6_deviation_heatmap ...")

    overall = rdf[INTERO_DOMAINS].mean()
    class_means = rdf.groupby("drug_class")[INTERO_DOMAINS].mean()

    # Deviation as percentage points
    deviation = (class_means - overall) * 100

    # Order
    domain_order = overall.sort_values(ascending=False).index.tolist()
    drug_order = [d for d in DRUG_CLASS_ORDER if d in deviation.index]
    deviation = deviation.reindex(index=drug_order, columns=domain_order)

    fig, ax = plt.subplots(figsize=(12, 6))

    vmax = max(1.5, np.abs(deviation.values).max())
    im = ax.imshow(deviation.values, cmap="RdBu_r", aspect="auto",
                   vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(domain_order)))
    ax.set_xticklabels([DOMAIN_LABELS[d] for d in domain_order],
                       rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(drug_order)))

    counts = rdf["drug_class"].value_counts()
    ylabels = [f"{d}  (n={counts.get(d, 0):,})" for d in drug_order]
    ax.set_yticklabels(ylabels, fontsize=10)

    for i in range(deviation.shape[0]):
        for j in range(deviation.shape[1]):
            v = deviation.values[i, j]
            tc = "white" if abs(v) > vmax * 0.55 else "black"
            sign = "+" if v > 0 else ""
            ax.text(j, i, f"{sign}{v:.2f}", ha="center", va="center",
                    fontsize=8, color=tc)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Deviation from Overall Mean (pp)", fontsize=10)

    ax.set_title(
        "Domain Rate Deviation by Drug Class\n"
        "(percentage points above/below overall average)",
        fontsize=14, fontweight="bold", pad=15,
    )

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig6_deviation_heatmap")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("DOMAIN OVERVIEW FIGURES")
    print("=" * 60)
    print(f"  Input:  {INPUT_DIR}")
    print(f"  Output: {OUTPUT_DIR}")
    print()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    rdf = load_report_domain_props()
    print()

    fig1_overall_rates(rdf, OUTPUT_DIR)
    fig2_domain_heatmap(rdf, OUTPUT_DIR)
    fig3_grouped_bars(rdf, OUTPUT_DIR)
    fig4_radar_overlay(rdf, OUTPUT_DIR)
    fig5_drug_class_panels(rdf, OUTPUT_DIR)
    fig6_deviation_heatmap(rdf, OUTPUT_DIR)

    print()
    print("=" * 60)
    print(f"All figures saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
