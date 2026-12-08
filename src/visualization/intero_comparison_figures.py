"""
Cross-dimensional interoceptive comparison figures.

Publication-quality visualizations comparing interoceptive *topic* and *domain*
distributions across drug classes, gender, experience difficulty, and social
setting.  Uses BERTopic topic assignments from the topic analysis pipeline.

Supports both raw topic_analysis.py output and domain-enriched LLM-reduced
output (with `intero_domain` column).  Domain-level figures (fig11-fig13) are
only generated when the `intero_domain` column is present.

Usage:
    .venv/Scripts/python.exe src/visualization/intero_comparison_figures.py
    .venv/Scripts/python.exe src/visualization/intero_comparison_figures.py --input results/topic_analysis/pos-repr/llm_reduced/
    .venv/Scripts/python.exe src/visualization/intero_comparison_figures.py --figures fig1 fig11 fig12
    .venv/Scripts/python.exe src/visualization/intero_comparison_figures.py --dpi 150 --min-n 50
"""

import argparse
import sys
from pathlib import Path
from math import pi

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats as sp_stats
from statsmodels.stats.multitest import multipletests
import warnings

warnings.filterwarnings("ignore")

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import (  # noqa: E402
    DIFFICULTY_CATS,
    DOMAIN_COLORS,
    DOMAIN_ORDER,
    DRUG_CLASS_COLORS,
    DRUG_CLASS_ORDER,
    SOCIAL_CATS,
    apply_figure_style,
)
from src.core.style import DOMAIN_LABELS_SHORT as DOMAIN_LABELS  # noqa: E402
from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
apply_figure_style()


# ---------------------------------------------------------------------------
# Data loading — builds report-level topic proportions
# ---------------------------------------------------------------------------

def load_data(input_dir: Path, top_n: int):
    """Load topic sentences, aggregate to report-level topic proportions.

    Returns:
        report_df: One row per report with topic proportion columns + metadata.
        topic_labels: dict {topic_id: short label string}.
        topic_cols: list of column names for the top N topic proportions.
        topic_summary: the raw topic_summary DataFrame.
    """
    # Load sentence-level data
    sent_path = input_dir / "sentences_with_topics.parquet"
    sdf = apply_report_classes(pd.read_parquet(sent_path))  # report-level class; drops "Excluded"
    print(f"  Loaded {len(sdf):,} sentences from {sent_path.name}")
    print(f"  {sdf['exp_id'].nunique():,} unique reports")

    # Load topic summary for labels
    summary = pd.read_csv(input_dir / "topic_summary.csv")
    print(f"  {len(summary)} topics in summary")

    # Identify top N non-outlier topics
    top_topics = (
        summary[summary["topic_id"] != -1]
        .nlargest(top_n, "count")["topic_id"]
        .tolist()
    )

    # Build short labels
    topic_labels = {}
    for tid in top_topics:
        row = summary[summary["topic_id"] == tid]
        if not row.empty:
            words = row.iloc[0]["top_words"]
            if isinstance(words, str):
                short = ", ".join(words.split(", ")[:3])
            else:
                short = ""
            topic_labels[tid] = f"T{tid}: {short}"
        else:
            topic_labels[tid] = f"T{tid}"

    # --- Aggregate to report level ---
    # For each report, compute fraction of interoceptive sentences in each top topic
    # Denominator = total interoceptive sentences for that report

    # Only non-outlier sentences count toward proportions
    sdf_valid = sdf[sdf["topic"] != -1].copy()

    # Total interoceptive sentences per report
    report_totals = sdf_valid.groupby("exp_id").size().rename("n_intero_sentences")

    # Count per topic per report
    topic_counts = (
        sdf_valid[sdf_valid["topic"].isin(top_topics)]
        .groupby(["exp_id", "topic"])
        .size()
        .unstack(fill_value=0)
    )

    # Ensure all top topics present as columns
    for tid in top_topics:
        if tid not in topic_counts.columns:
            topic_counts[tid] = 0
    topic_counts = topic_counts[top_topics]

    # Convert to proportions (fraction of this report's intero sentences)
    report_props = topic_counts.div(report_totals, axis=0).fillna(0)
    topic_cols = [f"topic_{tid}_prop" for tid in top_topics]
    report_props.columns = topic_cols

    # Grab report-level metadata (first sentence per report)
    meta_cols = ["exp_id", "drug_class", "gender", "categories",
                 "age", "primary_substance_normalized"]
    meta_cols = [c for c in meta_cols if c in sdf.columns]
    report_meta = sdf.drop_duplicates(subset="exp_id")[meta_cols].set_index("exp_id")

    # Also compute total interoceptive sentence count per report
    all_intero = sdf.groupby("exp_id").size().rename("n_total_sentences")

    # Merge
    report_df = report_props.join(report_meta, how="left").join(report_totals).join(all_intero)
    report_df = report_df.reset_index()

    # Compute interoceptive rate (fraction of non-outlier sentences)
    report_df["intero_topic_rate"] = (
        report_df["n_intero_sentences"] / report_df["n_total_sentences"]
    ).fillna(0)

    print(f"  Report-level data: {len(report_df):,} reports, {len(topic_cols)} topic columns")

    return report_df, topic_labels, topic_cols, summary, top_topics


def load_domain_data(input_dir: Path, report_df: pd.DataFrame):
    """Add domain-level proportions to the report DataFrame.

    Reads the sentence-level intero_domain column, aggregates to report-level
    domain proportions (fraction of non-outlier interoceptive sentences in each
    domain).

    Returns:
        report_df with domain proportion columns added, or None if intero_domain
        is not available.
        domain_cols: list of domain proportion column names, or [].
    """
    sent_path = input_dir / "sentences_with_topics.parquet"
    sdf = pd.read_parquet(sent_path, columns=["exp_id", "topic", "intero_domain"])

    # Only non-outlier interoceptive sentences
    sdf_valid = sdf[(sdf["topic"] != -1)].copy()

    # Exclude non_interoceptive and empty for domain proportions
    intero_domains = set(DOMAIN_ORDER)
    sdf_domain = sdf_valid[sdf_valid["intero_domain"].isin(intero_domains)]

    # Total non-outlier sentences per report (denominator)
    report_totals = sdf_valid.groupby("exp_id").size().rename("_dom_total")

    # Count per domain per report
    domain_counts = (
        sdf_domain
        .groupby(["exp_id", "intero_domain"])
        .size()
        .unstack(fill_value=0)
    )

    # Ensure all domains present
    for d in DOMAIN_ORDER:
        if d not in domain_counts.columns:
            domain_counts[d] = 0
    domain_counts = domain_counts[DOMAIN_ORDER]

    # Convert to proportions
    domain_props = domain_counts.div(report_totals, axis=0).fillna(0)
    domain_cols = [f"domain_{d}_prop" for d in DOMAIN_ORDER]
    domain_props.columns = domain_cols

    # Merge into report_df
    report_df = report_df.set_index("exp_id").join(domain_props, how="left").reset_index()
    for col in domain_cols:
        report_df[col] = report_df[col].fillna(0)

    # Clean up temp column
    if "_dom_total" in report_df.columns:
        report_df.drop(columns=["_dom_total"], inplace=True, errors="ignore")

    print(f"  Added {len(domain_cols)} domain proportion columns")
    return report_df, domain_cols


def _extract_categories(df):
    """Build exp_id -> list of category strings."""
    cat_map = {}
    for _, row in df.iterrows():
        cats = row.get("categories")
        if cats is None:
            continue
        if isinstance(cats, str):
            cats = [c.strip() for c in cats.split(",")]
        elif hasattr(cats, "__iter__"):
            cats = list(cats)
        else:
            continue
        cat_map[row["exp_id"]] = cats
    return cat_map


def _assign_difficulty(df, cat_map):
    """Assign Difficult / Positive / None."""
    labels = []
    for _, row in df.iterrows():
        cats = set(cat_map.get(row["exp_id"], []))
        is_diff = bool(cats & set(DIFFICULTY_CATS["Difficult"]))
        is_pos = bool(cats & set(DIFFICULTY_CATS["Positive"]))
        if is_diff:
            labels.append("Difficult")
        elif is_pos:
            labels.append("Positive")
        else:
            labels.append(None)
    return labels


def _assign_social(df, cat_map):
    """Assign Alone / Small Group / Large/Public / None."""
    labels = []
    for _, row in df.iterrows():
        cats = set(cat_map.get(row["exp_id"], []))
        found = None
        for label, match_cats in SOCIAL_CATS.items():
            if cats & set(match_cats):
                found = label
                break
        labels.append(found)
    return labels


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def _cohens_d(group1, group2):
    """Cohen's d with pooled SD."""
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    m1, m2 = group1.mean(), group2.mean()
    s1, s2 = group1.std(ddof=1), group2.std(ddof=1)
    pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    if pooled == 0:
        return 0.0
    return (m1 - m2) / pooled


def _cohens_d_ci(d, n1, n2, alpha=0.05):
    """Approximate 95% CI for Cohen's d."""
    se = np.sqrt((n1 + n2) / (n1 * n2) + d**2 / (2 * (n1 + n2)))
    z = sp_stats.norm.ppf(1 - alpha / 2)
    return d - z * se, d + z * se


def _fdr_correct(p_values):
    """FDR (Benjamini-Hochberg) correction."""
    if len(p_values) == 0:
        return np.array([])
    _, corrected, _, _ = multipletests(p_values, method="fdr_bh")
    return corrected


def _sig_stars(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""


def _save_fig(fig, path_stem: Path, dpi: int):
    for fmt in ["png", "pdf"]:
        fig.savefig(f"{path_stem}.{fmt}", dpi=dpi,
                    bbox_inches="tight", facecolor="white")
    print(f"  Saved {path_stem.name}.png/pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 1: Drug class x topic heatmap with FDR significance
# ---------------------------------------------------------------------------

def fig_domain_drug_heatmap(df, topic_cols, topic_labels, top_topics,
                            output_dir, dpi, min_n):
    """Z-score heatmap of drug class x topic proportions."""
    print("Creating fig1_topic_drug_heatmap ...")

    classes = [c for c in DRUG_CLASS_ORDER
               if (df["drug_class"] == c).sum() >= min_n]
    sub = df[df["drug_class"].isin(classes)]

    profiles_raw = sub.groupby("drug_class")[topic_cols].mean().loc[classes]
    col_labels = [topic_labels[tid] for tid in top_topics]
    profiles_raw.columns = col_labels

    profiles_z = (profiles_raw - profiles_raw.mean()) / profiles_raw.std()

    # FDR-corrected ANOVA per topic
    p_vals = []
    for col in topic_cols:
        groups = [g[col].values for _, g in sub.groupby("drug_class") if len(g) >= min_n]
        if len(groups) >= 2:
            _, p = sp_stats.f_oneway(*groups)
            p_vals.append(p)
        else:
            p_vals.append(1.0)
    p_corrected = _fdr_correct(p_vals)

    counts = sub["drug_class"].value_counts()
    row_labels = [f"{c} (n={counts.get(c, 0):,})" for c in classes]

    fig, ax = plt.subplots(figsize=(max(10, len(topic_cols) * 0.8 + 2), 6))
    vmax = np.nanmax(np.abs(profiles_z.values))
    if vmax == 0:
        vmax = 1
    im = ax.imshow(profiles_z.values, cmap="RdBu_r", aspect="auto",
                   vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10)

    # Annotate raw proportions
    for i in range(profiles_z.shape[0]):
        for j in range(profiles_z.shape[1]):
            z = profiles_z.values[i, j]
            raw = profiles_raw.values[i, j]
            color = "white" if abs(z) > vmax * 0.6 else "black"
            ax.text(j, i, f"{raw:.1%}", ha="center", va="center",
                    fontsize=7, color=color)

    # Significance markers above columns
    for j, p in enumerate(p_corrected):
        stars = _sig_stars(p)
        if stars:
            ax.text(j, -0.7, stars, ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color="#333333")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Z-score (within topic)", fontsize=10)

    ax.set_title(
        "Interoceptive Topic Proportions by Drug Class\n"
        "(z-score normalized; values = proportion of report's intero sentences;\n"
        "column markers = FDR-corrected ANOVA)",
        fontsize=12, fontweight="bold", pad=20,
    )

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig1_topic_drug_heatmap", dpi)
    return profiles_raw, p_corrected


# ---------------------------------------------------------------------------
# Fig 2: Effect size forest plot
# ---------------------------------------------------------------------------

def fig_effect_size_forest(df, topic_cols, topic_labels, top_topics,
                           output_dir, dpi, min_n):
    """Forest plot of Cohen's d for each drug class vs rest, per topic."""
    print("Creating fig2_effect_size_forest ...")

    classes = [c for c in DRUG_CLASS_ORDER
               if (df["drug_class"] == c).sum() >= min_n]

    rows = []
    for cls in classes:
        group = df[df["drug_class"] == cls]
        rest = df[df["drug_class"] != cls]
        for tid, col in zip(top_topics, topic_cols):
            d = _cohens_d(group[col], rest[col])
            ci_lo, ci_hi = _cohens_d_ci(d, len(group), len(rest))
            rows.append({
                "drug_class": cls, "topic": topic_labels[tid],
                "d": d, "ci_lo": ci_lo, "ci_hi": ci_hi,
            })

    eff = pd.DataFrame(rows)
    eff = eff[eff["d"].abs() > 0.2].copy()
    eff = eff.sort_values("d", ascending=True).reset_index(drop=True)

    if eff.empty:
        print("  No effects with |d| > 0.2 found, skipping.")
        return

    fig, ax = plt.subplots(figsize=(10, max(6, len(eff) * 0.3)))

    y_pos = np.arange(len(eff))
    colors = [DRUG_CLASS_COLORS.get(c, "#808080") for c in eff["drug_class"]]

    ax.barh(y_pos, eff["d"].values,
            xerr=[eff["d"] - eff["ci_lo"], eff["ci_hi"] - eff["d"]],
            color=colors, edgecolor="#333333", linewidth=0.5, alpha=0.85,
            capsize=3, height=0.7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"{r['drug_class']} — {r['topic']}" for _, r in eff.iterrows()],
        fontsize=8,
    )
    ax.axvline(0, color="#333333", linewidth=1, linestyle="--", alpha=0.5)
    ax.axvline(-0.2, color="#999999", linewidth=0.5, linestyle=":", alpha=0.5)
    ax.axvline(0.2, color="#999999", linewidth=0.5, linestyle=":", alpha=0.5)

    ax.set_xlabel("Cohen's d (drug class vs. all others)", fontsize=11)
    ax.set_title("Effect Size Forest Plot — Drug Class Topic Profiles\n"
                 "(filtered to |d| > 0.2; error bars = 95% CI)",
                 fontsize=13, fontweight="bold", pad=15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig2_effect_size_forest", dpi)


# ---------------------------------------------------------------------------
# Fig 3: Drug spider overlay
# ---------------------------------------------------------------------------

def fig_drug_spider_overlay(df, topic_cols, topic_labels, top_topics,
                            output_dir, dpi, min_n):
    """Radar chart overlaying Psychedelic, Dissociative, Empathogen, Opioid."""
    print("Creating fig3_drug_spider_overlay ...")

    overlay_classes = ["Psychedelic", "Dissociative", "Empathogen", "Opioid"]
    overlay_classes = [c for c in overlay_classes
                       if (df["drug_class"] == c).sum() >= min_n]

    sub = df[df["drug_class"].isin(overlay_classes)]
    profiles_raw = sub.groupby("drug_class")[topic_cols].mean()

    # Z-score within topic for comparable scale
    profiles_z = (profiles_raw - profiles_raw.mean()) / profiles_raw.std()
    min_val = profiles_z.values.min()
    profiles_shifted = profiles_z - min_val + 0.5

    N = len(top_topics)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    counts = df["drug_class"].value_counts()
    for cls in overlay_classes:
        values = [profiles_shifted.loc[cls, c] for c in topic_cols]
        values += values[:1]
        color = DRUG_CLASS_COLORS.get(cls, "#808080")
        n = counts.get(cls, 0)
        ax.plot(angles, values, "o-", linewidth=2.5, color=color,
                markersize=6, label=f"{cls} (n={n:,})", alpha=0.85)
        ax.fill(angles, values, alpha=0.08, color=color)

    labels = [topic_labels[tid] for tid in top_topics]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=8, fontweight="medium", color="#333333")

    for label, angle in zip(ax.get_xticklabels(), angles[:-1]):
        if angle in (0, pi):
            label.set_horizontalalignment("center")
        elif 0 < angle < pi:
            label.set_horizontalalignment("left")
        else:
            label.set_horizontalalignment("right")

    max_val = profiles_shifted.values.max() * 1.1
    ax.set_ylim(0, max_val)

    center = 0.5 - min_val
    yticks = [center - 1, center, center + 1, center + 2]
    yticks = [t for t in yticks if 0 < t < max_val]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{(t - center):+.1f}" for t in yticks],
                       size=9, color="#666666")

    ax.yaxis.grid(True, color="#CCCCCC", linestyle="-", linewidth=0.5, alpha=0.7)
    ax.xaxis.grid(True, color="#CCCCCC", linestyle="-", linewidth=0.5, alpha=0.7)
    ax.spines["polar"].set_visible(False)

    legend = ax.legend(
        loc="upper left", bbox_to_anchor=(1.08, 1.02), fontsize=10,
        frameon=True, fancybox=False, edgecolor="#CCCCCC",
        framealpha=1, borderpad=0.8,
    )
    legend.get_frame().set_linewidth(0.5)

    ax.set_title(
        "Interoceptive Topic Profiles: Key Drug Classes\n"
        "(z-score normalized within topic)",
        fontsize=14, fontweight="bold", color="#1a1a1a", pad=25,
    )

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig3_drug_spider_overlay", dpi)


# ---------------------------------------------------------------------------
# Fig 4: Gender x topic bars
# ---------------------------------------------------------------------------

def fig_gender_domain_bars(df, topic_cols, topic_labels, top_topics,
                           output_dir, dpi, min_n):
    """Two-panel: (A) total intero topic rate by gender, (B) topic breakdown with CI."""
    print("Creating fig4_gender_topic_bars ...")

    df_g = df[df["gender"].isin(["Male", "Female"])].copy()
    if df_g["gender"].value_counts().min() < min_n:
        print("  Insufficient gender data, skipping.")
        return

    genders = ["Male", "Female"]
    colors = {"Male": "#4A90A4", "Female": "#D4726A"}

    # Per-topic t-tests (FDR corrected)
    p_vals = []
    for col in topic_cols:
        m = df_g.loc[df_g["gender"] == "Male", col]
        f = df_g.loc[df_g["gender"] == "Female", col]
        _, p = sp_stats.ttest_ind(m, f, equal_var=False)
        p_vals.append(p)
    p_corrected = _fdr_correct(p_vals)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    gridspec_kw={"width_ratios": [1, 3]})

    # Panel A: total intero topic rate
    for i, g in enumerate(genders):
        gd = df_g[df_g["gender"] == g]["intero_topic_rate"]
        m_val, sem = gd.mean(), gd.std() / np.sqrt(len(gd))
        ax1.bar(i, m_val, yerr=1.96 * sem, color=colors[g],
                edgecolor="#333333", linewidth=0.8, capsize=8, alpha=0.85)
        ax1.text(i, m_val + 1.96 * sem + 0.01, f"n={len(gd):,}",
                 ha="center", fontsize=9)

    ax1.set_xticks(range(len(genders)))
    ax1.set_xticklabels(genders, fontsize=11)
    ax1.set_ylabel("Intero Topic Rate (non-outlier fraction)", fontsize=10)
    ax1.set_title("(A) Total Rate", fontsize=13, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: topic breakdown
    x = np.arange(len(topic_cols))
    width = 0.35
    for gi, g in enumerate(genders):
        gdata = df_g[df_g["gender"] == g]
        means = [gdata[c].mean() for c in topic_cols]
        sems = [gdata[c].std() / np.sqrt(len(gdata)) * 1.96 for c in topic_cols]
        offset = -width / 2 if gi == 0 else width / 2
        ax2.bar(x + offset, means, width, yerr=sems,
                label=f"{g} (n={len(gdata):,})", color=colors[g],
                edgecolor="#333333", linewidth=0.5, capsize=3,
                alpha=0.85, error_kw={"linewidth": 1})

    # Significance stars
    max_heights = []
    for j in range(len(topic_cols)):
        vals = [df_g.loc[df_g["gender"] == g, topic_cols[j]].mean() for g in genders]
        max_heights.append(max(vals))
    for j, p in enumerate(p_corrected):
        stars = _sig_stars(p)
        if stars:
            ax2.text(j, max_heights[j] * 1.15, stars, ha="center",
                     fontsize=9, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([topic_labels[tid] for tid in top_topics],
                        rotation=55, ha="right", fontsize=8)
    ax2.set_ylabel("Mean Topic Proportion", fontsize=10)
    ax2.set_title("(B) Topic Breakdown (95% CI)", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Gender Differences in Interoceptive Topic Distributions",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig4_gender_topic_bars", dpi)
    return p_corrected


# ---------------------------------------------------------------------------
# Fig 5: Gender x drug class interaction heatmap
# ---------------------------------------------------------------------------

def fig_gender_drug_interaction(df, topic_cols, topic_labels, top_topics,
                                output_dir, dpi, min_n):
    """Heatmap of Cohen's d (Female - Male) within each drug class x topic."""
    print("Creating fig5_gender_drug_interaction ...")

    df_g = df[df["gender"].isin(["Male", "Female"])].copy()
    classes = [c for c in DRUG_CLASS_ORDER
               if ((df_g["drug_class"] == c) & (df_g["gender"] == "Male")).sum() >= min_n // 2
               and ((df_g["drug_class"] == c) & (df_g["gender"] == "Female")).sum() >= min_n // 2]

    if len(classes) < 2:
        print("  Insufficient data for gender x drug interaction, skipping.")
        return

    d_vals = np.zeros((len(classes), len(topic_cols)))
    for i, cls in enumerate(classes):
        for j, col in enumerate(topic_cols):
            f_vals = df_g.loc[(df_g["drug_class"] == cls) & (df_g["gender"] == "Female"), col]
            m_vals = df_g.loc[(df_g["drug_class"] == cls) & (df_g["gender"] == "Male"), col]
            d_vals[i, j] = _cohens_d(f_vals, m_vals)

    fig, ax = plt.subplots(figsize=(max(10, len(topic_cols) * 0.8 + 2), 8))
    vmax = max(0.3, np.nanmax(np.abs(d_vals)))
    im = ax.imshow(d_vals, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(topic_cols)))
    ax.set_xticklabels([topic_labels[tid] for tid in top_topics],
                       rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=10)

    for i in range(len(classes)):
        for j in range(len(topic_cols)):
            v = d_vals[i, j]
            color = "white" if abs(v) > vmax * 0.6 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=7, color=color)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Cohen's d (Female − Male)", fontsize=10)

    ax.set_title(
        "Gender Effect on Topic Proportions Within Drug Classes\n"
        "(positive = higher in females)",
        fontsize=13, fontweight="bold", pad=15,
    )
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig5_gender_drug_interaction", dpi)


# ---------------------------------------------------------------------------
# Fig 6: Difficulty x topic bars
# ---------------------------------------------------------------------------

def fig_difficulty_domain_bars(df, cat_map, topic_cols, topic_labels, top_topics,
                               output_dir, dpi, min_n):
    """Two-panel: (A) total rate by difficulty, (B) topic breakdown."""
    print("Creating fig6_difficulty_topic_bars ...")

    df = df.copy()
    df["difficulty"] = _assign_difficulty(df, cat_map)
    df_d = df[df["difficulty"].notna()].copy()

    groups = ["Difficult", "Positive"]
    for g in groups:
        if (df_d["difficulty"] == g).sum() < min_n:
            print(f"  Insufficient data for {g} group, skipping.")
            return

    colors = {"Difficult": "#E74C3C", "Positive": "#2ECC71"}

    p_vals = []
    for col in topic_cols:
        diff = df_d.loc[df_d["difficulty"] == "Difficult", col]
        pos = df_d.loc[df_d["difficulty"] == "Positive", col]
        _, p = sp_stats.ttest_ind(diff, pos, equal_var=False)
        p_vals.append(p)
    p_corrected = _fdr_correct(p_vals)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    gridspec_kw={"width_ratios": [1, 3]})

    # Panel A
    stats_d = df_d.groupby("difficulty").agg(
        total_mean=("intero_topic_rate", "mean"),
        total_std=("intero_topic_rate", "std"),
        total_n=("intero_topic_rate", "count"),
    )
    for i, g in enumerate(groups):
        m = stats_d.loc[g, "total_mean"]
        sem = stats_d.loc[g, "total_std"] / np.sqrt(stats_d.loc[g, "total_n"])
        n = int(stats_d.loc[g, "total_n"])
        ax1.bar(i, m, yerr=1.96 * sem, color=colors[g],
                edgecolor="#333333", linewidth=0.8, capsize=8, alpha=0.85)
        ax1.text(i, m + 1.96 * sem + 0.01, f"n={n:,}", ha="center", fontsize=9)

    ax1.set_xticks(range(len(groups)))
    ax1.set_xticklabels(groups, fontsize=11)
    ax1.set_ylabel("Intero Topic Rate", fontsize=10)
    ax1.set_title("(A) Total Rate", fontsize=13, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B
    x = np.arange(len(topic_cols))
    width = 0.35
    for gi, g in enumerate(groups):
        gdata = df_d[df_d["difficulty"] == g]
        means = [gdata[c].mean() for c in topic_cols]
        sems = [gdata[c].std() / np.sqrt(len(gdata)) * 1.96 for c in topic_cols]
        offset = -width / 2 if gi == 0 else width / 2
        ax2.bar(x + offset, means, width, yerr=sems,
                label=f"{g} (n={len(gdata):,})", color=colors[g],
                edgecolor="#333333", linewidth=0.5, capsize=3,
                alpha=0.85, error_kw={"linewidth": 1})

    max_heights = []
    for j in range(len(topic_cols)):
        vals = [df_d.loc[df_d["difficulty"] == g, topic_cols[j]].mean() for g in groups]
        max_heights.append(max(vals))
    for j, p in enumerate(p_corrected):
        stars = _sig_stars(p)
        if stars:
            ax2.text(j, max_heights[j] * 1.15, stars, ha="center",
                     fontsize=9, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([topic_labels[tid] for tid in top_topics],
                        rotation=55, ha="right", fontsize=8)
    ax2.set_ylabel("Mean Topic Proportion", fontsize=10)
    ax2.set_title("(B) Topic Breakdown (95% CI)", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Difficult vs Positive Experience Topic Distributions",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig6_difficulty_topic_bars", dpi)
    return p_corrected


# ---------------------------------------------------------------------------
# Fig 7: Difficulty x drug class heatmap
# ---------------------------------------------------------------------------

def fig_difficulty_drug_heatmap(df, cat_map, topic_cols, topic_labels, top_topics,
                                output_dir, dpi, min_n):
    """Z-score heatmap of (Difficult - Positive) difference per drug class x topic."""
    print("Creating fig7_difficulty_drug_heatmap ...")

    df = df.copy()
    df["difficulty"] = _assign_difficulty(df, cat_map)
    df_d = df[df["difficulty"].notna()].copy()

    classes = []
    for cls in DRUG_CLASS_ORDER:
        n_diff = ((df_d["drug_class"] == cls) & (df_d["difficulty"] == "Difficult")).sum()
        n_pos = ((df_d["drug_class"] == cls) & (df_d["difficulty"] == "Positive")).sum()
        if n_diff >= min_n // 2 and n_pos >= min_n // 2:
            classes.append(cls)

    if len(classes) < 2:
        print("  Insufficient data for difficulty x drug heatmap, skipping.")
        return

    diff_vals = np.zeros((len(classes), len(topic_cols)))
    for i, cls in enumerate(classes):
        for j, col in enumerate(topic_cols):
            d_mean = df_d.loc[(df_d["drug_class"] == cls) &
                              (df_d["difficulty"] == "Difficult"), col].mean()
            p_mean = df_d.loc[(df_d["drug_class"] == cls) &
                              (df_d["difficulty"] == "Positive"), col].mean()
            diff_vals[i, j] = d_mean - p_mean

    # Z-score within topic (column)
    z_vals = np.zeros_like(diff_vals)
    for j in range(len(topic_cols)):
        col_data = diff_vals[:, j]
        mean, std = col_data.mean(), col_data.std()
        z_vals[:, j] = (col_data - mean) / std if std > 0 else 0

    fig, ax = plt.subplots(figsize=(max(10, len(topic_cols) * 0.8 + 2), 8))
    vmax = max(0.5, np.nanmax(np.abs(z_vals)))
    im = ax.imshow(z_vals, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(topic_cols)))
    ax.set_xticklabels([topic_labels[tid] for tid in top_topics],
                       rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=10)

    for i in range(len(classes)):
        for j in range(len(topic_cols)):
            z = z_vals[i, j]
            raw = diff_vals[i, j]
            color = "white" if abs(z) > vmax * 0.6 else "black"
            ax.text(j, i, f"{raw:.3f}", ha="center", va="center",
                    fontsize=7, color=color)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Z-score (within topic)", fontsize=10)

    ax.set_title(
        "Difficult − Positive Topic Proportion Difference by Drug Class\n"
        "(z-score normalized; values = raw proportion difference)",
        fontsize=12, fontweight="bold", pad=15,
    )
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig7_difficulty_drug_heatmap", dpi)


# ---------------------------------------------------------------------------
# Fig 8: Social setting bars
# ---------------------------------------------------------------------------

def fig_social_setting_bars(df, cat_map, topic_cols, topic_labels, top_topics,
                            output_dir, dpi, min_n):
    """Two-panel: (A) total rate by setting, (B) topic breakdown."""
    print("Creating fig8_social_topic_bars ...")

    df = df.copy()
    df["social"] = _assign_social(df, cat_map)
    df_s = df[df["social"].notna()].copy()

    groups = ["Alone", "Small Group", "Large/Public"]
    groups = [g for g in groups if (df_s["social"] == g).sum() >= min_n]

    if len(groups) < 2:
        print("  Insufficient social setting data, skipping.")
        return

    colors_s = {"Alone": "#3498DB", "Small Group": "#F39C12", "Large/Public": "#9B59B6"}

    p_vals = []
    for col in topic_cols:
        grps = [df_s.loc[df_s["social"] == g, col].values for g in groups]
        if len(grps) >= 2:
            _, p = sp_stats.f_oneway(*grps)
            p_vals.append(p)
        else:
            p_vals.append(1.0)
    p_corrected = _fdr_correct(p_vals)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    gridspec_kw={"width_ratios": [1, 3]})

    # Panel A
    stats_s = df_s.groupby("social").agg(
        total_mean=("intero_topic_rate", "mean"),
        total_std=("intero_topic_rate", "std"),
        total_n=("intero_topic_rate", "count"),
    )
    for i, g in enumerate(groups):
        m = stats_s.loc[g, "total_mean"]
        sem = stats_s.loc[g, "total_std"] / np.sqrt(stats_s.loc[g, "total_n"])
        n = int(stats_s.loc[g, "total_n"])
        ax1.bar(i, m, yerr=1.96 * sem, color=colors_s.get(g, "#808080"),
                edgecolor="#333333", linewidth=0.8, capsize=8, alpha=0.85)
        ax1.text(i, m + 1.96 * sem + 0.01, f"n={n:,}", ha="center", fontsize=9)

    ax1.set_xticks(range(len(groups)))
    ax1.set_xticklabels(groups, fontsize=10, rotation=15, ha="right")
    ax1.set_ylabel("Intero Topic Rate", fontsize=10)
    ax1.set_title("(A) Total Rate", fontsize=13, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B
    x = np.arange(len(topic_cols))
    width = 0.8 / len(groups)
    for gi, g in enumerate(groups):
        gdata = df_s[df_s["social"] == g]
        means = [gdata[c].mean() for c in topic_cols]
        sems = [gdata[c].std() / np.sqrt(len(gdata)) * 1.96 for c in topic_cols]
        offset = (gi - len(groups) / 2 + 0.5) * width
        ax2.bar(x + offset, means, width, yerr=sems,
                label=f"{g} (n={len(gdata):,})", color=colors_s.get(g, "#808080"),
                edgecolor="#333333", linewidth=0.5, capsize=2,
                alpha=0.85, error_kw={"linewidth": 1})

    max_heights = []
    for j in range(len(topic_cols)):
        vals = [df_s.loc[df_s["social"] == g, topic_cols[j]].mean() for g in groups]
        max_heights.append(max(vals))
    for j, p in enumerate(p_corrected):
        stars = _sig_stars(p)
        if stars:
            ax2.text(j, max_heights[j] * 1.15, stars, ha="center",
                     fontsize=9, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([topic_labels[tid] for tid in top_topics],
                        rotation=55, ha="right", fontsize=8)
    ax2.set_ylabel("Mean Topic Proportion", fontsize=10)
    ax2.set_title("(B) Topic Breakdown (95% CI)", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Interoceptive Topics by Social Setting",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig8_social_topic_bars", dpi)
    return p_corrected


# ---------------------------------------------------------------------------
# Fig 9: Social x drug class interaction
# ---------------------------------------------------------------------------

def fig_social_drug_interaction(df, cat_map, topic_cols, topic_labels, top_topics,
                                output_dir, dpi, min_n):
    """Heatmap of setting effects within each drug class x topic."""
    print("Creating fig9_social_drug_interaction ...")

    df = df.copy()
    df["social"] = _assign_social(df, cat_map)
    df_s = df[df["social"].notna()].copy()

    classes = []
    for cls in DRUG_CLASS_ORDER:
        n_alone = ((df_s["drug_class"] == cls) & (df_s["social"] == "Alone")).sum()
        n_group = ((df_s["drug_class"] == cls) & (df_s["social"] == "Small Group")).sum()
        if n_alone >= min_n // 2 and n_group >= min_n // 2:
            classes.append(cls)

    if len(classes) < 2:
        print("  Insufficient data for social x drug interaction, skipping.")
        return

    d_vals = np.zeros((len(classes), len(topic_cols)))
    for i, cls in enumerate(classes):
        for j, col in enumerate(topic_cols):
            alone = df_s.loc[(df_s["drug_class"] == cls) &
                             (df_s["social"] == "Alone"), col]
            group = df_s.loc[(df_s["drug_class"] == cls) &
                             (df_s["social"] == "Small Group"), col]
            d_vals[i, j] = _cohens_d(alone, group)

    fig, ax = plt.subplots(figsize=(max(10, len(topic_cols) * 0.8 + 2), 8))
    vmax = max(0.3, np.nanmax(np.abs(d_vals)))
    im = ax.imshow(d_vals, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(topic_cols)))
    ax.set_xticklabels([topic_labels[tid] for tid in top_topics],
                       rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=10)

    for i in range(len(classes)):
        for j in range(len(topic_cols)):
            v = d_vals[i, j]
            color = "white" if abs(v) > vmax * 0.6 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=7, color=color)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Cohen's d (Alone − Small Group)", fontsize=10)

    ax.set_title(
        "Social Setting Effect on Topic Proportions by Drug Class\n"
        "(positive = higher when alone)",
        fontsize=13, fontweight="bold", pad=15,
    )
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig9_social_drug_interaction", dpi)


# ---------------------------------------------------------------------------
# Fig 11: Drug class x interoceptive domain heatmap
# ---------------------------------------------------------------------------

def fig_domain_drug_domain_heatmap(df, domain_cols, output_dir, dpi, min_n):
    """Z-score heatmap of drug class x interoceptive domain proportions."""
    print("Creating fig11_domain_drug_heatmap ...")

    classes = [c for c in DRUG_CLASS_ORDER
               if (df["drug_class"] == c).sum() >= min_n]
    sub = df[df["drug_class"].isin(classes)]

    col_labels = [DOMAIN_LABELS[d] for d in DOMAIN_ORDER]
    profiles_raw = sub.groupby("drug_class")[domain_cols].mean().loc[classes]
    profiles_raw.columns = col_labels

    profiles_z = (profiles_raw - profiles_raw.mean()) / profiles_raw.std()

    # FDR-corrected ANOVA per domain
    p_vals = []
    for col in domain_cols:
        groups = [g[col].values for _, g in sub.groupby("drug_class") if len(g) >= min_n]
        if len(groups) >= 2:
            _, p = sp_stats.f_oneway(*groups)
            p_vals.append(p)
        else:
            p_vals.append(1.0)
    p_corrected = _fdr_correct(p_vals)

    counts = sub["drug_class"].value_counts()
    row_labels = [f"{c} (n={counts.get(c, 0):,})" for c in classes]

    fig, ax = plt.subplots(figsize=(12, 6))
    vmax = np.nanmax(np.abs(profiles_z.values))
    if vmax == 0:
        vmax = 1
    im = ax.imshow(profiles_z.values, cmap="RdBu_r", aspect="auto",
                   vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10)

    # Annotate raw proportions
    for i in range(profiles_z.shape[0]):
        for j in range(profiles_z.shape[1]):
            z = profiles_z.values[i, j]
            raw = profiles_raw.values[i, j]
            color = "white" if abs(z) > vmax * 0.6 else "black"
            ax.text(j, i, f"{raw:.1%}", ha="center", va="center",
                    fontsize=9, color=color)

    # Significance markers
    for j, p in enumerate(p_corrected):
        stars = _sig_stars(p)
        if stars:
            ax.text(j, -0.7, stars, ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color="#333333")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Z-score (within domain)", fontsize=10)

    ax.set_title(
        "Interoceptive Domain Proportions by Drug Class\n"
        "(z-score normalized; values = proportion of report's intero sentences;\n"
        "column markers = FDR-corrected ANOVA)",
        fontsize=12, fontweight="bold", pad=20,
    )

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig11_domain_drug_heatmap", dpi)


# ---------------------------------------------------------------------------
# Fig 12: Domain radar overlay
# ---------------------------------------------------------------------------

def fig_domain_radar(df, domain_cols, output_dir, dpi, min_n):
    """Radar chart of interoceptive domain profiles for key drug classes."""
    print("Creating fig12_domain_radar ...")

    overlay_classes = ["Psychedelic", "Dissociative", "Empathogen",
                       "Stimulant", "Opioid", "Deliriant"]
    overlay_classes = [c for c in overlay_classes
                       if (df["drug_class"] == c).sum() >= min_n]

    sub = df[df["drug_class"].isin(overlay_classes)]
    profiles_raw = sub.groupby("drug_class")[domain_cols].mean()

    # Z-score within domain for comparable scale
    profiles_z = (profiles_raw - profiles_raw.mean()) / profiles_raw.std()
    min_val = profiles_z.values.min()
    profiles_shifted = profiles_z - min_val + 0.5

    N = len(DOMAIN_ORDER)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    counts = df["drug_class"].value_counts()
    for cls in overlay_classes:
        values = [profiles_shifted.loc[cls, c] for c in domain_cols]
        values += values[:1]
        color = DRUG_CLASS_COLORS.get(cls, "#808080")
        n = counts.get(cls, 0)
        ax.plot(angles, values, "o-", linewidth=2.5, color=color,
                markersize=6, label=f"{cls} (n={n:,})", alpha=0.85)
        ax.fill(angles, values, alpha=0.06, color=color)

    labels = [DOMAIN_LABELS[d] for d in DOMAIN_ORDER]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=10, fontweight="medium", color="#333333")

    for label, angle in zip(ax.get_xticklabels(), angles[:-1]):
        if angle in (0, pi):
            label.set_horizontalalignment("center")
        elif 0 < angle < pi:
            label.set_horizontalalignment("left")
        else:
            label.set_horizontalalignment("right")

    max_val = profiles_shifted.values.max() * 1.1
    ax.set_ylim(0, max_val)

    center = 0.5 - min_val
    yticks = [center - 1, center, center + 1, center + 2]
    yticks = [t for t in yticks if 0 < t < max_val]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{(t - center):+.1f}" for t in yticks],
                       size=9, color="#666666")

    ax.yaxis.grid(True, color="#CCCCCC", linestyle="-", linewidth=0.5, alpha=0.7)
    ax.xaxis.grid(True, color="#CCCCCC", linestyle="-", linewidth=0.5, alpha=0.7)
    ax.spines["polar"].set_visible(False)

    legend = ax.legend(
        loc="upper left", bbox_to_anchor=(1.08, 1.02), fontsize=10,
        frameon=True, fancybox=False, edgecolor="#CCCCCC",
        framealpha=1, borderpad=0.8,
    )
    legend.get_frame().set_linewidth(0.5)

    ax.set_title(
        "Interoceptive Domain Profiles by Drug Class\n"
        "(z-score normalized within domain)",
        fontsize=14, fontweight="bold", color="#1a1a1a", pad=25,
    )

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig12_domain_radar", dpi)


# ---------------------------------------------------------------------------
# Fig 13: Domain effect size forest plot
# ---------------------------------------------------------------------------

def fig_domain_effect_forest(df, domain_cols, output_dir, dpi, min_n):
    """Forest plot of Cohen's d for each drug class vs rest, per domain."""
    print("Creating fig13_domain_effect_forest ...")

    classes = [c for c in DRUG_CLASS_ORDER
               if (df["drug_class"] == c).sum() >= min_n]

    rows = []
    for cls in classes:
        group = df[df["drug_class"] == cls]
        rest = df[df["drug_class"] != cls]
        for domain, col in zip(DOMAIN_ORDER, domain_cols):
            d = _cohens_d(group[col], rest[col])
            ci_lo, ci_hi = _cohens_d_ci(d, len(group), len(rest))
            rows.append({
                "drug_class": cls,
                "domain": DOMAIN_LABELS[domain],
                "d": d, "ci_lo": ci_lo, "ci_hi": ci_hi,
            })

    eff = pd.DataFrame(rows)
    # Filter to notable effects
    eff = eff[eff["d"].abs() > 0.1].copy()
    eff = eff.sort_values("d", ascending=True).reset_index(drop=True)

    if eff.empty:
        print("  No effects with |d| > 0.1 found, skipping.")
        return

    fig, ax = plt.subplots(figsize=(10, max(6, len(eff) * 0.32)))

    y_pos = np.arange(len(eff))
    colors = [DRUG_CLASS_COLORS.get(c, "#808080") for c in eff["drug_class"]]

    ax.barh(y_pos, eff["d"].values,
            xerr=[eff["d"] - eff["ci_lo"], eff["ci_hi"] - eff["d"]],
            color=colors, edgecolor="#333333", linewidth=0.5, alpha=0.85,
            capsize=3, height=0.7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"{r['drug_class']} — {r['domain']}" for _, r in eff.iterrows()],
        fontsize=9,
    )
    ax.axvline(0, color="#333333", linewidth=1, linestyle="--", alpha=0.5)
    ax.axvline(-0.2, color="#999999", linewidth=0.5, linestyle=":", alpha=0.5)
    ax.axvline(0.2, color="#999999", linewidth=0.5, linestyle=":", alpha=0.5)

    ax.set_xlabel("Cohen's d (drug class vs. all others)", fontsize=11)
    ax.set_title("Interoceptive Domain Effect Sizes by Drug Class\n"
                 "(filtered to |d| > 0.1; error bars = 95% CI)",
                 fontsize=13, fontweight="bold", pad=15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig13_domain_effect_forest", dpi)


# ---------------------------------------------------------------------------
# Fig 14: Domain x gender bars
# ---------------------------------------------------------------------------

def fig_domain_gender_bars(df, domain_cols, output_dir, dpi, min_n):
    """Two-panel: (A) total intero domain rate by gender, (B) domain breakdown."""
    print("Creating fig14_domain_gender_bars ...")

    df_g = df[df["gender"].isin(["Male", "Female"])].copy()
    if df_g["gender"].value_counts().min() < min_n:
        print("  Insufficient gender data, skipping.")
        return

    genders = ["Male", "Female"]
    colors = {"Male": "#4A90A4", "Female": "#D4726A"}
    dom_labels = [DOMAIN_LABELS[d] for d in DOMAIN_ORDER]

    # Total intero domain rate = sum of domain proportions
    df_g["_total_domain_rate"] = df_g[domain_cols].sum(axis=1)

    # Per-domain t-tests (FDR corrected)
    p_vals = []
    for col in domain_cols:
        m = df_g.loc[df_g["gender"] == "Male", col]
        f = df_g.loc[df_g["gender"] == "Female", col]
        _, p = sp_stats.ttest_ind(m, f, equal_var=False)
        p_vals.append(p)
    p_corrected = _fdr_correct(p_vals)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    gridspec_kw={"width_ratios": [1, 3]})

    # Panel A: total domain rate
    for i, g in enumerate(genders):
        gd = df_g[df_g["gender"] == g]["_total_domain_rate"]
        m_val, sem = gd.mean(), gd.std() / np.sqrt(len(gd))
        ax1.bar(i, m_val, yerr=1.96 * sem, color=colors[g],
                edgecolor="#333333", linewidth=0.8, capsize=8, alpha=0.85)
        ax1.text(i, m_val + 1.96 * sem + 0.005, f"n={len(gd):,}",
                 ha="center", fontsize=9)

    ax1.set_xticks(range(len(genders)))
    ax1.set_xticklabels(genders, fontsize=11)
    ax1.set_ylabel("Intero Domain Rate", fontsize=10)
    ax1.set_title("(A) Total Rate", fontsize=13, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: domain breakdown
    x = np.arange(len(domain_cols))
    width = 0.35
    for gi, g in enumerate(genders):
        gdata = df_g[df_g["gender"] == g]
        means = [gdata[c].mean() for c in domain_cols]
        sems = [gdata[c].std() / np.sqrt(len(gdata)) * 1.96 for c in domain_cols]
        offset = -width / 2 if gi == 0 else width / 2
        ax2.bar(x + offset, means, width, yerr=sems,
                label=f"{g} (n={len(gdata):,})", color=colors[g],
                edgecolor="#333333", linewidth=0.5, capsize=3,
                alpha=0.85, error_kw={"linewidth": 1})

    max_heights = []
    for j in range(len(domain_cols)):
        vals = [df_g.loc[df_g["gender"] == g, domain_cols[j]].mean() for g in genders]
        max_heights.append(max(vals))
    for j, p in enumerate(p_corrected):
        stars = _sig_stars(p)
        if stars:
            ax2.text(j, max_heights[j] * 1.15, stars, ha="center",
                     fontsize=9, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(dom_labels, rotation=45, ha="right", fontsize=9)
    ax2.set_ylabel("Mean Domain Proportion", fontsize=10)
    ax2.set_title("(B) Domain Breakdown (95% CI)", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Gender Differences in Interoceptive Domain Distributions",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig14_domain_gender_bars", dpi)


# ---------------------------------------------------------------------------
# Fig 15: Domain x gender x drug class interaction heatmap
# ---------------------------------------------------------------------------

def fig_domain_gender_drug_interaction(df, domain_cols, output_dir, dpi, min_n):
    """Heatmap of Cohen's d (Female - Male) within each drug class x domain."""
    print("Creating fig15_domain_gender_drug_interaction ...")

    df_g = df[df["gender"].isin(["Male", "Female"])].copy()
    classes = [c for c in DRUG_CLASS_ORDER
               if ((df_g["drug_class"] == c) & (df_g["gender"] == "Male")).sum() >= min_n // 2
               and ((df_g["drug_class"] == c) & (df_g["gender"] == "Female")).sum() >= min_n // 2]

    if len(classes) < 2:
        print("  Insufficient data for gender x drug domain interaction, skipping.")
        return

    dom_labels = [DOMAIN_LABELS[d] for d in DOMAIN_ORDER]
    d_vals = np.zeros((len(classes), len(domain_cols)))
    for i, cls in enumerate(classes):
        for j, col in enumerate(domain_cols):
            f_vals = df_g.loc[(df_g["drug_class"] == cls) & (df_g["gender"] == "Female"), col]
            m_vals = df_g.loc[(df_g["drug_class"] == cls) & (df_g["gender"] == "Male"), col]
            d_vals[i, j] = _cohens_d(f_vals, m_vals)

    fig, ax = plt.subplots(figsize=(12, 7))
    vmax = max(0.3, np.nanmax(np.abs(d_vals)))
    im = ax.imshow(d_vals, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(domain_cols)))
    ax.set_xticklabels(dom_labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=10)

    for i in range(len(classes)):
        for j in range(len(domain_cols)):
            v = d_vals[i, j]
            color = "white" if abs(v) > vmax * 0.6 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=8, color=color)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Cohen's d (Female − Male)", fontsize=10)

    ax.set_title(
        "Gender Effect on Domain Proportions Within Drug Classes\n"
        "(positive = higher in females)",
        fontsize=13, fontweight="bold", pad=15,
    )
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig15_domain_gender_drug_interaction", dpi)


# ---------------------------------------------------------------------------
# Fig 16: Domain x difficulty bars
# ---------------------------------------------------------------------------

def fig_domain_difficulty_bars(df, cat_map, domain_cols, output_dir, dpi, min_n):
    """Two-panel: (A) total domain rate by difficulty, (B) domain breakdown."""
    print("Creating fig16_domain_difficulty_bars ...")

    df = df.copy()
    df["difficulty"] = _assign_difficulty(df, cat_map)
    df_d = df[df["difficulty"].notna()].copy()

    groups = ["Difficult", "Positive"]
    for g in groups:
        if (df_d["difficulty"] == g).sum() < min_n:
            print(f"  Insufficient data for {g} group, skipping.")
            return

    colors = {"Difficult": "#E74C3C", "Positive": "#2ECC71"}
    dom_labels = [DOMAIN_LABELS[d] for d in DOMAIN_ORDER]

    df_d["_total_domain_rate"] = df_d[domain_cols].sum(axis=1)

    p_vals = []
    for col in domain_cols:
        diff = df_d.loc[df_d["difficulty"] == "Difficult", col]
        pos = df_d.loc[df_d["difficulty"] == "Positive", col]
        _, p = sp_stats.ttest_ind(diff, pos, equal_var=False)
        p_vals.append(p)
    p_corrected = _fdr_correct(p_vals)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    gridspec_kw={"width_ratios": [1, 3]})

    # Panel A
    stats_d = df_d.groupby("difficulty").agg(
        total_mean=("_total_domain_rate", "mean"),
        total_std=("_total_domain_rate", "std"),
        total_n=("_total_domain_rate", "count"),
    )
    for i, g in enumerate(groups):
        m = stats_d.loc[g, "total_mean"]
        sem = stats_d.loc[g, "total_std"] / np.sqrt(stats_d.loc[g, "total_n"])
        n = int(stats_d.loc[g, "total_n"])
        ax1.bar(i, m, yerr=1.96 * sem, color=colors[g],
                edgecolor="#333333", linewidth=0.8, capsize=8, alpha=0.85)
        ax1.text(i, m + 1.96 * sem + 0.005, f"n={n:,}", ha="center", fontsize=9)

    ax1.set_xticks(range(len(groups)))
    ax1.set_xticklabels(groups, fontsize=11)
    ax1.set_ylabel("Intero Domain Rate", fontsize=10)
    ax1.set_title("(A) Total Rate", fontsize=13, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B
    x = np.arange(len(domain_cols))
    width = 0.35
    for gi, g in enumerate(groups):
        gdata = df_d[df_d["difficulty"] == g]
        means = [gdata[c].mean() for c in domain_cols]
        sems = [gdata[c].std() / np.sqrt(len(gdata)) * 1.96 for c in domain_cols]
        offset = -width / 2 if gi == 0 else width / 2
        ax2.bar(x + offset, means, width, yerr=sems,
                label=f"{g} (n={len(gdata):,})", color=colors[g],
                edgecolor="#333333", linewidth=0.5, capsize=3,
                alpha=0.85, error_kw={"linewidth": 1})

    max_heights = []
    for j in range(len(domain_cols)):
        vals = [df_d.loc[df_d["difficulty"] == g, domain_cols[j]].mean() for g in groups]
        max_heights.append(max(vals))
    for j, p in enumerate(p_corrected):
        stars = _sig_stars(p)
        if stars:
            ax2.text(j, max_heights[j] * 1.15, stars, ha="center",
                     fontsize=9, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(dom_labels, rotation=45, ha="right", fontsize=9)
    ax2.set_ylabel("Mean Domain Proportion", fontsize=10)
    ax2.set_title("(B) Domain Breakdown (95% CI)", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Difficult vs Positive Experience Domain Distributions",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig16_domain_difficulty_bars", dpi)


# ---------------------------------------------------------------------------
# Fig 17: Domain x difficulty x drug class heatmap
# ---------------------------------------------------------------------------

def fig_domain_difficulty_drug_heatmap(df, cat_map, domain_cols, output_dir, dpi, min_n):
    """Z-score heatmap of (Difficult - Positive) difference per drug class x domain."""
    print("Creating fig17_domain_difficulty_drug_heatmap ...")

    df = df.copy()
    df["difficulty"] = _assign_difficulty(df, cat_map)
    df_d = df[df["difficulty"].notna()].copy()

    dom_labels = [DOMAIN_LABELS[d] for d in DOMAIN_ORDER]

    classes = []
    for cls in DRUG_CLASS_ORDER:
        n_diff = ((df_d["drug_class"] == cls) & (df_d["difficulty"] == "Difficult")).sum()
        n_pos = ((df_d["drug_class"] == cls) & (df_d["difficulty"] == "Positive")).sum()
        if n_diff >= min_n // 2 and n_pos >= min_n // 2:
            classes.append(cls)

    if len(classes) < 2:
        print("  Insufficient data for difficulty x drug domain heatmap, skipping.")
        return

    diff_vals = np.zeros((len(classes), len(domain_cols)))
    for i, cls in enumerate(classes):
        for j, col in enumerate(domain_cols):
            d_mean = df_d.loc[(df_d["drug_class"] == cls) &
                              (df_d["difficulty"] == "Difficult"), col].mean()
            p_mean = df_d.loc[(df_d["drug_class"] == cls) &
                              (df_d["difficulty"] == "Positive"), col].mean()
            diff_vals[i, j] = d_mean - p_mean

    # Z-score within domain (column)
    z_vals = np.zeros_like(diff_vals)
    for j in range(len(domain_cols)):
        col_data = diff_vals[:, j]
        mean, std = col_data.mean(), col_data.std()
        z_vals[:, j] = (col_data - mean) / std if std > 0 else 0

    fig, ax = plt.subplots(figsize=(12, 7))
    vmax = max(0.5, np.nanmax(np.abs(z_vals)))
    im = ax.imshow(z_vals, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(domain_cols)))
    ax.set_xticklabels(dom_labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=10)

    for i in range(len(classes)):
        for j in range(len(domain_cols)):
            z = z_vals[i, j]
            raw = diff_vals[i, j]
            color = "white" if abs(z) > vmax * 0.6 else "black"
            ax.text(j, i, f"{raw:.3f}", ha="center", va="center",
                    fontsize=8, color=color)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Z-score (within domain)", fontsize=10)

    ax.set_title(
        "Difficult − Positive Domain Proportion Difference by Drug Class\n"
        "(z-score normalized; values = raw proportion difference)",
        fontsize=12, fontweight="bold", pad=15,
    )
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig17_domain_difficulty_drug_heatmap", dpi)


# ---------------------------------------------------------------------------
# Fig 18: Domain x social setting bars
# ---------------------------------------------------------------------------

def fig_domain_social_bars(df, cat_map, domain_cols, output_dir, dpi, min_n):
    """Two-panel: (A) total domain rate by setting, (B) domain breakdown."""
    print("Creating fig18_domain_social_bars ...")

    df = df.copy()
    df["social"] = _assign_social(df, cat_map)
    df_s = df[df["social"].notna()].copy()

    groups = ["Alone", "Small Group", "Large/Public"]
    groups = [g for g in groups if (df_s["social"] == g).sum() >= min_n]

    if len(groups) < 2:
        print("  Insufficient social setting data, skipping.")
        return

    colors_s = {"Alone": "#3498DB", "Small Group": "#F39C12", "Large/Public": "#9B59B6"}
    dom_labels = [DOMAIN_LABELS[d] for d in DOMAIN_ORDER]

    df_s["_total_domain_rate"] = df_s[domain_cols].sum(axis=1)

    p_vals = []
    for col in domain_cols:
        grps = [df_s.loc[df_s["social"] == g, col].values for g in groups]
        if len(grps) >= 2:
            _, p = sp_stats.f_oneway(*grps)
            p_vals.append(p)
        else:
            p_vals.append(1.0)
    p_corrected = _fdr_correct(p_vals)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    gridspec_kw={"width_ratios": [1, 3]})

    # Panel A
    stats_s = df_s.groupby("social").agg(
        total_mean=("_total_domain_rate", "mean"),
        total_std=("_total_domain_rate", "std"),
        total_n=("_total_domain_rate", "count"),
    )
    for i, g in enumerate(groups):
        m = stats_s.loc[g, "total_mean"]
        sem = stats_s.loc[g, "total_std"] / np.sqrt(stats_s.loc[g, "total_n"])
        n = int(stats_s.loc[g, "total_n"])
        ax1.bar(i, m, yerr=1.96 * sem, color=colors_s.get(g, "#808080"),
                edgecolor="#333333", linewidth=0.8, capsize=8, alpha=0.85)
        ax1.text(i, m + 1.96 * sem + 0.005, f"n={n:,}", ha="center", fontsize=9)

    ax1.set_xticks(range(len(groups)))
    ax1.set_xticklabels(groups, fontsize=10, rotation=15, ha="right")
    ax1.set_ylabel("Intero Domain Rate", fontsize=10)
    ax1.set_title("(A) Total Rate", fontsize=13, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B
    x = np.arange(len(domain_cols))
    width = 0.8 / len(groups)
    for gi, g in enumerate(groups):
        gdata = df_s[df_s["social"] == g]
        means = [gdata[c].mean() for c in domain_cols]
        sems = [gdata[c].std() / np.sqrt(len(gdata)) * 1.96 for c in domain_cols]
        offset = (gi - len(groups) / 2 + 0.5) * width
        ax2.bar(x + offset, means, width, yerr=sems,
                label=f"{g} (n={len(gdata):,})", color=colors_s.get(g, "#808080"),
                edgecolor="#333333", linewidth=0.5, capsize=2,
                alpha=0.85, error_kw={"linewidth": 1})

    max_heights = []
    for j in range(len(domain_cols)):
        vals = [df_s.loc[df_s["social"] == g, domain_cols[j]].mean() for g in groups]
        max_heights.append(max(vals))
    for j, p in enumerate(p_corrected):
        stars = _sig_stars(p)
        if stars:
            ax2.text(j, max_heights[j] * 1.15, stars, ha="center",
                     fontsize=9, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(dom_labels, rotation=45, ha="right", fontsize=9)
    ax2.set_ylabel("Mean Domain Proportion", fontsize=10)
    ax2.set_title("(B) Domain Breakdown (95% CI)", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Interoceptive Domains by Social Setting",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig18_domain_social_bars", dpi)


# ---------------------------------------------------------------------------
# Fig 19: Domain x social x drug class interaction
# ---------------------------------------------------------------------------

def fig_domain_social_drug_interaction(df, cat_map, domain_cols, output_dir, dpi, min_n):
    """Heatmap of social setting effects within each drug class x domain."""
    print("Creating fig19_domain_social_drug_interaction ...")

    df = df.copy()
    df["social"] = _assign_social(df, cat_map)
    df_s = df[df["social"].notna()].copy()

    dom_labels = [DOMAIN_LABELS[d] for d in DOMAIN_ORDER]

    classes = []
    for cls in DRUG_CLASS_ORDER:
        n_alone = ((df_s["drug_class"] == cls) & (df_s["social"] == "Alone")).sum()
        n_group = ((df_s["drug_class"] == cls) & (df_s["social"] == "Small Group")).sum()
        if n_alone >= min_n // 2 and n_group >= min_n // 2:
            classes.append(cls)

    if len(classes) < 2:
        print("  Insufficient data for social x drug domain interaction, skipping.")
        return

    d_vals = np.zeros((len(classes), len(domain_cols)))
    for i, cls in enumerate(classes):
        for j, col in enumerate(domain_cols):
            alone = df_s.loc[(df_s["drug_class"] == cls) &
                             (df_s["social"] == "Alone"), col]
            group = df_s.loc[(df_s["drug_class"] == cls) &
                             (df_s["social"] == "Small Group"), col]
            d_vals[i, j] = _cohens_d(alone, group)

    fig, ax = plt.subplots(figsize=(12, 7))
    vmax = max(0.3, np.nanmax(np.abs(d_vals)))
    im = ax.imshow(d_vals, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(domain_cols)))
    ax.set_xticklabels(dom_labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=10)

    for i in range(len(classes)):
        for j in range(len(domain_cols)):
            v = d_vals[i, j]
            color = "white" if abs(v) > vmax * 0.6 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=8, color=color)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Cohen's d (Alone − Small Group)", fontsize=10)

    ax.set_title(
        "Social Setting Effect on Domain Proportions Within Drug Classes\n"
        "(positive = higher when alone)",
        fontsize=13, fontweight="bold", pad=15,
    )
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig19_domain_social_drug_interaction", dpi)


# ---------------------------------------------------------------------------
# Fig 10: Summary multi-panel
# ---------------------------------------------------------------------------

def fig_summary_multipanel(df, cat_map, topic_cols, topic_labels, top_topics,
                           output_dir, dpi, min_n):
    """Multi-panel summary combining key findings across all dimensions."""
    print("Creating fig10_summary_multipanel ...")

    df = df.copy()
    df["difficulty"] = _assign_difficulty(df, cat_map)
    df["social"] = _assign_social(df, cat_map)

    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 3, hspace=0.4, wspace=0.35)

    # --- Panel A: Drug class total rates ---
    ax_a = fig.add_subplot(gs[0, 0])
    classes = [c for c in DRUG_CLASS_ORDER
               if (df["drug_class"] == c).sum() >= min_n]
    class_stats = df[df["drug_class"].isin(classes)].groupby("drug_class").agg(
        mean=("intero_topic_rate", "mean"),
        std=("intero_topic_rate", "std"),
        n=("intero_topic_rate", "count"),
    ).loc[classes]

    y = np.arange(len(classes))
    sems = class_stats["std"] / np.sqrt(class_stats["n"]) * 1.96
    colors = [DRUG_CLASS_COLORS.get(c, "#808080") for c in classes]
    ax_a.barh(y, class_stats["mean"], xerr=sems, color=colors,
              edgecolor="#333333", linewidth=0.5, capsize=3, alpha=0.85)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(classes, fontsize=9)
    ax_a.set_xlabel("Intero topic rate", fontsize=9)
    ax_a.set_title("(A) By Drug Class", fontsize=11, fontweight="bold")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # --- Panel B: Gender ---
    ax_b = fig.add_subplot(gs[0, 1])
    df_g = df[df["gender"].isin(["Male", "Female"])]
    g_colors = {"Male": "#4A90A4", "Female": "#D4726A"}
    for i, g in enumerate(["Male", "Female"]):
        gd = df_g[df_g["gender"] == g]["intero_topic_rate"]
        m_val, sem = gd.mean(), gd.std() / np.sqrt(len(gd)) * 1.96
        ax_b.bar(i, m_val, yerr=sem, color=g_colors[g], edgecolor="#333333",
                 linewidth=0.8, capsize=8, alpha=0.85)
        ax_b.text(i, m_val + sem + 0.005, f"n={len(gd):,}", ha="center", fontsize=8)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["Male", "Female"], fontsize=10)
    ax_b.set_ylabel("Intero topic rate", fontsize=9)
    ax_b.set_title("(B) By Gender", fontsize=11, fontweight="bold")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # --- Panel C: Difficulty ---
    ax_c = fig.add_subplot(gs[0, 2])
    df_diff = df[df["difficulty"].notna()]
    d_colors = {"Difficult": "#E74C3C", "Positive": "#2ECC71"}
    for i, g in enumerate(["Difficult", "Positive"]):
        gd = df_diff[df_diff["difficulty"] == g]["intero_topic_rate"]
        if len(gd) < min_n:
            continue
        m_val, sem = gd.mean(), gd.std() / np.sqrt(len(gd)) * 1.96
        ax_c.bar(i, m_val, yerr=sem, color=d_colors[g], edgecolor="#333333",
                 linewidth=0.8, capsize=8, alpha=0.85)
        ax_c.text(i, m_val + sem + 0.005, f"n={len(gd):,}", ha="center", fontsize=8)
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Difficult", "Positive"], fontsize=10)
    ax_c.set_title("(C) By Difficulty", fontsize=11, fontweight="bold")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # --- Panel D: Top effect sizes (drug class vs rest) ---
    ax_d = fig.add_subplot(gs[1, 0:2])
    rows = []
    for cls in classes:
        group = df[df["drug_class"] == cls]
        rest = df[df["drug_class"] != cls]
        for tid, col in zip(top_topics, topic_cols):
            d_val = _cohens_d(group[col], rest[col])
            rows.append({"label": f"{cls} — {topic_labels[tid]}", "d": d_val,
                         "class": cls})
    eff = pd.DataFrame(rows)
    eff = eff.reindex(eff["d"].abs().sort_values(ascending=False).index).head(15)
    eff = eff.sort_values("d")

    y_e = np.arange(len(eff))
    colors_e = [DRUG_CLASS_COLORS.get(c, "#808080") for c in eff["class"]]
    ax_d.barh(y_e, eff["d"], color=colors_e, edgecolor="#333333",
              linewidth=0.5, alpha=0.85)
    ax_d.set_yticks(y_e)
    ax_d.set_yticklabels(eff["label"], fontsize=7)
    ax_d.axvline(0, color="#333333", linewidth=1, linestyle="--", alpha=0.5)
    ax_d.set_xlabel("Cohen's d", fontsize=9)
    ax_d.set_title("(D) Top 15 Drug x Topic Effect Sizes", fontsize=11, fontweight="bold")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    # --- Panel E: Social setting ---
    ax_e = fig.add_subplot(gs[1, 2])
    df_soc = df[df["social"].notna()]
    s_colors = {"Alone": "#3498DB", "Small Group": "#F39C12", "Large/Public": "#9B59B6"}
    soc_groups = ["Alone", "Small Group", "Large/Public"]
    soc_groups = [g for g in soc_groups if (df_soc["social"] == g).sum() >= min_n]
    for i, g in enumerate(soc_groups):
        gd = df_soc[df_soc["social"] == g]["intero_topic_rate"]
        m_val, sem = gd.mean(), gd.std() / np.sqrt(len(gd)) * 1.96
        ax_e.bar(i, m_val, yerr=sem, color=s_colors.get(g, "#808080"),
                 edgecolor="#333333", linewidth=0.8, capsize=8, alpha=0.85)
        ax_e.text(i, m_val + sem + 0.005, f"n={len(gd):,}", ha="center", fontsize=8)
    ax_e.set_xticks(range(len(soc_groups)))
    ax_e.set_xticklabels(soc_groups, fontsize=9, rotation=15, ha="right")
    ax_e.set_title("(E) By Social Setting", fontsize=11, fontweight="bold")
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)

    fig.suptitle("Cross-Dimensional Summary of Interoceptive Topic Distributions",
                 fontsize=14, fontweight="bold", y=0.98)

    _save_fig(fig, output_dir / "fig10_summary_multipanel", dpi)


# ---------------------------------------------------------------------------
# Stats export
# ---------------------------------------------------------------------------

def export_stats(df, cat_map, topic_cols, topic_labels, top_topics,
                 output_dir, min_n):
    """Export statistical summaries as CSV files."""
    stats_dir = output_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    # --- Drug class stats ---
    classes = [c for c in DRUG_CLASS_ORDER
               if (df["drug_class"] == c).sum() >= min_n]
    rows = []
    for cls in classes:
        group = df[df["drug_class"] == cls]
        rest = df[df["drug_class"] != cls]
        for tid, col in zip(top_topics, topic_cols):
            d_val = _cohens_d(group[col], rest[col])
            ci_lo, ci_hi = _cohens_d_ci(d_val, len(group), len(rest))
            _, p = sp_stats.ttest_ind(group[col], rest[col], equal_var=False)
            rows.append({
                "drug_class": cls, "topic_id": tid,
                "topic_label": topic_labels[tid],
                "mean_class": group[col].mean(),
                "mean_rest": rest[col].mean(),
                "cohens_d": d_val, "ci_lo": ci_lo, "ci_hi": ci_hi,
                "p_value": p, "n_class": len(group), "n_rest": len(rest),
            })
    dc_stats = pd.DataFrame(rows)
    if not dc_stats.empty:
        dc_stats["p_fdr"] = _fdr_correct(dc_stats["p_value"].values)
    dc_stats.to_csv(stats_dir / "drug_class_stats.csv", index=False)
    print(f"  Saved stats/drug_class_stats.csv ({len(dc_stats)} rows)")

    # --- Gender stats ---
    df_g = df[df["gender"].isin(["Male", "Female"])]
    rows = []
    for tid, col in zip(top_topics, topic_cols):
        m = df_g.loc[df_g["gender"] == "Male", col]
        f = df_g.loc[df_g["gender"] == "Female", col]
        d_val = _cohens_d(f, m)
        ci_lo, ci_hi = _cohens_d_ci(d_val, len(f), len(m))
        _, p = sp_stats.ttest_ind(m, f, equal_var=False)
        rows.append({
            "topic_id": tid, "topic_label": topic_labels[tid],
            "mean_male": m.mean(), "mean_female": f.mean(),
            "cohens_d_f_minus_m": d_val, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "p_value": p, "n_male": len(m), "n_female": len(f),
        })
    g_stats = pd.DataFrame(rows)
    if not g_stats.empty:
        g_stats["p_fdr"] = _fdr_correct(g_stats["p_value"].values)
    g_stats.to_csv(stats_dir / "gender_stats.csv", index=False)
    print(f"  Saved stats/gender_stats.csv ({len(g_stats)} rows)")

    # --- Difficulty stats ---
    df2 = df.copy()
    df2["difficulty"] = _assign_difficulty(df2, cat_map)
    df_d = df2[df2["difficulty"].notna()]
    rows = []
    for tid, col in zip(top_topics, topic_cols):
        diff = df_d.loc[df_d["difficulty"] == "Difficult", col]
        pos = df_d.loc[df_d["difficulty"] == "Positive", col]
        if len(diff) < min_n or len(pos) < min_n:
            continue
        d_val = _cohens_d(diff, pos)
        ci_lo, ci_hi = _cohens_d_ci(d_val, len(diff), len(pos))
        _, p = sp_stats.ttest_ind(diff, pos, equal_var=False)
        rows.append({
            "topic_id": tid, "topic_label": topic_labels[tid],
            "mean_difficult": diff.mean(), "mean_positive": pos.mean(),
            "cohens_d": d_val, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "p_value": p, "n_difficult": len(diff), "n_positive": len(pos),
        })
    d_stats = pd.DataFrame(rows)
    if not d_stats.empty:
        d_stats["p_fdr"] = _fdr_correct(d_stats["p_value"].values)
    d_stats.to_csv(stats_dir / "difficulty_stats.csv", index=False)
    print(f"  Saved stats/difficulty_stats.csv ({len(d_stats)} rows)")

    # --- Social setting stats ---
    df3 = df.copy()
    df3["social"] = _assign_social(df3, cat_map)
    df_s = df3[df3["social"].notna()]
    rows = []
    soc_groups = ["Alone", "Small Group", "Large/Public"]
    for tid, col in zip(top_topics, topic_cols):
        grps = {g: df_s.loc[df_s["social"] == g, col] for g in soc_groups}
        valid = {k: v for k, v in grps.items() if len(v) >= min_n}
        if len(valid) < 2:
            continue
        _, p = sp_stats.f_oneway(*valid.values())
        row = {"topic_id": tid, "topic_label": topic_labels[tid], "p_anova": p}
        for g, vals in valid.items():
            key = g.lower().replace("/", "_").replace(" ", "_")
            row[f"mean_{key}"] = vals.mean()
            row[f"n_{key}"] = len(vals)
        rows.append(row)
    s_stats = pd.DataFrame(rows)
    if not s_stats.empty and "p_anova" in s_stats.columns:
        s_stats["p_fdr"] = _fdr_correct(s_stats["p_anova"].values)
    s_stats.to_csv(stats_dir / "social_setting_stats.csv", index=False)
    print(f"  Saved stats/social_setting_stats.csv ({len(s_stats)} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ALL_FIGS = [
    "fig1", "fig2", "fig3", "fig4", "fig5",
    "fig6", "fig7", "fig8", "fig9", "fig10",
    "fig11", "fig12", "fig13",
    "fig14", "fig15", "fig16", "fig17", "fig18", "fig19",
]

DOMAIN_FIGS = {"fig11", "fig12", "fig13", "fig14", "fig15",
               "fig16", "fig17", "fig18", "fig19"}

# Domain figures that also need cat_map (difficulty / social setting)
DOMAIN_CAT_FIGS = {"fig16", "fig17", "fig18", "fig19"}

FIG_FUNCS = {
    "fig1": "fig_domain_drug_heatmap",
    "fig2": "fig_effect_size_forest",
    "fig3": "fig_drug_spider_overlay",
    "fig4": "fig_gender_domain_bars",
    "fig5": "fig_gender_drug_interaction",
    "fig6": "fig_difficulty_domain_bars",
    "fig7": "fig_difficulty_drug_heatmap",
    "fig8": "fig_social_setting_bars",
    "fig9": "fig_social_drug_interaction",
    "fig10": "fig_summary_multipanel",
    "fig11": "fig_domain_drug_domain_heatmap",
    "fig12": "fig_domain_radar",
    "fig13": "fig_domain_effect_forest",
    "fig14": "fig_domain_gender_bars",
    "fig15": "fig_domain_gender_drug_interaction",
    "fig16": "fig_domain_difficulty_bars",
    "fig17": "fig_domain_difficulty_drug_heatmap",
    "fig18": "fig_domain_social_bars",
    "fig19": "fig_domain_social_drug_interaction",
}


def main():
    parser = argparse.ArgumentParser(
        description="Cross-dimensional interoceptive topic comparison figures",
    )
    parser.add_argument("--input", type=str,
                        default="results/topic_analysis/pos-repr/llm_reduced/",
                        help="Topic analysis run directory")
    parser.add_argument("--output", type=str,
                        default="results/intero_comparison/figures/")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--top-n", type=int, default=10,
                        help="Number of top topics to analyze (default: 10)")
    parser.add_argument("--min-n", type=int, default=100,
                        help="Minimum group size for inclusion")
    parser.add_argument("--figures", nargs="*", default=None,
                        help="Select subset of figures (e.g., fig1 fig3 fig10)")

    args = parser.parse_args()
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    figs = args.figures if args.figures else ALL_FIGS

    print("=" * 60)
    print("INTEROCEPTIVE TOPIC COMPARISON FIGURES")
    print("=" * 60)
    print(f"  Input:  {input_dir}")
    print(f"  Output: {output_dir}")
    print(f"  Top N:  {args.top_n}")
    print(f"  DPI:    {args.dpi}")
    print(f"  Min N:  {args.min_n}")
    print(f"  Figs:   {', '.join(figs)}")
    print()

    print("Loading data ...")
    df, topic_labels, topic_cols, summary, top_topics = load_data(input_dir, args.top_n)

    # Load domain data if available and domain figs requested
    domain_cols = []
    has_domains = False
    needs_domains = any(f in figs for f in DOMAIN_FIGS)
    if needs_domains:
        # Check if intero_domain column exists
        sdf_check = pd.read_parquet(
            input_dir / "sentences_with_topics.parquet",
            columns=["exp_id"],
        )
        full_cols = pd.read_parquet(
            input_dir / "sentences_with_topics.parquet",
        ).columns
        if "intero_domain" in full_cols:
            print("  Loading domain proportions ...")
            df, domain_cols = load_domain_data(input_dir, df)
            has_domains = True
        else:
            print("  No intero_domain column found — skipping domain figures.")
        del sdf_check

    # Build category map
    needs_cats = any(f in figs for f in ["fig6", "fig7", "fig8", "fig9", "fig10",
                                         "fig16", "fig17", "fig18", "fig19"])
    cat_map = {}
    if needs_cats:
        print("  Extracting categories ...")
        cat_map = _extract_categories(df)
        print(f"  {len(cat_map):,} reports with categories")
    print()

    # Common args for topic-level figure functions
    common = dict(topic_cols=topic_cols, topic_labels=topic_labels,
                  top_topics=top_topics, output_dir=output_dir,
                  dpi=args.dpi, min_n=args.min_n)

    for fig_key in figs:
        if fig_key not in FIG_FUNCS:
            print(f"  Unknown figure: {fig_key}, skipping.")
            continue

        # Domain figures have different signature
        if fig_key in DOMAIN_FIGS:
            if not has_domains:
                print(f"  Skipping {fig_key} (no domain data).")
                continue
            func = globals()[FIG_FUNCS[fig_key]]
            if fig_key in DOMAIN_CAT_FIGS:
                func(df, cat_map, domain_cols, output_dir, args.dpi, args.min_n)
            else:
                func(df, domain_cols, output_dir, args.dpi, args.min_n)
            continue

        func = globals()[FIG_FUNCS[fig_key]]

        if fig_key in ("fig1", "fig2", "fig3", "fig4", "fig5"):
            func(df, **common)
        elif fig_key in ("fig6", "fig7", "fig8", "fig9"):
            func(df, cat_map, **common)
        elif fig_key == "fig10":
            func(df, cat_map, **common)

    # Export stats
    print()
    print("Exporting statistics ...")
    export_stats(df, cat_map, topic_cols, topic_labels, top_topics,
                 output_dir, args.min_n)

    print()
    print("=" * 60)
    print(f"All outputs saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
