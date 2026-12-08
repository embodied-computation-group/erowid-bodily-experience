"""
Deep dive: Drug class × Interoceptive domain × Trip difficulty.

Standalone visualization script exploring how interoceptive domain profiles
shift between Difficult and Positive trip experiences, across drug classes.

Usage:
    .venv/Scripts/python.exe src/visualization/difficulty_domain_deepdive.py
"""

import sys
from pathlib import Path
from math import pi

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
from scipy import stats as sp_stats
from statsmodels.stats.multitest import multipletests
import warnings

warnings.filterwarnings("ignore")

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import (  # noqa: E402
    DIFF_COLORS,
    DIFFICULTY_CATS,
    DOMAIN_COLORS,
    DOMAIN_ORDER,
    DRUG_CLASS_COLORS,
    DRUG_CLASS_ORDER,
    MIN_N,
    apply_figure_style,
)
from src.core.style import DOMAIN_LABELS_WRAPPED as DOMAIN_LABELS  # noqa: E402
from src.core.style import DOMAIN_LABELS_SHORT as DOMAIN_LABELS_FLAT  # noqa: E402
from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
apply_figure_style()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(input_dir: Path):
    """Load sentence-level data, aggregate to report-level domain proportions."""
    sent_path = input_dir / "sentences_with_topics.parquet"
    sdf = apply_report_classes(pd.read_parquet(sent_path))  # report-level class; drops "Excluded"

    # Domain proportions per report
    sdf_valid = sdf[sdf["topic"] != -1].copy()
    intero_domains = set(DOMAIN_ORDER)
    sdf_domain = sdf_valid[sdf_valid["intero_domain"].isin(intero_domains)]

    report_totals = sdf_valid.groupby("exp_id").size().rename("total_sent")
    domain_counts = (
        sdf_domain.groupby(["exp_id", "intero_domain"]).size().unstack(fill_value=0)
    )
    for d in DOMAIN_ORDER:
        if d not in domain_counts.columns:
            domain_counts[d] = 0
    domain_counts = domain_counts[DOMAIN_ORDER]

    domain_props = domain_counts.div(report_totals, axis=0).fillna(0)
    domain_cols = [f"domain_{d}_prop" for d in DOMAIN_ORDER]
    domain_props.columns = domain_cols

    # Report-level metadata (one row per report)
    meta_cols = ["exp_id", "drug_class", "categories", "gender"]
    report_meta = sdf_valid.drop_duplicates("exp_id")[meta_cols].copy()

    df = report_meta.set_index("exp_id").join(domain_props, how="inner").reset_index()
    df["total_intero_rate"] = df[domain_cols].sum(axis=1)

    # Assign difficulty from categories
    def _parse_cats(cats):
        if cats is None:
            return []
        if isinstance(cats, str):
            return [c.strip() for c in cats.split(",")]
        if hasattr(cats, "__iter__"):
            return list(cats)
        return []

    diff_set = set(DIFFICULTY_CATS["Difficult"])
    pos_set = set(DIFFICULTY_CATS["Positive"])

    labels = []
    for cats in df["categories"]:
        cat_set = set(_parse_cats(cats))
        if cat_set & diff_set:
            labels.append("Difficult")
        elif cat_set & pos_set:
            labels.append("Positive")
        else:
            labels.append(None)
    df["difficulty"] = labels

    return df, domain_cols


def _cohens_d(g1, g2):
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return 0.0
    s1, s2 = g1.std(ddof=1), g2.std(ddof=1)
    pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    if pooled == 0:
        return 0.0
    return (g1.mean() - g2.mean()) / pooled


def _cohens_d_ci(d, n1, n2, alpha=0.05):
    se = np.sqrt((n1 + n2) / (n1 * n2) + d**2 / (2 * (n1 + n2)))
    z = sp_stats.norm.ppf(1 - alpha / 2)
    return d - z * se, d + z * se


def _fdr_correct(p_values):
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


def _save_fig(fig, path_stem, dpi=300):
    for fmt in ["png", "pdf"]:
        fig.savefig(f"{path_stem}.{fmt}", dpi=dpi,
                    bbox_inches="tight", facecolor="white")
    print(f"  Saved {Path(path_stem).name}.png/pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Side-by-side raw proportion heatmaps
# ---------------------------------------------------------------------------

def fig1_sidebyside_heatmaps(df, domain_cols, classes, output_dir, dpi):
    """Two heatmaps: raw domain proportions for Difficult vs Positive."""
    print("Creating fig1_sidebyside_raw_heatmaps ...")

    dom_labels = [DOMAIN_LABELS_FLAT[d] for d in DOMAIN_ORDER]

    fig, (ax1, ax2, ax_cb) = plt.subplots(
        1, 3, figsize=(16, 6),
        gridspec_kw={"width_ratios": [1, 1, 0.05], "wspace": 0.25},
    )

    # Compute profiles
    profiles = {}
    for cond in ["Difficult", "Positive"]:
        sub = df[(df["difficulty"] == cond) & df["drug_class"].isin(classes)]
        profiles[cond] = sub.groupby("drug_class")[domain_cols].mean().loc[classes]

    # Shared color scale
    vmin = min(profiles["Difficult"].values.min(), profiles["Positive"].values.min())
    vmax = max(profiles["Difficult"].values.max(), profiles["Positive"].values.max())

    counts = df[df["difficulty"].notna()].groupby(
        ["drug_class", "difficulty"]).size().unstack(fill_value=0)

    for ax, cond in [(ax1, "Difficult"), (ax2, "Positive")]:
        data = profiles[cond]
        im = ax.imshow(data.values, cmap="YlOrRd", aspect="auto",
                       vmin=vmin, vmax=vmax)

        ax.set_xticks(range(len(dom_labels)))
        ax.set_xticklabels(dom_labels, rotation=45, ha="right", fontsize=9)

        row_labels = []
        for cls in classes:
            n = counts.loc[cls, cond] if cls in counts.index else 0
            row_labels.append(f"{cls} (n={n:,})")

        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(row_labels if cond == "Difficult" else
                           [f"(n={counts.loc[c, cond] if c in counts.index else 0:,})"
                            for c in classes],
                           fontsize=9)

        # Annotate values
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data.values[i, j]
                color = "white" if v > (vmax - vmin) * 0.65 + vmin else "black"
                ax.text(j, i, f"{v:.1%}", ha="center", va="center",
                        fontsize=7.5, color=color)

        ax.set_title(f"{cond} Experiences", fontsize=13, fontweight="bold",
                     color=DIFF_COLORS[cond], pad=10)

    cbar = plt.colorbar(im, cax=ax_cb)
    cbar.set_label("Mean proportion of report sentences", fontsize=9)

    fig.suptitle("Interoceptive Domain Profiles: Difficult vs Positive Experiences",
                 fontsize=14, fontweight="bold", y=1.02)
    _save_fig(fig, output_dir / "fig1_sidebyside_raw_heatmaps", dpi)


# ---------------------------------------------------------------------------
# Figure 2: Raw difference heatmap with Cohen's d annotation
# ---------------------------------------------------------------------------

def fig2_difference_heatmap(df, domain_cols, classes, output_dir, dpi):
    """Heatmap of raw proportion difference (Difficult - Positive) with
    Cohen's d values and FDR-corrected significance markers."""
    print("Creating fig2_raw_difference_heatmap ...")

    dom_labels = [DOMAIN_LABELS_FLAT[d] for d in DOMAIN_ORDER]

    diff_vals = np.zeros((len(classes), len(domain_cols)))
    d_vals = np.zeros_like(diff_vals)
    p_vals_all = []
    n_pairs = []

    for i, cls in enumerate(classes):
        for j, col in enumerate(domain_cols):
            diff = df.loc[(df["drug_class"] == cls) &
                          (df["difficulty"] == "Difficult"), col]
            pos = df.loc[(df["drug_class"] == cls) &
                         (df["difficulty"] == "Positive"), col]
            diff_vals[i, j] = diff.mean() - pos.mean()
            d_vals[i, j] = _cohens_d(diff, pos)
            _, p = sp_stats.ttest_ind(diff, pos, equal_var=False)
            p_vals_all.append(p)
            n_pairs.append((len(diff), len(pos)))

    # FDR correction across all cells
    p_corrected = _fdr_correct(p_vals_all)
    p_matrix = p_corrected.reshape(diff_vals.shape)

    fig, ax = plt.subplots(figsize=(13, 7))

    vmax = max(0.005, np.nanmax(np.abs(diff_vals)))
    im = ax.imshow(diff_vals, cmap="RdBu_r", aspect="auto",
                   vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(dom_labels)))
    ax.set_xticklabels(dom_labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=10)

    # Annotate: Cohen's d + significance stars
    for i in range(len(classes)):
        for j in range(len(domain_cols)):
            raw = diff_vals[i, j]
            d = d_vals[i, j]
            p = p_matrix[i, j]
            stars = _sig_stars(p)
            color = "white" if abs(raw) > vmax * 0.55 else "black"
            label = f"d={d:.2f}{stars}"
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=7.5, color=color, fontweight="bold" if stars else "normal")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Proportion difference (Difficult − Positive)", fontsize=10)

    ax.set_title(
        "How Difficult Experiences Shift Interoceptive Domains\n"
        "Cell values = Cohen's d (FDR-corrected: * p<.05, ** p<.01, *** p<.001)\n"
        "Red = higher in difficult experiences",
        fontsize=12, fontweight="bold", pad=15,
    )
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig2_raw_difference_heatmap", dpi)


# ---------------------------------------------------------------------------
# Figure 3: Small multiples — paired bars per drug class
# ---------------------------------------------------------------------------

def fig3_small_multiples(df, domain_cols, classes, output_dir, dpi):
    """One panel per drug class showing Difficult vs Positive domain bars."""
    print("Creating fig3_drug_class_panels ...")

    dom_labels = [DOMAIN_LABELS[d] for d in DOMAIN_ORDER]
    n_classes = len(classes)
    ncols = 4
    nrows = int(np.ceil(n_classes / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 5 * nrows),
                              sharey=True)
    axes = axes.flatten()

    x = np.arange(len(domain_cols))
    width = 0.38

    for idx, cls in enumerate(classes):
        ax = axes[idx]
        for gi, cond in enumerate(["Difficult", "Positive"]):
            sub = df[(df["drug_class"] == cls) & (df["difficulty"] == cond)]
            if len(sub) < 5:
                continue
            means = [sub[c].mean() for c in domain_cols]
            sems = [sub[c].std() / np.sqrt(len(sub)) * 1.96 for c in domain_cols]
            offset = -width / 2 if gi == 0 else width / 2
            ax.bar(x + offset, means, width, yerr=sems,
                   color=DIFF_COLORS[cond], alpha=0.85,
                   edgecolor="#333333", linewidth=0.4, capsize=2,
                   error_kw={"linewidth": 0.8},
                   label=cond if idx == 0 else None)

        # Per-domain significance
        for j, col in enumerate(domain_cols):
            diff = df.loc[(df["drug_class"] == cls) & (df["difficulty"] == "Difficult"), col]
            pos = df.loc[(df["drug_class"] == cls) & (df["difficulty"] == "Positive"), col]
            if len(diff) >= 5 and len(pos) >= 5:
                _, p = sp_stats.ttest_ind(diff, pos, equal_var=False)
                stars = _sig_stars(p)
                if stars:
                    ymax = max(diff.mean(), pos.mean())
                    ax.text(j, ymax * 1.2 + 0.001, stars, ha="center",
                            fontsize=7, fontweight="bold", color="#333333")

        n_d = len(df[(df["drug_class"] == cls) & (df["difficulty"] == "Difficult")])
        n_p = len(df[(df["drug_class"] == cls) & (df["difficulty"] == "Positive")])
        ax.set_title(f"{cls}\n(D: {n_d:,}  P: {n_p:,})",
                     fontsize=11, fontweight="bold",
                     color=DRUG_CLASS_COLORS.get(cls, "#333"))
        ax.set_xticks(x)
        ax.set_xticklabels(dom_labels, fontsize=7, rotation=45, ha="right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Hide unused panels
    for idx in range(n_classes, len(axes)):
        axes[idx].set_visible(False)

    axes[0].set_ylabel("Mean domain proportion", fontsize=10)
    if nrows > 1:
        axes[ncols].set_ylabel("Mean domain proportion", fontsize=10)

    # Shared legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=DIFF_COLORS["Difficult"], alpha=0.85),
               plt.Rectangle((0, 0), 1, 1, color=DIFF_COLORS["Positive"], alpha=0.85)]
    fig.legend(handles, ["Difficult", "Positive"], loc="upper right",
               fontsize=11, frameon=True, fancybox=False, edgecolor="#ccc",
               bbox_to_anchor=(0.98, 0.98))

    fig.suptitle("Interoceptive Domain Profiles by Trip Difficulty — Per Drug Class",
                 fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig3_drug_class_panels", dpi)


# ---------------------------------------------------------------------------
# Figure 4: Dumbbell plot — Positive → Difficult shift per domain
# ---------------------------------------------------------------------------

def fig4_dumbbell(df, domain_cols, classes, output_dir, dpi):
    """Dumbbell plot: for each drug x domain, a line from Positive to Difficult."""
    print("Creating fig4_dumbbell_shifts ...")

    dom_labels = [DOMAIN_LABELS_FLAT[d] for d in DOMAIN_ORDER]

    fig, axes = plt.subplots(1, len(DOMAIN_ORDER), figsize=(24, 7), sharey=True)

    y_pos = np.arange(len(classes))

    for j, (domain, col) in enumerate(zip(DOMAIN_ORDER, domain_cols)):
        ax = axes[j]

        for i, cls in enumerate(classes):
            diff_mean = df.loc[(df["drug_class"] == cls) &
                               (df["difficulty"] == "Difficult"), col].mean()
            pos_mean = df.loc[(df["drug_class"] == cls) &
                              (df["difficulty"] == "Positive"), col].mean()

            # Line connecting the two
            ax.plot([pos_mean, diff_mean], [i, i],
                    color="#999999", linewidth=1.5, zorder=1)
            # Positive dot
            ax.scatter(pos_mean, i, color=DIFF_COLORS["Positive"],
                       s=50, zorder=2, edgecolors="#333", linewidth=0.5)
            # Difficult dot
            ax.scatter(diff_mean, i, color=DIFF_COLORS["Difficult"],
                       s=50, zorder=2, edgecolors="#333", linewidth=0.5)

        ax.set_title(dom_labels[j], fontsize=10, fontweight="bold",
                     color=DOMAIN_COLORS[domain])
        ax.axvline(0, color="#ddd", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if j == 0:
            ax.set_yticks(y_pos)
            ax.set_yticklabels(classes, fontsize=9)
        else:
            ax.tick_params(axis="y", length=0)

        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlabel("Proportion", fontsize=8)

    # Legend
    handles = [
        plt.Line2D([0], [0], marker="o", color="#999", markerfacecolor=DIFF_COLORS["Positive"],
                    markersize=8, linewidth=0, label="Positive"),
        plt.Line2D([0], [0], marker="o", color="#999", markerfacecolor=DIFF_COLORS["Difficult"],
                    markersize=8, linewidth=0, label="Difficult"),
    ]
    fig.legend(handles=handles, loc="upper right", fontsize=10,
               bbox_to_anchor=(0.99, 0.98), frameon=True, edgecolor="#ccc")

    fig.suptitle(
        "Shift in Domain Proportions: Positive → Difficult Experiences\n"
        "(each line shows the change for one drug class)",
        fontsize=14, fontweight="bold", y=1.04,
    )
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig4_dumbbell_shifts", dpi)


# ---------------------------------------------------------------------------
# Figure 5: Effect size forest — Cohen's d with CI per drug × domain
# ---------------------------------------------------------------------------

def fig5_effect_forest(df, domain_cols, classes, output_dir, dpi):
    """Forest plot of Cohen's d (Difficult vs Positive) for each drug × domain,
    grouped by domain, colored by drug class."""
    print("Creating fig5_effect_size_forest ...")

    rows = []
    for cls in classes:
        for domain, col in zip(DOMAIN_ORDER, domain_cols):
            diff = df.loc[(df["drug_class"] == cls) &
                          (df["difficulty"] == "Difficult"), col]
            pos = df.loc[(df["drug_class"] == cls) &
                         (df["difficulty"] == "Positive"), col]
            d = _cohens_d(diff, pos)
            ci_lo, ci_hi = _cohens_d_ci(d, len(diff), len(pos))
            _, p = sp_stats.ttest_ind(diff, pos, equal_var=False)
            rows.append({
                "drug_class": cls, "domain": DOMAIN_LABELS_FLAT[domain],
                "domain_key": domain,
                "d": d, "ci_lo": ci_lo, "ci_hi": ci_hi, "p": p,
            })

    eff = pd.DataFrame(rows)

    # FDR correction
    eff["p_fdr"] = _fdr_correct(eff["p"].values)

    # Filter to notable effects
    eff_notable = eff[eff["d"].abs() > 0.05].copy()
    if eff_notable.empty:
        eff_notable = eff.copy()

    # Sort by effect size, highest to lowest
    eff_notable = eff_notable.sort_values("d", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(12, max(8, len(eff_notable) * 0.28)))

    y = np.arange(len(eff_notable))
    colors = [DRUG_CLASS_COLORS.get(c, "#808080") for c in eff_notable["drug_class"]]

    ax.barh(y, eff_notable["d"].values,
            xerr=[eff_notable["d"] - eff_notable["ci_lo"],
                  eff_notable["ci_hi"] - eff_notable["d"]],
            color=colors, edgecolor="#333333", linewidth=0.4, alpha=0.85,
            capsize=2, height=0.7, error_kw={"linewidth": 0.8})

    # Stars
    for i, (_, row) in enumerate(eff_notable.iterrows()):
        stars = _sig_stars(row["p_fdr"])
        if stars:
            x_pos = max(row["d"], row["ci_hi"]) + 0.01
            ax.text(x_pos, i, stars, va="center", fontsize=8,
                    fontweight="bold", color="#333")

    labels = [f"{r['drug_class']} — {r['domain']}" for _, r in eff_notable.iterrows()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)

    ax.axvline(0, color="#333", linewidth=1, linestyle="-", alpha=0.5)
    ax.axvline(0.2, color="#C0392B", linewidth=1, linestyle="--", alpha=0.6)
    ax.axvline(-0.2, color="#C0392B", linewidth=1, linestyle="--", alpha=0.6)

    # Domain separator lines
    prev_domain = None
    for i, (_, row) in enumerate(eff_notable.iterrows()):
        if prev_domain is not None and row["domain_key"] != prev_domain:
            ax.axhline(i - 0.5, color="#CCCCCC", linewidth=0.8, linestyle="-")
        prev_domain = row["domain_key"]

    ax.set_xlabel("Cohen's d (Difficult − Positive)\npositive = higher in difficult",
                  fontsize=11)
    ax.set_title(
        "Effect Sizes: Trip Difficulty on Domain Proportions\n"
        "(FDR-corrected: * p<.05, ** p<.01, *** p<.001; |d|>0.05 shown;\n"
        "dashed lines at d = ±0.2 'small' effect threshold)",
        fontsize=12, fontweight="bold", pad=15,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save_fig(fig, output_dir / "fig5_effect_size_forest", dpi)


# ---------------------------------------------------------------------------
# Figure 6: Radar overlays — Difficult vs Positive for key drug classes
# ---------------------------------------------------------------------------

def fig6_radar_overlays(df, domain_cols, classes, output_dir, dpi):
    """Radar charts for select drug classes comparing Difficult vs Positive profiles."""
    print("Creating fig6_radar_overlays ...")

    show_classes = [c for c in ["Psychedelic", "Dissociative", "Empathogen",
                                 "Opioid", "Stimulant", "Cannabinoid"]
                    if c in classes]
    ncols = 3
    nrows = int(np.ceil(len(show_classes) / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6 * nrows),
                              subplot_kw=dict(polar=True))
    if nrows == 1:
        axes = axes.reshape(1, -1)
    axes_flat = axes.flatten()

    N = len(DOMAIN_ORDER)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]
    labels = [DOMAIN_LABELS_FLAT[d] for d in DOMAIN_ORDER]

    for idx, cls in enumerate(show_classes):
        ax = axes_flat[idx]
        ax.set_facecolor("white")

        for cond in ["Positive", "Difficult"]:
            sub = df[(df["drug_class"] == cls) & (df["difficulty"] == cond)]
            if len(sub) < 5:
                continue
            values = [sub[c].mean() for c in domain_cols]
            values += values[:1]
            color = DIFF_COLORS[cond]
            n = len(sub)
            ax.plot(angles, values, "o-", linewidth=2, color=color,
                    markersize=4, label=f"{cond} (n={n:,})", alpha=0.85)
            ax.fill(angles, values, alpha=0.1, color=color)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, size=7.5)

        for label, angle in zip(ax.get_xticklabels(), angles[:-1]):
            if angle in (0, pi):
                label.set_horizontalalignment("center")
            elif 0 < angle < pi:
                label.set_horizontalalignment("left")
            else:
                label.set_horizontalalignment("right")

        ax.set_title(cls, fontsize=13, fontweight="bold",
                     color=DRUG_CLASS_COLORS.get(cls, "#333"), pad=20)
        ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=8,
                  frameon=True, edgecolor="#ccc")
        ax.yaxis.grid(True, color="#CCC", linewidth=0.5, alpha=0.7)
        ax.xaxis.grid(True, color="#CCC", linewidth=0.5, alpha=0.7)
        ax.spines["polar"].set_visible(False)

    # Hide unused
    for idx in range(len(show_classes), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle(
        "Interoceptive Domain Profiles: Difficult vs Positive\n"
        "(raw proportions per drug class)",
        fontsize=15, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    _save_fig(fig, output_dir / "fig6_radar_overlays", dpi)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    input_dir = Path("results/topic_analysis/pos-repr/llm_reduced")
    output_dir = Path("results/intero_comparison/difficulty_deepdive")
    output_dir.mkdir(parents=True, exist_ok=True)
    dpi = 300

    print("=" * 60)
    print("DIFFICULTY × DOMAIN DEEP DIVE")
    print("=" * 60)
    print(f"  Input:  {input_dir}")
    print(f"  Output: {output_dir}")
    print()

    print("Loading data ...")
    df, domain_cols = load_data(input_dir)

    # Filter to reports with difficulty labels
    df_d = df[df["difficulty"].notna()].copy()

    # Determine which drug classes have enough data in both conditions
    classes = []
    for cls in DRUG_CLASS_ORDER:
        n_diff = ((df_d["drug_class"] == cls) & (df_d["difficulty"] == "Difficult")).sum()
        n_pos = ((df_d["drug_class"] == cls) & (df_d["difficulty"] == "Positive")).sum()
        if n_diff >= MIN_N and n_pos >= MIN_N:
            classes.append(cls)

    n_diff_total = (df_d["difficulty"] == "Difficult").sum()
    n_pos_total = (df_d["difficulty"] == "Positive").sum()
    print(f"  {len(df_d):,} reports with difficulty labels")
    print(f"    Difficult: {n_diff_total:,}")
    print(f"    Positive:  {n_pos_total:,}")
    print(f"  Drug classes with n>={MIN_N} in both: {', '.join(classes)}")
    print()

    fig1_sidebyside_heatmaps(df_d, domain_cols, classes, output_dir, dpi)
    fig2_difference_heatmap(df_d, domain_cols, classes, output_dir, dpi)
    fig3_small_multiples(df_d, domain_cols, classes, output_dir, dpi)
    fig4_dumbbell(df_d, domain_cols, classes, output_dir, dpi)
    fig5_effect_forest(df_d, domain_cols, classes, output_dir, dpi)
    fig6_radar_overlays(df_d, domain_cols, classes, output_dir, dpi)

    print()
    print("=" * 60)
    print(f"All figures saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
