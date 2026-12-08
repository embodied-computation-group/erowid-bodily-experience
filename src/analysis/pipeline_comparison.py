"""
Compare GPT-4.1-mini (API) vs Qwen3.5-27B (local) classification pipelines.

Produces:
  results/pipeline_comparison/comparison_summary.txt   – text report
  results/pipeline_comparison/fig1_agreement_heatmap.png
  results/pipeline_comparison/fig2_prob_scatter.png
  results/pipeline_comparison/fig3_drug_class_rates.png
  results/pipeline_comparison/fig4_prob_distributions.png
  results/pipeline_comparison/fig5_disagreement_analysis.png

Usage:
    .venv/Scripts/python.exe src/analysis/pipeline_comparison.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import DRUG_CLASS_COLORS, DRUG_CLASS_ORDER  # noqa: E402
from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA = _root / "data" / "processed"
GPT_PATH = DATA / "classified_sentences.parquet"
QWEN_PATH = DATA / "classified_sentences_qwen35.parquet"
GPT_LABELS_PATH = DATA / "llm_labels.parquet"
QWEN_LABELS_PATH = DATA / "llm_labels_qwen35.parquet"
OUT_DIR = _root / "results" / "pipeline_comparison"

# ---------------------------------------------------------------------------
# Style
# Local rc override (not src.core.style.FIGURE_RC): these panels are saved at
# a fixed 300 dpi with tight bbox for the robustness supplement.
# ---------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

PIPELINE_LABELS = {
    "gpt": "GPT-4.1-mini\n+ Qwen3-Embedding-4B",
    "qwen": "Qwen3.5-27B\n+ Qwen3-Embedding-8B",
}
PIPELINE_LABELS_SHORT = {"gpt": "Primary pipeline", "qwen": "Local pipeline"}


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
def load_data():
    print("Loading classified sentences ...")
    gpt = pd.read_parquet(GPT_PATH)
    qwen = pd.read_parquet(QWEN_PATH)
    # Report-level class.  Excluded rows are kept because the corpus-wide
    # agreement statistics are class-independent; every per-class statistic
    # iterates DRUG_CLASS_ORDER, which does not contain "Excluded".
    gpt = apply_report_classes(gpt, drop_excluded=False)
    qwen = apply_report_classes(qwen, drop_excluded=False)
    return gpt, qwen


def load_labels():
    """Load the 20K LLM label sets for direct label-level comparison."""
    gpt_lab = pd.read_parquet(GPT_LABELS_PATH)
    qwen_lab = pd.read_parquet(QWEN_LABELS_PATH)
    return gpt_lab, qwen_lab


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------
def write_summary(gpt, qwen, gpt_lab, qwen_lab, path):
    n = len(gpt)
    g_pos = gpt["is_interoceptive"].sum()
    q_pos = qwen["is_interoceptive"].sum()
    agree = (gpt["is_interoceptive"] == qwen["is_interoceptive"]).sum()
    both_pos = (gpt["is_interoceptive"] & qwen["is_interoceptive"]).sum()
    both_neg = (~gpt["is_interoceptive"] & ~qwen["is_interoceptive"]).sum()
    gpt_only = (gpt["is_interoceptive"] & ~qwen["is_interoceptive"]).sum()
    qwen_only = (~gpt["is_interoceptive"] & qwen["is_interoceptive"]).sum()
    corr = np.corrcoef(gpt["interoceptive_prob"], qwen["interoceptive_prob"])[0, 1]

    # Cohen's kappa on full classification
    po = agree / n
    p_gpt = g_pos / n
    p_qwen = q_pos / n
    pe = p_gpt * p_qwen + (1 - p_gpt) * (1 - p_qwen)
    kappa = (po - pe) / (1 - pe)

    # Label-level agreement (20K)
    merged = gpt_lab[["idx", "label"]].merge(
        qwen_lab[["idx", "label"]], on="idx", suffixes=("_gpt", "_qwen")
    )
    valid = merged[(merged["label_gpt"].isin([0, 1])) & (merged["label_qwen"].isin([0, 1]))]
    lab_agree = (valid["label_gpt"] == valid["label_qwen"]).sum()
    lab_po = lab_agree / len(valid)
    lab_p1 = valid["label_gpt"].mean()
    lab_p2 = valid["label_qwen"].mean()
    lab_pe = lab_p1 * lab_p2 + (1 - lab_p1) * (1 - lab_p2)
    lab_kappa = (lab_po - lab_pe) / (1 - lab_pe)

    lines = [
        "=" * 70,
        "  PIPELINE COMPARISON REPORT",
        "  GPT-4.1-mini + Qwen3-Embedding-4B  vs",
        "  Qwen3.5-27B  + Qwen3-Embedding-8B",
        "=" * 70,
        "",
        "1. LLM LABEL AGREEMENT (20K stratified sample)",
        "-" * 50,
        f"  Matched & valid labels:  {len(valid):,}",
        f"  Agreement:               {lab_agree:,} / {len(valid):,} ({lab_po*100:.1f}%)",
        f"  Cohen's kappa:           {lab_kappa:.3f}",
        f"  GPT positive rate:       {lab_p1*100:.1f}%",
        f"  Qwen positive rate:      {lab_p2*100:.1f}%",
        "",
        "2. FULL CLASSIFICATION (2.1M sentences, threshold=0.75)",
        "-" * 50,
        f"  {'':.<25} {'GPT':>12} {'Qwen':>12} {'Delta':>10}",
        f"  {'Interoceptive':.<25} {g_pos:>12,} {q_pos:>12,} {q_pos-g_pos:>+10,}",
        f"  {'Rate':.<25} {g_pos/n*100:>11.1f}% {q_pos/n*100:>11.1f}% {(q_pos-g_pos)/n*100:>+9.1f}%",
        "",
        f"  Sentence-level agreement:  {agree:,} / {n:,} ({po*100:.1f}%)",
        f"  Cohen's kappa:             {kappa:.3f}",
        f"  Probability correlation:   r = {corr:.4f}",
        "",
        f"  Both interoceptive:        {both_pos:>12,}",
        f"  Both non-interoceptive:    {both_neg:>12,}",
        f"  GPT-only interoceptive:    {gpt_only:>12,}",
        f"  Qwen-only interoceptive:   {qwen_only:>12,}",
        "",
        "3. DRUG CLASS BREAKDOWN",
        "-" * 50,
        f"  {'Drug class':<16} {'GPT rate':>10} {'Qwen rate':>10} {'Delta':>8} {'Agree%':>8}",
        "  " + "-" * 54,
    ]
    for cls in DRUG_CLASS_ORDER:
        g_sub = gpt[gpt["drug_class"] == cls]
        q_sub = qwen[qwen["drug_class"] == cls]
        if len(g_sub) == 0:
            continue
        g_r = g_sub["is_interoceptive"].mean() * 100
        q_r = q_sub["is_interoceptive"].mean() * 100
        ag = (g_sub["is_interoceptive"].values == q_sub["is_interoceptive"].values).mean() * 100
        lines.append(f"  {cls:<16} {g_r:>9.1f}% {q_r:>9.1f}% {q_r-g_r:>+7.1f}% {ag:>7.1f}%")

    # Rank-order correlation
    gpt_rates = []
    qwen_rates = []
    for cls in DRUG_CLASS_ORDER:
        g_sub = gpt[gpt["drug_class"] == cls]
        q_sub = qwen[qwen["drug_class"] == cls]
        if len(g_sub) > 0:
            gpt_rates.append(g_sub["is_interoceptive"].mean())
            qwen_rates.append(q_sub["is_interoceptive"].mean())
    rho, rho_p = sp_stats.spearmanr(gpt_rates, qwen_rates)
    lines += [
        "",
        f"  Spearman rank correlation: rho = {rho:.3f}  (p = {rho_p:.4f})",
        "",
        "=" * 70,
    ]

    text = "\n".join(lines)
    path.write_text(text)
    print(text)
    print(f"\nSaved to {path}")


# ---------------------------------------------------------------------------
# Fig 1: Agreement confusion matrix
# ---------------------------------------------------------------------------
def fig1_agreement_heatmap(gpt, qwen, path):
    both_pos = (gpt["is_interoceptive"] & qwen["is_interoceptive"]).sum()
    both_neg = (~gpt["is_interoceptive"] & ~qwen["is_interoceptive"]).sum()
    gpt_only = (gpt["is_interoceptive"] & ~qwen["is_interoceptive"]).sum()
    qwen_only = (~gpt["is_interoceptive"] & qwen["is_interoceptive"]).sum()

    mat = np.array([[both_neg, qwen_only], [gpt_only, both_pos]])
    pct = mat / mat.sum() * 100

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")

    for i in range(2):
        for j in range(2):
            color = "white" if pct[i, j] > 50 else "black"
            ax.text(j, i, f"{mat[i,j]:,}\n({pct[i,j]:.1f}%)",
                    ha="center", va="center", fontsize=12, fontweight="bold", color=color)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Non-intero", "Interoceptive"], fontsize=10)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Non-intero", "Interoceptive"], fontsize=10)
    ax.set_xlabel("Qwen pipeline", fontsize=11, fontweight="bold")
    ax.set_ylabel("GPT pipeline", fontsize=11, fontweight="bold")
    ax.set_title("Classification Agreement (2.1M sentences)", fontsize=12, fontweight="bold", pad=12)

    fig.colorbar(im, ax=ax, label="% of total", shrink=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Fig 2: Probability scatter / density
# ---------------------------------------------------------------------------
def fig2_prob_scatter(gpt, qwen, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # 2a: hex density
    ax = axes[0]
    ax.hexbin(gpt["interoceptive_prob"], qwen["interoceptive_prob"],
              gridsize=80, cmap="viridis", mincnt=1, bins="log")
    ax.plot([0, 1], [0, 1], "--", color="red", alpha=0.6, lw=1.5, label="y = x")
    ax.axhline(0.75, color="orange", alpha=0.5, ls=":", lw=1, label="Threshold")
    ax.axvline(0.75, color="orange", alpha=0.5, ls=":", lw=1)
    corr = np.corrcoef(gpt["interoceptive_prob"], qwen["interoceptive_prob"])[0, 1]
    ax.text(0.05, 0.92, f"r = {corr:.4f}", transform=ax.transAxes,
            fontsize=11, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))
    ax.set_xlabel("GPT pipeline P(intero)", fontsize=10)
    ax.set_ylabel("Qwen pipeline P(intero)", fontsize=10)
    ax.set_title("(a) Probability density", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")

    # 2b: threshold zone — zoom into 0.5–1.0
    ax = axes[1]
    mask = (gpt["interoceptive_prob"] > 0.4) | (qwen["interoceptive_prob"] > 0.4)
    ax.hexbin(gpt.loc[mask, "interoceptive_prob"],
              qwen.loc[mask, "interoceptive_prob"],
              gridsize=60, cmap="magma", mincnt=1, bins="log")
    ax.axhline(0.75, color="cyan", alpha=0.7, ls="--", lw=1.5)
    ax.axvline(0.75, color="cyan", alpha=0.7, ls="--", lw=1.5)
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("GPT pipeline P(intero)", fontsize=10)
    ax.set_ylabel("Qwen pipeline P(intero)", fontsize=10)
    ax.set_title("(b) Threshold zone (P > 0.4)", fontsize=11, fontweight="bold")

    # Label quadrants
    for label, x, y in [
        ("Both\nintero", 0.87, 0.87),
        ("GPT\nonly", 0.87, 0.55),
        ("Qwen\nonly", 0.55, 0.87),
        ("Both\nnon-intero", 0.55, 0.55),
    ]:
        ax.text(x, y, label, ha="center", va="center", fontsize=8, alpha=0.6,
                fontstyle="italic")

    fig.suptitle("Interoceptive Probability: GPT vs Qwen Pipeline",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Fig 3: Drug class rates side-by-side
# ---------------------------------------------------------------------------
def fig3_drug_class_rates(gpt, qwen, path):
    classes = DRUG_CLASS_ORDER
    gpt_rates, qwen_rates, gpt_ci, qwen_ci = [], [], [], []

    for cls in classes:
        for df, rates, cis in [(gpt, gpt_rates, gpt_ci), (qwen, qwen_rates, qwen_ci)]:
            sub = df[df["drug_class"] == cls]["is_interoceptive"]
            r = sub.mean() * 100
            se = np.sqrt(r * (100 - r) / len(sub))
            rates.append(r)
            cis.append(1.96 * se)

    x = np.arange(len(classes))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - w / 2, gpt_rates, w, yerr=gpt_ci, capsize=3,
                   color="#4A90D9", alpha=0.85, label=PIPELINE_LABELS_SHORT["gpt"],
                   edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + w / 2, qwen_rates, w, yerr=qwen_ci, capsize=3,
                   color="#E07B39", alpha=0.85, label=PIPELINE_LABELS_SHORT["qwen"],
                   edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Interoceptive rate (%)", fontsize=11)
    ax.set_title("Interoceptive Classification Rate by Drug Class",
                 fontsize=12, fontweight="bold", pad=10)
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))

    # Annotate deltas
    for i, (g, q) in enumerate(zip(gpt_rates, qwen_rates)):
        ymax = max(g, q) + max(gpt_ci[i], qwen_ci[i]) + 0.3
        ax.text(x[i], ymax, f"{q-g:+.1f}%", ha="center", va="bottom",
                fontsize=7.5, color="#555", fontstyle="italic")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Fig 4: Probability distributions overlay
# ---------------------------------------------------------------------------
def fig4_prob_distributions(gpt, qwen, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # 4a: full distribution
    ax = axes[0]
    bins = np.linspace(0, 1, 101)
    ax.hist(gpt["interoceptive_prob"], bins=bins, alpha=0.5, density=True,
            color="#4A90D9", label="GPT pipeline")
    ax.hist(qwen["interoceptive_prob"], bins=bins, alpha=0.5, density=True,
            color="#E07B39", label="Qwen pipeline")
    ax.axvline(0.75, color="red", ls="--", lw=1.5, alpha=0.7, label="Threshold (0.75)")
    ax.set_xlabel("P(interoceptive)", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title("(a) Full probability distribution", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_yscale("log")

    # 4b: upper tail (P > 0.3)
    ax = axes[1]
    mask_g = gpt["interoceptive_prob"] > 0.3
    mask_q = qwen["interoceptive_prob"] > 0.3
    bins2 = np.linspace(0.3, 1.0, 71)
    ax.hist(gpt.loc[mask_g, "interoceptive_prob"], bins=bins2, alpha=0.5,
            density=True, color="#4A90D9", label="GPT pipeline")
    ax.hist(qwen.loc[mask_q, "interoceptive_prob"], bins=bins2, alpha=0.5,
            density=True, color="#E07B39", label="Qwen pipeline")
    ax.axvline(0.75, color="red", ls="--", lw=1.5, alpha=0.7)
    ax.set_xlabel("P(interoceptive)", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title("(b) Upper tail (P > 0.3)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)

    fig.suptitle("Probability Distribution Comparison", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Fig 5: Disagreement analysis — what do disagreements look like?
# ---------------------------------------------------------------------------
def fig5_disagreement_analysis(gpt, qwen, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # Classify each sentence
    both = gpt["is_interoceptive"] & qwen["is_interoceptive"]
    neither = ~gpt["is_interoceptive"] & ~qwen["is_interoceptive"]
    gpt_only = gpt["is_interoceptive"] & ~qwen["is_interoceptive"]
    qwen_only = ~gpt["is_interoceptive"] & qwen["is_interoceptive"]

    # 5a: Drug class distribution of disagreements
    ax = axes[0]
    classes = DRUG_CLASS_ORDER
    gpt_only_pct, qwen_only_pct = [], []
    for cls in classes:
        mask_cls = gpt["drug_class"] == cls
        n_cls = mask_cls.sum()
        gpt_only_pct.append(gpt_only[mask_cls].sum() / n_cls * 100 if n_cls > 0 else 0)
        qwen_only_pct.append(qwen_only[mask_cls].sum() / n_cls * 100 if n_cls > 0 else 0)

    x = np.arange(len(classes))
    w = 0.35
    ax.barh(x - w / 2, gpt_only_pct, w, color="#4A90D9", alpha=0.8, label="GPT-only intero")
    ax.barh(x + w / 2, qwen_only_pct, w, color="#E07B39", alpha=0.8, label="Qwen-only intero")
    ax.set_yticks(x)
    ax.set_yticklabels(classes, fontsize=9)
    ax.set_xlabel("% of class sentences", fontsize=9)
    ax.set_title("(a) Disagreement rate\nby drug class", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, loc="lower right")
    ax.invert_yaxis()

    # 5b: Probability of disagreed sentences (where did each pipeline put them?)
    ax = axes[1]
    gpt_only_gpt_probs = gpt.loc[gpt_only, "interoceptive_prob"]
    gpt_only_qwen_probs = qwen.loc[gpt_only, "interoceptive_prob"]
    qwen_only_gpt_probs = gpt.loc[qwen_only, "interoceptive_prob"]
    qwen_only_qwen_probs = qwen.loc[qwen_only, "interoceptive_prob"]

    positions = [1, 2, 4, 5]
    data = [gpt_only_gpt_probs, gpt_only_qwen_probs,
            qwen_only_gpt_probs, qwen_only_qwen_probs]
    colors = ["#4A90D9", "#E07B39", "#4A90D9", "#E07B39"]

    bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True,
                    showfliers=False, medianprops=dict(color="black", lw=1.5))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.axhline(0.75, color="red", ls="--", lw=1, alpha=0.5)
    ax.set_xticks([1.5, 4.5])
    ax.set_xticklabels(["GPT-only intero\n(GPT prob / Qwen prob)",
                        "Qwen-only intero\n(GPT prob / Qwen prob)"], fontsize=8)
    ax.set_ylabel("P(interoceptive)", fontsize=9)
    ax.set_title("(b) Probabilities of\ndisagreed sentences", fontsize=10, fontweight="bold")

    # 5c: Sentence length of disagreements vs agreements
    ax = axes[2]
    sent_len = gpt["sentence"].str.len()
    categories = pd.Series("Agree", index=gpt.index)
    categories[gpt_only] = "GPT-only"
    categories[qwen_only] = "Qwen-only"

    for cat, color, offset in [("Agree", "#888888", -0.2),
                                ("GPT-only", "#4A90D9", 0),
                                ("Qwen-only", "#E07B39", 0.2)]:
        vals = sent_len[categories == cat]
        parts = ax.violinplot([vals.values], positions=[["Agree", "GPT-only", "Qwen-only"].index(cat)],
                              showmeans=True, showmedians=True, widths=0.7)
        for pc in parts["bodies"]:
            pc.set_facecolor(color)
            pc.set_alpha(0.6)
        for key in ("cmeans", "cmedians", "cmins", "cmaxes", "cbars"):
            if key in parts:
                parts[key].set_color(color)
        ax.text(["Agree", "GPT-only", "Qwen-only"].index(cat), vals.median() + 5,
                f"med={vals.median():.0f}", ha="center", fontsize=7, color=color)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Agree", "GPT-only\nintero", "Qwen-only\nintero"], fontsize=9)
    ax.set_ylabel("Sentence length (chars)", fontsize=9)
    ax.set_title("(c) Sentence length by\nagreement category", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 300)

    fig.suptitle("Disagreement Analysis", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gpt, qwen = load_data()
    gpt_lab, qwen_lab = load_labels()

    write_summary(gpt, qwen, gpt_lab, qwen_lab, OUT_DIR / "comparison_summary.txt")

    fig1_agreement_heatmap(gpt, qwen, OUT_DIR / "fig1_agreement_heatmap.png")
    fig2_prob_scatter(gpt, qwen, OUT_DIR / "fig2_prob_scatter.png")
    fig3_drug_class_rates(gpt, qwen, OUT_DIR / "fig3_drug_class_rates.png")
    fig4_prob_distributions(gpt, qwen, OUT_DIR / "fig4_prob_distributions.png")
    fig5_disagreement_analysis(gpt, qwen, OUT_DIR / "fig5_disagreement_analysis.png")

    print(f"\nAll outputs saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
