"""
Interoceptive decoding: predict drug class from interoceptive body signatures.

Tests whether drug class can be predicted from the interoceptive content of
trip reports alone — no drug names, doses, or routes.  Constructs report-level
feature vectors from domain proportions and topic distributions, then trains
classifiers to discriminate drug classes.

Drug class comes from the report-level table (pipeline_config.apply_report_classes);
"Excluded" reports (Pharmaceuticals and Inhalants vaults, harmala-only reports)
are dropped at load.  The broad "Psychedelic" class is split into named
substances (Psilocybin, LSD, DMT) plus structural subclasses (Phenethylamine,
Tryptamine, Lysergamide, Ibogaine).  "Other" is dropped entirely,
Pharms_* keys included.  Classes with fewer than MIN_CLASS_SIZE reports are dropped.

Usage:
    .venv/Scripts/python.exe src/analysis/intero_decoding.py
    .venv/Scripts/python.exe src/analysis/intero_decoding.py --include-embedding
    .venv/Scripts/python.exe src/analysis/intero_decoding.py --min-domain-sents 5
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings

warnings.filterwarnings("ignore")

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import DOMAIN_LABELS, INTERO_DOMAINS  # noqa: E402
from src.pipeline.pipeline_config import DRUG_CLASS_MAP, apply_report_classes  # noqa: E402

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
})

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
INPUT_PATH = (
    _root / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
    / "sentences_with_topics.parquet"
)
TOPIC_SUMMARY_PATH = (
    _root / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
    / "topic_summary.csv"
)
EMBEDDINGS_PATH = (
    _root / "data" / "processed" / "embeddings" / "qwen3-embedding-4b"
    / "embeddings.npy"
)
CLASSIFIED_PATH = _root / "data" / "processed" / "classified_sentences.parquet"
OUTPUT_DIR = _root / "results" / "decoding"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Named psychedelic substances -> own class
PSYCHEDELIC_SPLITS = {
    "Mushrooms": "Psilocybin",
    "LSD": "LSD",
    "DMT": "DMT",
    # No Salvia split: salvia_divinorum is Dissociative, so it never
    # reaches this
    # Psychedelic-only remapping and its reports are pooled into Dissociative.
}

# Remaining psychedelic drug_keys -> structural subclass (lowercase keys)
PSYCHEDELIC_SUBCLASS = {
    "Phenethylamine": {
        "2cb", "2ci", "2ce", "2cc", "2cd", "2cp", "2ct7", "2ct2", "2ct4",
        "2ct21", "2cbfly", "bk2cb", "doc", "dob", "dom", "doi", "dopr",
        "tma2", "allylescaline", "methallylescaline", "25inbome", "25cnbome",
        "25bnbome", "nbome_series", "bromodragonfly",
        "cacti_mescalinecontaining", "mescaline",
    },
    "Tryptamine": {
        "5meodmt", "4acodmt", "4homet", "4homipt", "4hodipt", "4hodet",
        "4acodet", "4acomipt", "4acodipt", "4acomet", "amt", "5meoamt",
        "5meodipt", "5meomipt", "5meodalt", "dpt", "dipt", "changa",
        "ayahuasca", "banisteriopsis_caapi", "harmala_alkaloids",
        "anadenanthera_colubrina", "anadenanthera_peregrina", "acacia",
    },
    "Lysergamide": {
        "morning_glory", "hb_woodrose", "1plsd", "allad", "ald52",
        "ethlad", "lsz",
    },
    # No Amanita subclass: "amanitas" is Deliriant in DRUG_CLASS_MAP,
    # so it never reaches this Psychedelic-only
    # remapping and its 391 reports are pooled into Deliriant.
    # Voacanga africana follows the iboga alkaloids.
    "Ibogaine": {"iboga_alkaloid_group", "voacanga_africana"},
}

# Reverse lookup: lowercase drug_key -> sublabel
_PSYCH_KEY_TO_SUBCLASS = {}
for _label, _keys in PSYCHEDELIC_SUBCLASS.items():
    for _k in _keys:
        _PSYCH_KEY_TO_SUBCLASS[_k] = _label

# Preferred class display order.
# LOCAL ON PURPOSE: decoding uses a finer taxonomy (13 classes) that splits
# Psychedelic by named substance and chemotype, so neither this order nor
# CLASS_COLORS below is the 9-class DRUG_CLASS_ORDER in src/core/style.py.
CLASS_ORDER = [
    "Psilocybin", "LSD", "DMT",
    "Phenethylamine", "Tryptamine", "Lysergamide", "Ibogaine",
    "Dissociative", "Empathogen", "Stimulant", "Depressant",
    "Cannabinoid", "Opioid", "Deliriant",
]

CLASS_COLORS = {
    "Psilocybin": "#8E44AD",
    "LSD": "#BB8FCE",
    "DMT": "#D2691E",
    "Phenethylamine": "#FF6347",
    "Tryptamine": "#DAA520",
    "Lysergamide": "#9370DB",
    "Ibogaine": "#556B2F",
    "Dissociative": "#20B2AA",
    "Empathogen": "#FF7F50",
    "Stimulant": "#DC143C",
    "Depressant": "#4682B4",
    "Cannabinoid": "#228B22",
    "Opioid": "#8B4513",
    "Deliriant": "#9932CC",
}

MIN_DOMAIN_SENTENCES = 1
MIN_CLASS_SIZE = 300
TEST_SIZE = 0.2
N_CV_FOLDS = 5
RANDOM_STATE = 42


# ── Data Loading ──────────────────────────────────────────────────────

def load_and_filter(min_domain_sents=MIN_DOMAIN_SENTENCES):
    """Load sentence-topic data, remap Psychedelic & Other classes."""
    print("Loading sentences with topics ...")
    df = pd.read_parquet(INPUT_PATH)
    print(f"  {len(df):,} sentences from {df['exp_id'].nunique():,} reports")
    df = apply_report_classes(df)  # report-level class; drops "Excluded"

    n0 = len(df)
    df = df[~df["exclude_nondrug"]].copy()
    print(f"  Exclude non-drug:  -{n0 - len(df):,}")

    # --- Remap Psychedelic class ---
    psych_mask = df["drug_class"] == "Psychedelic"
    n_psych = psych_mask.sum()

    # Named splits (exact drug_key match)
    split_mask = psych_mask & df["drug_key"].isin(PSYCHEDELIC_SPLITS)
    df.loc[split_mask, "drug_class"] = (
        df.loc[split_mask, "drug_key"].map(PSYCHEDELIC_SPLITS)
    )

    # Structural subclass for remaining psychedelics (lowercase match)
    still_psych = df["drug_class"] == "Psychedelic"
    subclass = df.loc[still_psych, "drug_key"].str.lower().map(_PSYCH_KEY_TO_SUBCLASS)
    mapped_idx = subclass[subclass.notna()].index
    df.loc[mapped_idx, "drug_class"] = subclass[subclass.notna()]

    # Drop unmapped psychedelics
    still_psych2 = df["drug_class"] == "Psychedelic"
    n_unmapped_psych = still_psych2.sum()
    df = df[~still_psych2].copy()
    print(f"  Psychedelic: {n_psych:,} -> remapped {n_psych - n_unmapped_psych:,},"
          f" dropped {n_unmapped_psych:,}")

    # --- Drop Other ---
    # No class is recovered from Other (Pharms_* keys stay in Other),
    # and the generic Pharmaceuticals/Inhalants vaults are Excluded.
    other_mask = df["drug_class"] == "Other"
    df = df[~other_mask].copy()
    print(f"  Other: dropped {other_mask.sum():,}")

    # --- Require minimum domain-assigned sentences per report ---
    domain_mask = df["intero_domain"].isin(INTERO_DOMAINS)
    domain_counts = df[domain_mask].groupby("exp_id").size()
    valid_reports = domain_counts[domain_counts >= min_domain_sents].index

    n_before = df["exp_id"].nunique()
    df = df[df["exp_id"].isin(valid_reports)].copy()
    n_after = df["exp_id"].nunique()
    print(f"  Min {min_domain_sents} domain sents: -{n_before - n_after:,} reports")

    # Report-level class labels
    report_classes = df.groupby("exp_id")["drug_class"].first()

    # --- Drop classes with too few reports ---
    class_counts = report_classes.value_counts()
    small_classes = class_counts[class_counts < MIN_CLASS_SIZE].index.tolist()
    if small_classes:
        n_dropped = report_classes.isin(small_classes).sum()
        keep_ids = report_classes[~report_classes.isin(small_classes)].index
        df = df[df["exp_id"].isin(keep_ids)].copy()
        report_classes = report_classes.loc[keep_ids]
        print(f"  Drop small classes (<{MIN_CLASS_SIZE}): {small_classes} (-{n_dropped:,})")

    # Build active class order (preferred order, filtered to present classes)
    present = set(report_classes.unique())
    active_order = [c for c in CLASS_ORDER if c in present]
    for c in sorted(present):
        if c not in active_order:
            active_order.append(c)

    n_final = len(report_classes)
    print(f"\n  Final sample: {n_final:,} reports across {len(active_order)} classes")
    for cls in active_order:
        n = (report_classes == cls).sum()
        if n:
            print(f"    {cls:18s}  {n:>5,}")

    return df, report_classes, active_order


# ── Feature Engineering ───────────────────────────────────────────────

def build_domain_features(df):
    """10-dim domain proportion vector per report."""
    domain_df = df[df["intero_domain"].isin(INTERO_DOMAINS)]
    counts = (
        domain_df.groupby(["exp_id", "intero_domain"])
        .size()
        .unstack(fill_value=0)
    )
    for d in INTERO_DOMAINS:
        if d not in counts.columns:
            counts[d] = 0
    counts = counts[INTERO_DOMAINS]
    return counts.div(counts.sum(axis=1), axis=0)


def build_topic_features(df, topic_summary):
    """N-dim topic proportion vector per report (interoceptive topics only)."""
    intero_topics = topic_summary.loc[
        topic_summary["domain"].isin(INTERO_DOMAINS), "topic_id"
    ].tolist()

    topic_df = df[df["topic"].isin(intero_topics)]
    counts = topic_df.groupby(["exp_id", "topic"]).size().unstack(fill_value=0)
    for t in intero_topics:
        if t not in counts.columns:
            counts[t] = 0
    counts = counts[sorted(counts.columns)]
    return counts.div(counts.sum(axis=1), axis=0).fillna(0)


def build_intero_prob_features(report_ids):
    """Distributional features of interoceptive_prob across ALL sentences per report."""
    print("    Loading classified sentences ...")
    cls_df = pd.read_parquet(
        CLASSIFIED_PATH, columns=["exp_id", "interoceptive_prob"],
    )
    cls_df = cls_df[cls_df["exp_id"].isin(set(report_ids))]
    print(f"    {len(cls_df):,} sentences across {cls_df['exp_id'].nunique():,} reports")

    g = cls_df.groupby("exp_id")["interoceptive_prob"]

    stats = g.agg(["mean", "std", "max", "median"])
    stats.columns = [
        "intero_mean", "intero_std", "intero_max", "intero_median",
    ]
    stats["intero_std"] = stats["intero_std"].fillna(0)
    stats["intero_p25"] = g.quantile(0.25)
    stats["intero_p75"] = g.quantile(0.75)
    stats["intero_p90"] = g.quantile(0.90)

    # Threshold fractions (vectorised)
    p = cls_df.set_index("exp_id")["interoceptive_prob"]
    for thresh, name in [(0.5, "frac_50"), (0.75, "frac_75"), (0.9, "frac_90")]:
        stats[f"intero_{name}"] = (p >= thresh).groupby(level=0).mean()

    return stats


def build_embedding_features(df):
    """Mean Qwen3 embedding (2560-dim) per report."""
    print("    Loading classified sentences for index mapping ...")
    cls_df = pd.read_parquet(CLASSIFIED_PATH, columns=["exp_id", "sentence_id"])
    cls_df["_idx"] = np.arange(len(cls_df))

    merged = df.merge(
        cls_df[["exp_id", "sentence_id", "_idx"]],
        on=["exp_id", "sentence_id"],
        how="left",
    )
    valid = merged.dropna(subset=["_idx"])
    valid = valid.copy()
    valid["_idx"] = valid["_idx"].astype(int)
    print(f"    Matched {len(valid):,}/{len(df):,} sentences")

    print("    Loading embeddings (memory-mapped) ...")
    emb = np.load(str(EMBEDDINGS_PATH), mmap_mode="r")
    emb_dim = emb.shape[1]

    unique_reports = valid["exp_id"].unique()
    print(f"    Computing mean embeddings for {len(unique_reports):,} reports ...")

    # Sort by _idx for sequential access on the mmap
    valid_sorted = valid.sort_values("_idx")
    result = np.zeros((len(unique_reports), emb_dim), dtype=np.float32)
    report_index = {r: i for i, r in enumerate(unique_reports)}
    accum_count = np.zeros(len(unique_reports), dtype=np.int32)

    chunk_size = 10_000
    idxs = valid_sorted["_idx"].values
    reps = valid_sorted["exp_id"].values
    for start in range(0, len(idxs), chunk_size):
        end = min(start + chunk_size, len(idxs))
        chunk_emb = np.array(emb[idxs[start:end]])
        for j in range(end - start):
            ri = report_index[reps[start + j]]
            result[ri] += chunk_emb[j]
            accum_count[ri] += 1

    mask = accum_count > 0
    result[mask] /= accum_count[mask, None]

    return pd.DataFrame(result, index=unique_reports).rename_axis("exp_id")


# ── Classification ────────────────────────────────────────────────────

def _make_models():
    """Return dict of model name -> sklearn Pipeline."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                multi_class="multinomial", max_iter=2000,
                class_weight="balanced", C=1.0, solver="lbfgs",
                random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300, class_weight="balanced",
                n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300, class_weight="balanced",
                random_state=RANDOM_STATE)),
        ]),
    }


def run_classification(X, y, feature_name, le):
    """Run 5-fold CV for model selection, evaluate best on held-out test set."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE,
    )
    cv = StratifiedKFold(N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models = _make_models()

    cv_rows = []
    best_f1, best_name, best_pipe = -1, None, None

    for name, pipe in models.items():
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["accuracy", "f1_macro", "balanced_accuracy"],
            n_jobs=-1,
        )
        row = dict(
            feature_set=feature_name,
            n_features=X.shape[1],
            model=name,
            cv_accuracy=f"{scores['test_accuracy'].mean():.3f}±{scores['test_accuracy'].std():.3f}",
            cv_f1_macro_mean=scores["test_f1_macro"].mean(),
            cv_f1_macro_std=scores["test_f1_macro"].std(),
            cv_bal_acc=f"{scores['test_balanced_accuracy'].mean():.3f}±{scores['test_balanced_accuracy'].std():.3f}",
        )
        cv_rows.append(row)
        if row["cv_f1_macro_mean"] > best_f1:
            best_f1 = row["cv_f1_macro_mean"]
            best_name = name
            best_pipe = pipe

    # Baselines
    for strategy in ("stratified", "most_frequent"):
        dummy = DummyClassifier(strategy=strategy, random_state=RANDOM_STATE)
        scores = cross_validate(
            dummy, X_train, y_train, cv=cv,
            scoring=["accuracy", "f1_macro", "balanced_accuracy"], n_jobs=-1,
        )
        cv_rows.append(dict(
            feature_set=feature_name,
            n_features=X.shape[1],
            model=f"Chance ({strategy})",
            cv_accuracy=f"{scores['test_accuracy'].mean():.3f}",
            cv_f1_macro_mean=scores["test_f1_macro"].mean(),
            cv_f1_macro_std=scores["test_f1_macro"].std(),
            cv_bal_acc=f"{scores['test_balanced_accuracy'].mean():.3f}",
        ))

    # Evaluate best model on held-out test
    best_pipe.fit(X_train, y_train)
    y_pred = best_pipe.predict(X_test)

    test_metrics = dict(
        feature_set=feature_name,
        best_model=best_name,
        test_accuracy=accuracy_score(y_test, y_pred),
        test_f1_macro=f1_score(y_test, y_pred, average="macro"),
        test_balanced_acc=balanced_accuracy_score(y_test, y_pred),
    )

    cm = confusion_matrix(y_test, y_pred)
    cr = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)

    return cv_rows, test_metrics, cm, cr, best_pipe, best_name


# ── Figures ───────────────────────────────────────────────────────────

def _save(fig, stem):
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {Path(stem).name}.png/pdf")


def fig_cv_comparison(all_cv, fig_dir):
    """Bar chart: macro-F1 across feature sets and models."""
    df = pd.DataFrame(all_cv)
    real = df[~df["model"].str.startswith("Chance")]
    chance = df[df["model"] == "Chance (stratified)"]

    feature_sets = real["feature_set"].unique()
    models = real["model"].unique()
    n_fs, n_m = len(feature_sets), len(models)
    colors = ["#2C3E50", "#E74C3C", "#3498DB"]

    fig, ax = plt.subplots(figsize=(max(8, n_fs * 2.5), 5))
    x = np.arange(n_fs)
    w = 0.8 / n_m

    for i, model in enumerate(models):
        sub = real[real["model"] == model]
        vals, errs = [], []
        for fs in feature_sets:
            row = sub[sub["feature_set"] == fs]
            vals.append(row["cv_f1_macro_mean"].iloc[0] if len(row) else 0)
            errs.append(row["cv_f1_macro_std"].iloc[0] if len(row) else 0)
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, yerr=errs,
               label=model, color=colors[i], capsize=3, alpha=0.85)

    if len(chance):
        ax.axhline(chance["cv_f1_macro_mean"].iloc[0], color="gray",
                    ls="--", lw=1.5, label="Chance (stratified)")

    ax.set_xticks(x)
    ax.set_xticklabels(feature_sets, fontsize=11)
    ax.set_ylabel("Macro F1 (5-fold CV)", fontsize=12)
    ax.set_title("Drug Class Decoding from Interoceptive Signatures",
                 fontsize=13, fontweight="bold")
    ax.legend(frameon=True, fontsize=9)
    ax.set_ylim(0, min(1.0, max(ax.get_ylim()[1] * 1.2, 0.3)))
    _save(fig, fig_dir / "fig1_cv_comparison")


def fig_confusion(cm, labels, feat_name, model_name, fig_dir):
    """Normalized confusion matrix."""
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")
    axes[0].set_title("Counts")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")
    axes[1].set_title("Recall (row-normalized)")

    fig.suptitle(f"Confusion Matrix: {feat_name} + {model_name}",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, fig_dir / "fig2_confusion_matrix")


def fig_class_f1(report_dict, labels, feat_name, fig_dir):
    """Per-class precision / recall / F1."""
    precs = [report_dict[c]["precision"] for c in labels]
    recs = [report_dict[c]["recall"] for c in labels]
    f1s = [report_dict[c]["f1-score"] for c in labels]
    supports = [int(report_dict[c]["support"]) for c in labels]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, precs, w, label="Precision", alpha=0.8, color="#3498DB")
    ax.bar(x, recs, w, label="Recall", alpha=0.8, color="#E74C3C")
    ax.bar(x + w, f1s, w, label="F1", alpha=0.8, color="#2ECC71")
    for i, s in enumerate(supports):
        ax.text(i, max(f1s[i], precs[i], recs[i]) + 0.02, f"n={s}",
                ha="center", fontsize=8, color="gray")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.0)
    ax.set_title(f"Per-Class Metrics ({feat_name})", fontsize=13, fontweight="bold")
    ax.legend(frameon=True)
    fig.tight_layout()
    _save(fig, fig_dir / "fig3_class_f1")


def fig_domain_coefficients(pipeline, classes, fig_dir):
    """Logistic regression coefficient heatmap (domain features)."""
    coefs = pipeline.named_steps["clf"].coef_
    dlabels = [DOMAIN_LABELS[d] for d in INTERO_DOMAINS]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(coefs, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                xticklabels=dlabels, yticklabels=classes, ax=ax)
    ax.set_xlabel("Interoceptive Domain", fontsize=11)
    ax.set_ylabel("Drug Class", fontsize=11)
    ax.set_title("Logistic Regression Coefficients: Domain -> Drug Class",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, fig_dir / "fig4_domain_coefficients")


def fig_feature_importance(pipeline, feat_names, fig_dir, top_n=25):
    """Random Forest feature importance (top N)."""
    imp = pipeline.named_steps["clf"].feature_importances_
    idx = np.argsort(imp)[-top_n:]

    fig, ax = plt.subplots(figsize=(8, max(5, top_n * 0.28)))
    ax.barh(range(len(idx)), imp[idx], color="#3498DB", alpha=0.8)
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feat_names[i] for i in idx], fontsize=9)
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {top_n} Predictive Features (Random Forest)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, fig_dir / "fig5_feature_importance")


def fig_domain_radar(domain_feat, report_classes, fig_dir):
    """Radar plot of mean domain profiles per drug class."""
    means = domain_feat.copy()
    means["drug_class"] = report_classes.reindex(means.index)
    class_means = means.groupby("drug_class")[INTERO_DOMAINS].mean()

    n_d = len(INTERO_DOMAINS)
    angles = np.linspace(0, 2 * np.pi, n_d, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for cls in CLASS_ORDER:
        if cls not in class_means.index:
            continue
        vals = class_means.loc[cls].values.tolist() + [class_means.loc[cls].values[0]]
        ax.plot(angles, vals, "o-", lw=1.5, label=cls, markersize=4,
                color=CLASS_COLORS.get(cls, "#999"))
        ax.fill(angles, vals, alpha=0.05, color=CLASS_COLORS.get(cls, "#999"))

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([DOMAIN_LABELS[d] for d in INTERO_DOMAINS], fontsize=9)
    ax.set_title("Mean Interoceptive Domain Profiles by Drug Class",
                 fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9,
              frameon=True)
    fig.tight_layout()
    _save(fig, fig_dir / "fig6_domain_radar")


# ── Main ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Interoceptive decoding analysis")
    ap.add_argument("--include-embedding", action="store_true",
                    help="Include mean embedding features (loads ~22 GB)")
    ap.add_argument("--min-domain-sents", type=int, default=MIN_DOMAIN_SENTENCES)
    args = ap.parse_args()

    t0 = time.time()
    fig_dir = OUTPUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "metrics").mkdir(exist_ok=True)

    # ── Load & filter ────────────────────────────────────────────────
    df, report_classes, active_order = load_and_filter(args.min_domain_sents)
    topic_summary = pd.read_csv(TOPIC_SUMMARY_PATH)

    # ── Leakage check ────────────────────────────────────────────────
    print("\n-- Leakage check --")
    drug_terms = {k.lower() for k in DRUG_CLASS_MAP}
    intero_ts = topic_summary[topic_summary["domain"].isin(INTERO_DOMAINS)]
    flagged = []
    for _, row in intero_ts.iterrows():
        words = {w.strip().lower() for w in str(row.get("top_words", "")).split(",")}
        overlap = words & drug_terms
        if overlap:
            flagged.append((row["topic_id"], overlap))
    if flagged:
        print(f"  WARNING: {len(flagged)} topics contain drug names: {flagged}")
    else:
        print("  No drug-name leakage in interoceptive topics.")

    # ── Build features ───────────────────────────────────────────────
    print("\n-- Building features --")
    feature_sets = {}

    domain_feat = build_domain_features(df)
    feature_sets["Domain (10d)"] = domain_feat
    print(f"  Domain:  {domain_feat.shape[0]:,} reports x {domain_feat.shape[1]} features")

    topic_feat = build_topic_features(df, topic_summary)
    nd = topic_feat.shape[1]
    feature_sets[f"Topic ({nd}d)"] = topic_feat
    print(f"  Topic:   {topic_feat.shape[0]:,} reports x {nd} features")

    common = domain_feat.index.intersection(topic_feat.index)
    combined = pd.concat([domain_feat.loc[common], topic_feat.loc[common]], axis=1)
    feature_sets[f"Domain+Topic ({combined.shape[1]}d)"] = combined
    print(f"  Combined:{combined.shape[0]:,} reports x {combined.shape[1]} features")

    # Interoceptive probability distribution (uses ALL sentences, not just intero)
    print("  InteroProb features ...")
    iprob_feat = build_intero_prob_features(report_classes.index)
    nd_ip = iprob_feat.shape[1]
    feature_sets[f"InteroProb ({nd_ip}d)"] = iprob_feat
    print(f"  InteroProb:{iprob_feat.shape[0]:,} reports x {nd_ip} features")

    # InteroProb + Topic combined
    common_ip = iprob_feat.index.intersection(topic_feat.index)
    ip_topic = pd.concat([iprob_feat.loc[common_ip], topic_feat.loc[common_ip]], axis=1)
    feature_sets[f"InteroProb+Topic ({ip_topic.shape[1]}d)"] = ip_topic
    print(f"  IntProb+Topic:{ip_topic.shape[0]:,} reports x {ip_topic.shape[1]} features")

    if args.include_embedding:
        print("  Embedding features ...")
        emb_feat = build_embedding_features(df)
        feature_sets[f"Embedding ({emb_feat.shape[1]}d)"] = emb_feat
        print(f"  Embedding:{emb_feat.shape[0]:,} reports x {emb_feat.shape[1]} features")

    # ── Classify ─────────────────────────────────────────────────────
    print("\n-- Classification --")
    le = LabelEncoder()
    le.fit(active_order)

    all_cv, all_test = [], []
    best_overall = dict(cv_f1=-1, f1=-1)
    domain_lr = None

    for feat_name, feat_df in feature_sets.items():
        common_ids = feat_df.index.intersection(report_classes.index)
        X = feat_df.loc[common_ids].values.astype(np.float32)
        y = le.transform(report_classes.loc[common_ids].values)
        print(f"\n  {feat_name}  ({len(common_ids):,} reports)")

        cv_rows, test_m, cm, cr, best_pipe, best_model = run_classification(
            X, y, feat_name, le,
        )
        all_cv.extend(cv_rows)
        all_test.append(test_m)

        for r in cv_rows:
            tag = r["model"]
            f1m = r["cv_f1_macro_mean"]
            f1s = r["cv_f1_macro_std"]
            if tag.startswith("Chance"):
                print(f"    {tag:25s}  F1={f1m:.3f}")
            else:
                print(f"    {tag:25s}  F1={f1m:.3f}+/-{f1s:.3f}  {r['cv_accuracy']}")

        print(f"    >> Best: {best_model} -> Test F1={test_m['test_f1_macro']:.3f}  "
              f"Acc={test_m['test_accuracy']:.3f}")

        # Select the overall feature set by training-set cross-validation
        # (mean macro-F1 of the CV-selected estimator), never by test-set
        # performance, so the test set remains an untouched final evaluation.
        best_cv_f1 = max(r["cv_f1_macro_mean"] for r in cv_rows
                         if not r["model"].startswith("Chance"))
        if best_cv_f1 > best_overall["cv_f1"]:
            best_overall.update(
                cv_f1=best_cv_f1, f1=test_m["test_f1_macro"],
                feat=feat_name, model=best_model,
                cm=cm, cr=cr, pipe=best_pipe, feat_df=feat_df,
            )

        # Stash domain LogReg for coefficient plot
        if feat_name == "Domain (10d)":
            lr = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    multi_class="multinomial", max_iter=2000,
                    class_weight="balanced", C=1.0, solver="lbfgs",
                    random_state=RANDOM_STATE)),
            ])
            lr.fit(X, y)
            domain_lr = lr

    # ── Figures ──────────────────────────────────────────────────────
    print("\n-- Generating figures --")
    fig_cv_comparison(all_cv, fig_dir)
    fig_confusion(best_overall["cm"], le.classes_,
                  best_overall["feat"], best_overall["model"], fig_dir)
    fig_class_f1(best_overall["cr"], le.classes_, best_overall["feat"], fig_dir)

    if domain_lr is not None:
        fig_domain_coefficients(domain_lr, le.classes_, fig_dir)

    # Feature importance for topic or combined features
    if best_overall["feat"].startswith(("Topic", "Domain+Topic")):
        feat_df = best_overall["feat_df"]
        common_ids = feat_df.index.intersection(report_classes.index)
        X_all = feat_df.loc[common_ids].values.astype(np.float32)
        y_all = le.transform(report_classes.loc[common_ids].values)
        rf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300, class_weight="balanced",
                n_jobs=-1, random_state=RANDOM_STATE)),
        ])
        rf.fit(X_all, y_all)
        # Build readable feature names
        topic_names = dict(zip(topic_summary["topic_id"], topic_summary["name"]))
        names = []
        for c in feat_df.columns:
            if c in DOMAIN_LABELS:
                names.append(DOMAIN_LABELS[c])
            elif c in topic_names:
                raw = topic_names[c]
                # "0_heart_rate_beating" -> "heart rate beating"
                parts = str(raw).split("_", 1)
                names.append(parts[1].replace("_", " ") if len(parts) > 1 else raw)
            else:
                names.append(str(c))
        fig_feature_importance(rf, names, fig_dir)

    fig_domain_radar(domain_feat, report_classes, fig_dir)

    # ── Save metrics ─────────────────────────────────────────────────
    print("\n-- Saving results --")
    pd.DataFrame(all_cv).to_csv(OUTPUT_DIR / "metrics" / "cv_results.csv", index=False)
    pd.DataFrame(all_test).to_csv(OUTPUT_DIR / "metrics" / "test_results.csv", index=False)

    cr_df = pd.DataFrame(best_overall["cr"]).T
    cr_df.to_csv(OUTPUT_DIR / "metrics" / "classification_report_best.csv")

    cm_df = pd.DataFrame(best_overall["cm"], index=le.classes_, columns=le.classes_)
    cm_df.to_csv(OUTPUT_DIR / "metrics" / "confusion_matrix.csv")

    config = dict(
        min_domain_sentences=args.min_domain_sents,
        test_size=TEST_SIZE,
        n_cv_folds=N_CV_FOLDS,
        include_embedding=args.include_embedding,
        psychedelic_splits=PSYCHEDELIC_SPLITS,
        psychedelic_subclass={k: sorted(v) for k, v in PSYCHEDELIC_SUBCLASS.items()},
        class_order=active_order,
        best_feature_set=best_overall["feat"],
        best_model=best_overall["model"],
        selection_criterion="training-set 5-fold CV macro-F1 (test set not used for selection)",
        best_cv_f1=round(best_overall["cv_f1"], 4),
        best_test_f1=round(best_overall["f1"], 4),
        n_reports=int(len(report_classes)),
        elapsed_seconds=round(time.time() - t0, 1),
    )
    (OUTPUT_DIR / "config.json").write_text(json.dumps(config, indent=2))

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  INTEROCEPTIVE DECODING COMPLETE")
    print(f"  Best: {best_overall['feat']} + {best_overall['model']}")
    print(f"  Test Macro-F1: {best_overall['f1']:.3f}")
    print(f"  Elapsed: {elapsed:.0f}s")
    print(f"  Results: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
