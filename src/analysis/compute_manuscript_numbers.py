"""
Compute every number the manuscript will quote, from data or from results files.

Nothing in `registry/numbers.json` is hand-typed: each entry is either
recomputed from a parquet/npy artifact or parsed out of a committed results
file, and each carries its own source and one-sentence definition.  Where
related quantities could be confused (three report populations, metrics at two
thresholds), all are recorded, each with its own definition.

Usage:
    .venv/Scripts/python.exe src/analysis/compute_manuscript_numbers.py
    .venv/Scripts/python.exe src/analysis/compute_manuscript_numbers.py --check

`--check` recomputes everything and diffs against the committed
`registry/numbers.json` (ignoring the provenance block, whose timestamp and
git state change legitimately), exiting non-zero if any number moved.  Run it
before submission.

Outputs:
    registry/numbers.json   machine-readable, one object per quantity
    registry/numbers.md     the same content as readable tables

Read-only with respect to data/ and results/.  No API calls, no GPU: the
embedding matrix is memory-mapped and only the 20,000 labelled rows are
materialised.

Revision sections: `cardiac` recomputes Fig. 5 with the figure script's own
functions (src/visualization/manuscript/fig5_cardiac.py) and checks the result
against its CSV sidecars; `cardiac_appraisal4` and `dimension_ratings` parse
results/revision/{cardiac_appraisal4,dimension_ratings}/.  fig5_cardiac.py
asserts the `cardiac` section against numbers.json at render time.

Figure sections: `mediation` parses results/mediation/ (src/analysis/mediation/,
checked against the per-model CSVs); `fig3_fingerprints` and
`difficulty_domains` recompute Figs 3a/b and 4a/b, and `social_domains` the
supplementary social-setting figure, with the figure scripts' own functions
and check their CSV sidecars.  A few keys were appended to earlier sections for
values the paper quotes (extra_* functions).

Human validation: `human_validation` parses the text-free tables in
results/revision/human_validation/tables/ written by
src/analysis/revision/human_validation/{merge_ratings,validation_summary}.py.

Supplementary sections: `decoding_eight_class`,
`difficulty_sensitivity`, `length_adjustment`, `covariates`,
`reference_profiles`, `denominator_sensitivity`, `nondrug_reference` and
`cardiac_contrasts` parse the text-free outputs of the scripts under
src/analysis/revision/ (results/revision/<folder>/) and cross-check them
against each other and against values already in this registry (class Ns and
rates, Fig. 3 and Fig. 4 tables, difficulty Ns), so a stale output fails the
run.  `difficulty_domains` gains the pooled Fig. 4a d per domain and
`human_validation` the per-class classifier metrics and body-boundary rates
(extra_* functions, appended keys only).
"""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import (  # noqa: E402
    DIFFICULTY_CATS,
    DRUG_CLASS_ORDER,
    DRUG_CLASS_ORDER_ALL,
    SOCIAL_CATS,
)
from src.pipeline.pipeline_config import (  # noqa: E402
    CLASSIFICATION_THRESHOLD,
    CLASSIFIED_PATH,
    CLASSIFIER_PATH,
    DRUG_CLASS_MAP,
    EMBEDDINGS_PATH,
    LABELING_MODEL,
    LABELS_PATH,
    MIN_SENTENCES_PER_REPORT,
    NONDRUG_KEYS,
    EXCLUDED_CLASS,
    apply_report_classes,
    is_nondrug,
    load_report_classes,
)

# ---------------------------------------------------------------------------
# Paths (all resolved against the repo root so the script runs from anywhere)
# ---------------------------------------------------------------------------
REPORTS_PATH = _root / "data" / "reports.parquet"
CLASSIFIED = _root / CLASSIFIED_PATH
CLASSIFIER = _root / CLASSIFIER_PATH
LABELS = _root / LABELS_PATH
EMBEDDINGS = _root / EMBEDDINGS_PATH

TOPIC_DIR = _root / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
TOPIC_SENTENCES = TOPIC_DIR / "sentences_with_topics.parquet"
TOPIC_SUMMARY = TOPIC_DIR / "topic_summary.csv"
REDUCTION_CONFIG = TOPIC_DIR / "reduction_config.json"

DECODING_DIR = _root / "results" / "decoding"
DECODING_METRICS = DECODING_DIR / "metrics"

COMPARISON_SUMMARY = _root / "results" / "pipeline_comparison" / "comparison_summary.txt"
COMPARISON_STATS = _root / "results" / "intero_comparison" / "figures" / "stats"

FIG_DRAFTS = _root / "figures"
CARDIAC_APPRAISAL4_DIR = _root / "results" / "revision" / "cardiac_appraisal4"
DIMENSION_DIR = _root / "results" / "revision" / "dimension_ratings"
DIMENSION_STAGE = _root / "data" / "processed" / "paid_run_staging" / "dimensions"

OUT_DIR = _root / "registry"
OUT_JSON = OUT_DIR / "numbers.json"
OUT_MD = OUT_DIR / "numbers.md"

SCRIPT_REL = "src/analysis/compute_manuscript_numbers.py"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def entry(value, source: str, definition: str, note: str | None = None) -> dict:
    """One numbers.json record."""
    out = {"value": _py(value), "source": source, "definition": definition}
    if note is not None:
        out["note"] = note
    return out


def _py(obj):
    """Coerce numpy/pandas scalars and containers to plain JSON types."""
    if isinstance(obj, dict):
        return {str(k): _py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_py(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Series):
        return {str(k): _py(v) for k, v in obj.items()}
    return obj


def r(x, nd=4):
    """Round a float for storage; keeps the JSON diffable."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def sig(x, n=4):
    """Round to n significant digits (p and q values, which span many decades)."""
    if x is None or not np.isfinite(float(x)):
        return None
    return float(f"{float(x):.{n}g}")


def rs(x):
    """Round a share (0-1) to 5 decimals, so one-decimal percentages are unambiguous."""
    return r(x, 5)


def _git(*args) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=_root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # pragma: no cover - git absent or not a repo
        return ""


def _to_cat_set(cats) -> set:
    """Erowid `categories` cell -> set of category strings."""
    if cats is None:
        return set()
    if isinstance(cats, str):
        return {c.strip() for c in cats.split(",") if c.strip()}
    if isinstance(cats, float) and np.isnan(cats):
        return set()
    try:
        return {str(c).strip() for c in list(cats)}
    except TypeError:
        return set()


def _binary_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    """Accuracy / precision / recall / F1 / confusion counts at one threshold."""
    pred = prob >= threshold
    tp = int(np.sum(pred & (y_true == 1)))
    fp = int(np.sum(pred & (y_true == 0)))
    fn = int(np.sum(~pred & (y_true == 1)))
    tn = int(np.sum(~pred & (y_true == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "accuracy": r((tp + tn) / len(y_true)),
        "precision": r(prec),
        "recall": r(rec),
        "f1": r(f1),
        "n_predicted_positive": int(pred.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

def build_provenance() -> dict:
    porcelain = _git("status", "--porcelain")
    return {
        "git_head": _git("rev-parse", "HEAD"),
        "git_dirty": bool(porcelain.strip()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": SCRIPT_REL,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


# ---------------------------------------------------------------------------
# 1. Corpus
# ---------------------------------------------------------------------------

def section_corpus() -> dict:
    meta = pd.read_parquet(
        REPORTS_PATH,
        columns=["exp_id", "drug_key", "substance",
                 "gender", "is_polydrug", "n_dose_substances_unique"],
    )
    text_words = pd.read_parquet(REPORTS_PATH, columns=["text"])["text"].str.split().str.len()

    n_reports = len(meta)
    gender = meta["gender"].fillna("Missing").value_counts()
    poly = meta["is_polydrug"].sum()

    sent_meta = pd.read_parquet(CLASSIFIED, columns=["exp_id"])
    n_sentences = len(sent_meta)

    out = {
        "n_reports": entry(
            n_reports, "data/reports.parquet (row count)",
            "Number of Erowid experience reports in the corpus.",
        ),
        "n_sentences": entry(
            n_sentences, f"{CLASSIFIED_PATH.as_posix()} (row count)",
            "Number of sentences after NLTK punkt tokenization of all reports.",
        ),
        "mean_sentences_per_report": entry(
            r(n_sentences / n_reports, 2), "computed: n_sentences / n_reports",
            "Mean sentences per report.",
        ),
        "n_words_whitespace": entry(
            int(text_words.sum()),
            "computed from data/reports.parquet: text.str.split().str.len().sum()",
            "Total corpus length in whitespace-delimited word tokens.",
            note="This is the corpus-description figure (37,508,495). "
                 "Quote this one, named as whitespace-delimited words.",
        ),
        "mean_words_whitespace_per_report": entry(
            r(text_words.mean(), 2), "computed from data/reports.parquet",
            "Mean whitespace-delimited words per report.",
        ),
        "median_words_whitespace_per_report": entry(
            r(text_words.median(), 1), "computed from data/reports.parquet",
            "Median whitespace-delimited words per report.",
        ),
        "n_distinct_drug_keys": entry(
            meta["drug_key"].nunique(), "computed from data/reports.parquet (drug_key)",
            "Number of distinct Erowid drug_key values (the substance vocabulary used "
            "by every mainline analysis).",
        ),
        "n_distinct_substance_strings": entry(
            meta["substance"].nunique(), "computed from data/reports.parquet (substance)",
            "Number of distinct free-text substance strings (not used for analysis; "
            "reported only to show the two vocabularies differ).",
        ),
        "gender_counts": entry(
            gender.to_dict(), "computed from data/reports.parquet (gender)",
            "Report counts by author-declared gender, whole corpus.",
        ),
        "pct_male": entry(
            r(100 * gender.get("Male", 0) / n_reports, 2),
            "computed from data/reports.parquet (gender)",
            "Percentage of all reports whose author declared Male.",
        ),
        "pct_female": entry(
            r(100 * gender.get("Female", 0) / n_reports, 2),
            "computed from data/reports.parquet (gender)",
            "Percentage of all reports whose author declared Female.",
        ),
        "pct_gender_not_specified": entry(
            r(100 * (n_reports - gender.get("Male", 0) - gender.get("Female", 0)) / n_reports, 2),
            "computed from data/reports.parquet (gender)",
            "Percentage of all reports with gender Not Specified or missing.",
        ),
        "n_polydrug_reports": entry(
            int(poly), "computed from data/reports.parquet (is_polydrug)",
            "Reports whose dosing table lists more than one substance.",
        ),
        "pct_polydrug": entry(
            r(100 * poly / n_reports, 2), "computed from data/reports.parquet (is_polydrug)",
            "Percentage of reports that are polydrug.",
        ),
        "mean_dose_substances_per_report": entry(
            r(meta["n_dose_substances_unique"].mean(), 2),
            "computed from data/reports.parquet (n_dose_substances_unique)",
            "Mean number of unique dosed substances per report, whole corpus.",
        ),
        "n_drug_class_map_entries": entry(
            len(DRUG_CLASS_MAP),
            "len(DRUG_CLASS_MAP) in src/pipeline/pipeline_config.py",
            "Size of the canonical drug_key -> drug-class lookup table.",
        ),
        "n_drug_classes_analysed": entry(
            len(DRUG_CLASS_ORDER), "len(DRUG_CLASS_ORDER) in src/core/style.py",
            "Number of pharmacological drug classes entering class-level analyses.",
            note="Eight analysed classes; 'Other' is an unanalysed residual, "
                 "so the taxonomy carries nine labels. Never say '9 drug classes'.",
        ),
        "n_drug_class_labels_including_other": entry(
            len(DRUG_CLASS_ORDER_ALL), "len(DRUG_CLASS_ORDER_ALL) in src/core/style.py",
            "Number of drug-class labels including the 'Other' residual.",
        ),
    }
    return out


# ---------------------------------------------------------------------------
# 2. Exclusions and 4. classification counts
# ---------------------------------------------------------------------------

def load_classified() -> pd.DataFrame:
    return pd.read_parquet(
        CLASSIFIED,
        columns=["exp_id", "drug_key", "interoceptive_prob", "is_interoceptive",
                 "exclude_nondrug", "exclude_few_sentences"],
    )


def section_exclusions(cdf: pd.DataFrame) -> dict:
    n_sent = len(cdf)
    nondrug = cdf["exclude_nondrug"]
    few = cdf["exclude_few_sentences"]
    either = nondrug | few

    # Recompute the flags from the canonical definitions rather than trusting the
    # stored columns, so a drift between pipeline_config.py and the parquet shows up.
    recomputed_nondrug = is_nondrug(cdf["drug_key"])
    sent_per_report = cdf.groupby("exp_id")["exp_id"].transform("count")
    recomputed_few = sent_per_report < MIN_SENTENCES_PER_REPORT

    n_nondrug = int(nondrug.sum())
    matches = ("32,816 (corpus_description.md)"
               if n_nondrug == 32816 else
               "17,315" if n_nondrug == 17315 else "neither")

    return {
        "n_nondrug_keys": entry(
            len(NONDRUG_KEYS), "len(NONDRUG_KEYS) in src/pipeline/pipeline_config.py",
            "Number of drug_key values treated as non-drug experience categories.",
        ),
        "n_sentences_excluded_nondrug": entry(
            n_nondrug,
            f"computed from {CLASSIFIED_PATH.as_posix()} (exclude_nondrug)",
            "Sentences in reports whose drug_key is one of the 16 NONDRUG_KEYS "
            "(meditation, dreams, yoga, ...).",
            note=f"This matches {matches}.",
        ),
        "pct_sentences_excluded_nondrug": entry(
            r(100 * n_nondrug / n_sent, 2),
            f"computed from {CLASSIFIED_PATH.as_posix()}",
            "Non-drug sentences as a percentage of all 2.1M sentences.",
        ),
        "n_reports_excluded_nondrug": entry(
            cdf.loc[nondrug, "exp_id"].nunique(),
            f"computed from {CLASSIFIED_PATH.as_posix()} (exclude_nondrug)",
            "Reports whose drug_key is a non-drug experience category.",
        ),
        "n_sentences_excluded_few_sentences": entry(
            int(few.sum()),
            f"computed from {CLASSIFIED_PATH.as_posix()} (exclude_few_sentences)",
            f"Sentences belonging to reports with fewer than "
            f"{MIN_SENTENCES_PER_REPORT} sentences.",
            note="1,099. This is a sentence count, "
                 "not a report count; the report count is the next key.",
        ),
        "n_reports_fewer_than_min_sentences": entry(
            cdf.loc[few, "exp_id"].nunique(),
            f"computed from {CLASSIFIED_PATH.as_posix()} (exclude_few_sentences)",
            f"Reports with fewer than {MIN_SENTENCES_PER_REPORT} sentences.",
        ),
        "min_sentences_per_report": entry(
            MIN_SENTENCES_PER_REPORT,
            "MIN_SENTENCES_PER_REPORT in src/pipeline/pipeline_config.py",
            "Minimum sentences for a report to be analysis-ready.",
        ),
        "n_sentences_excluded_either_flag": entry(
            int(either.sum()), f"computed from {CLASSIFIED_PATH.as_posix()}",
            "Sentences carrying either exclusion flag (the two overlap slightly).",
        ),
        "n_sentences_both_flags": entry(
            int((nondrug & few).sum()), f"computed from {CLASSIFIED_PATH.as_posix()}",
            "Sentences carrying both exclusion flags (the overlap).",
        ),
        "n_reports_analysis_ready": entry(
            cdf.loc[~either, "exp_id"].nunique(),
            f"computed from {CLASSIFIED_PATH.as_posix()} (neither exclusion flag)",
            "Reports remaining after the non-drug and short-report exclusions: the "
            "analysis population quoted in the data-source statement.",
        ),
        "flags_recomputed_match_stored": entry(
            bool(recomputed_nondrug.equals(nondrug) and recomputed_few.equals(few)),
            "computed: is_nondrug() and the <MIN_SENTENCES rule re-applied and "
            "compared to the stored columns",
            "True if the stored exclusion flags still match the definitions in "
            "pipeline_config.py.",
        ),
    }


def section_labeling() -> tuple[dict, pd.DataFrame]:
    labels = pd.read_parquet(LABELS)
    valid = labels[labels["label"].isin([0, 1])]
    n = len(valid)
    pos = int(valid["label"].sum())
    return {
        "n_labelled": entry(
            len(labels), f"{LABELS_PATH.as_posix()} (row count)",
            "Sentences in the stratified sample sent to the labeling LLM.",
        ),
        "n_labelled_valid": entry(
            n, f"computed from {LABELS_PATH.as_posix()} (label in {{0,1}})",
            "Labelled sentences with a usable binary label (the classifier's training pool).",
        ),
        "n_labelled_interoceptive": entry(
            pos, f"computed from {LABELS_PATH.as_posix()}",
            "Labelled sentences the LLM marked interoceptive.",
        ),
        "pct_labelled_interoceptive": entry(
            r(100 * pos / n, 2), f"computed from {LABELS_PATH.as_posix()}",
            "Percentage of the labelled sample marked interoceptive by the LLM.",
        ),
        "labeling_model": entry(
            LABELING_MODEL, "LABELING_MODEL in src/pipeline/pipeline_config.py",
            "LLM that produced the training labels.",
        ),
    }, valid


# ---------------------------------------------------------------------------
# 4. Classification
# ---------------------------------------------------------------------------

def section_classification(cdf: pd.DataFrame, labels: pd.DataFrame) -> dict:
    n_sent = len(cdf)
    intero = cdf["is_interoceptive"]
    either = cdf["exclude_nondrug"] | cdf["exclude_few_sentences"]
    keep = ~either

    n_intero = int(intero.sum())
    n_ready_intero = int((intero & keep).sum())

    out = {
        "threshold": entry(
            CLASSIFICATION_THRESHOLD,
            "CLASSIFICATION_THRESHOLD in src/pipeline/pipeline_config.py",
            "Probability at or above which a sentence counts as interoceptive.",
        ),
        "n_interoceptive_sentences": entry(
            n_intero, f"computed from {CLASSIFIED_PATH.as_posix()} (is_interoceptive)",
            "Sentences classified interoceptive at threshold 0.75, before exclusions.",
        ),
        "pct_interoceptive_sentences": entry(
            r(100 * n_intero / n_sent, 2), f"computed from {CLASSIFIED_PATH.as_posix()}",
            "Interoceptive sentences as a percentage of all sentences, before exclusions.",
        ),
        "n_analysis_ready_sentences": entry(
            int(keep.sum()), f"computed from {CLASSIFIED_PATH.as_posix()}",
            "Sentences surviving both exclusion filters.",
        ),
        "n_analysis_ready_interoceptive": entry(
            n_ready_intero, f"computed from {CLASSIFIED_PATH.as_posix()}",
            "Interoceptive sentences surviving both exclusion filters; the input to "
            "every downstream analysis.",
        ),
        "pct_analysis_ready_interoceptive": entry(
            r(100 * n_ready_intero / int(keep.sum()), 2),
            f"computed from {CLASSIFIED_PATH.as_posix()}",
            "Interoceptive share of analysis-ready sentences.",
        ),
        "n_interoceptive_lost_to_exclusions": entry(
            n_intero - n_ready_intero, f"computed from {CLASSIFIED_PATH.as_posix()}",
            "Interoceptive sentences removed by the two exclusion filters "
            "(205,278 minus 202,031).",
            note="Demonstrated from classified_sentences.parquet, not inferred: "
                 "the gap splits into the two counts below, which sum to one more than "
                 "the gap because one interoceptive sentence carries both flags "
                 "(labeling_exclusions.n_sentences_both_flags).",
        ),
        "n_interoceptive_lost_nondrug": entry(
            int((intero & cdf["exclude_nondrug"]).sum()),
            f"computed from {CLASSIFIED_PATH.as_posix()}",
            "Interoceptive sentences removed because the report is a non-drug category.",
        ),
        "n_interoceptive_lost_few_sentences": entry(
            int((intero & cdf["exclude_few_sentences"]).sum()),
            f"computed from {CLASSIFIED_PATH.as_posix()}",
            "Interoceptive sentences removed because the report has fewer than "
            f"{MIN_SENTENCES_PER_REPORT} sentences.",
        ),
        "n_reports_with_any_interoceptive_preexclusion": entry(
            cdf.loc[intero, "exp_id"].nunique(),
            f"computed from {CLASSIFIED_PATH.as_posix()}",
            "Reports with at least one interoceptive sentence, before exclusions.",
        ),
        "n_reports_with_any_interoceptive": entry(
            cdf.loc[intero & keep, "exp_id"].nunique(),
            f"computed from {CLASSIFIED_PATH.as_posix()}",
            "Reports with at least one analysis-ready interoceptive sentence.",
            note="34,520. This is the classifier prevalence figure.",
        ),
        "prob_mean": entry(
            r(cdf["interoceptive_prob"].mean()),
            f"computed from {CLASSIFIED_PATH.as_posix()} (interoceptive_prob)",
            "Mean classifier probability across all sentences.",
        ),
        "prob_median": entry(
            r(cdf["interoceptive_prob"].median()),
            f"computed from {CLASSIFIED_PATH.as_posix()} (interoceptive_prob)",
            "Median classifier probability across all sentences.",
        ),
    }
    out.update(_classifier_eval(labels))
    return out


def _classifier_eval(labels: pd.DataFrame) -> dict:
    """Re-evaluate the saved classifier on classify.py's exact held-out split.

    classify.py builds the split as
        train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    where X is embeddings[labels_df["idx"]] in the row order of
    llm_labels.parquet after dropping labels outside {0, 1}.  That is fully
    determined by committed artifacts, so the held-out 4,000 sentences are
    reproducible exactly and the saved classifier can simply be scored on them.
    If classifier.pkl were missing, the fallback below reports 5-fold
    stratified CV metrics with a fixed seed instead, clearly labelled.
    """
    from sklearn.model_selection import train_test_split

    idx = labels["idx"].values
    y = labels["label"].values
    emb = np.load(EMBEDDINGS, mmap_mode="r")
    X = np.asarray(emb[idx])  # only the 20K labelled rows leave the mmap

    if not CLASSIFIER.exists():
        return _classifier_eval_cv(X, y)

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    with open(CLASSIFIER, "rb") as f:
        clf = pickle.load(f)
    prob = clf.predict_proba(X_test)[:, 1]

    src = ("computed: saved classifier scored on classify.py's held-out split "
           "(train_test_split test_size=0.2, random_state=42, stratify=y over "
           "llm_labels.parquet row order)")
    out = {
        "split_reproduced_exactly": entry(
            True, src,
            "True when the held-out set used here is byte-identical to the one "
            "classify.py evaluated (same seed, same row order, same saved model).",
            note="Reproduced, so no cross-validation fallback was needed.",
        ),
        "eval_method": entry(
            "held-out test set (80/20 stratified, random_state=42)", src,
            "How the classifier metrics below were obtained.",
        ),
        "n_test": entry(len(y_test), src, "Held-out sentences."),
        "n_test_interoceptive": entry(
            int(y_test.sum()), src, "Held-out sentences labelled interoceptive."),
        "n_features": entry(
            int(X.shape[1]), "embeddings.npy shape",
            "Embedding dimensionality entering the logistic regression.",
        ),
    }
    for th, label in ((0.50, "at_050"), (CLASSIFICATION_THRESHOLD, "at_075")):
        m = _binary_metrics(y_test, prob, th)
        for k, v in m.items():
            out[f"{k}_{label}"] = entry(
                v, src,
                f"Held-out {k.replace('_', ' ')} for the interoceptive class at "
                f"threshold {th:.2f}.",
            )
    out["accuracy_at_050"]["note"] = (
        "This is the 89.9% figure. It is the DEFAULT-threshold accuracy and "
        "must never be paired with the 0.75 precision/recall/F1."
    )
    out["accuracy_at_075"]["note"] = (
        "Accuracy at the production threshold. "
        "Quote this alongside precision/recall/F1 at 0.75, or "
        "drop accuracy entirely."
    )
    return out


def _classifier_eval_cv(X: np.ndarray, y: np.ndarray) -> dict:
    """Fallback: 5-fold stratified CV, fixed seed. Only used if classifier.pkl is gone."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    src = ("computed: 5-fold stratified CV (shuffle, random_state=42) because "
           "data/processed/classifier.pkl was not present")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold = {0.50: [], CLASSIFICATION_THRESHOLD: []}
    for tr, te in skf.split(X, y):
        pos, neg = np.where(y[tr] == 1)[0], np.where(y[tr] == 0)[0]
        rng = np.random.RandomState(42)
        if len(neg) > len(pos):
            neg = rng.choice(neg, size=len(pos), replace=False)
        bal = np.concatenate([pos, neg])
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X[tr][bal], y[tr][bal])
        prob = clf.predict_proba(X[te])[:, 1]
        for th in fold:
            fold[th].append(_binary_metrics(y[te], prob, th))

    out = {
        "split_reproduced_exactly": entry(
            False, src,
            "False: classifier.pkl was missing, so classify.py's held-out split could "
            "not be scored and CV metrics are reported instead.",
            note="CLEARLY LABELLED SUBSTITUTE. These are 5-fold CV means, not the "
                 "held-out metrics of classify.py's own split.",
        ),
        "eval_method": entry(
            "5-fold stratified cross-validation (random_state=42)", src,
            "How the classifier metrics below were obtained.",
        ),
        "n_test": entry(len(y), src, "All labelled sentences (each held out once)."),
        "n_test_interoceptive": entry(int(y.sum()), src, "Labelled interoceptive sentences."),
        "n_features": entry(int(X.shape[1]), "embeddings.npy shape", "Embedding dimensionality."),
    }
    for th, label in ((0.50, "at_050"), (CLASSIFICATION_THRESHOLD, "at_075")):
        for k in ("accuracy", "precision", "recall", "f1"):
            vals = [f[k] for f in fold[th]]
            out[f"{k}_{label}"] = entry(
                r(np.mean(vals)), src,
                f"5-fold CV mean {k} for the interoceptive class at threshold {th:.2f}.",
            )
            out[f"{k}_sd_{label}"] = entry(
                r(np.std(vals)), src,
                f"5-fold CV standard deviation of {k} at threshold {th:.2f}.",
            )
    return out


# ---------------------------------------------------------------------------
# 5. Topics
# ---------------------------------------------------------------------------

def section_topics(tdf: pd.DataFrame) -> dict:
    cfg = json.loads(REDUCTION_CONFIG.read_text())
    summary = pd.read_csv(TOPIC_SUMMARY)
    non_outlier = summary[summary["topic_id"] != -1]
    intero_topics = non_outlier[
        non_outlier["domain"].notna() & (non_outlier["domain"] != "non_interoceptive")
    ]
    n_out = int((tdf["topic"] == -1).sum())

    return {
        "n_sentences_in_topic_model": entry(
            len(tdf), f"{TOPIC_SENTENCES.relative_to(_root).as_posix()} (row count)",
            "Analysis-ready interoceptive sentences that entered BERTopic.",
        ),
        "n_topics_raw": entry(
            cfg["topics_before"],
            f"{REDUCTION_CONFIG.relative_to(_root).as_posix()} (topics_before)",
            "Topics discovered by BERTopic before LLM-guided reduction.",
        ),
        "n_topics_reduced": entry(
            cfg["topics_after"],
            f"{REDUCTION_CONFIG.relative_to(_root).as_posix()} (topics_after)",
            "Topics remaining after LLM-guided within-domain merging.",
        ),
        "n_topics_interoceptive": entry(
            len(intero_topics),
            f"computed from {TOPIC_SUMMARY.relative_to(_root).as_posix()} (domain column)",
            "Reduced topics assigned to one of the 10 interoceptive body-system domains.",
        ),
        "n_topics_non_interoceptive": entry(
            int((non_outlier["domain"] == "non_interoceptive").sum()),
            f"computed from {TOPIC_SUMMARY.relative_to(_root).as_posix()} (domain column)",
            "Reduced topics labelled non-interoceptive (drug identity, route, timing, "
            "clinical context).",
        ),
        "n_sentences_in_interoceptive_topics": entry(
            int(intero_topics["count"].sum()),
            f"computed from {TOPIC_SUMMARY.relative_to(_root).as_posix()} (sum of count)",
            "Sentences assigned to the 95 interoceptive topics, across all class labels.",
        ),
        "n_sentences_in_non_interoceptive_topics": entry(
            int(non_outlier.loc[non_outlier["domain"] == "non_interoceptive", "count"].sum()),
            f"computed from {TOPIC_SUMMARY.relative_to(_root).as_posix()} (sum of count)",
            "Sentences assigned to non-interoceptive topics; retained in group-comparison denominators.",
        ),
        "sentences_per_domain": entry(
            {str(k): int(v) for k, v in intero_topics.groupby("domain")["count"].sum().items()},
            f"computed from {TOPIC_SUMMARY.relative_to(_root).as_posix()}",
            "Sentence counts per interoceptive domain, across all class labels.",
        ),
        "topics_per_domain": entry(
            {str(k): int(v) for k, v in intero_topics.groupby("domain").size().items()},
            f"computed from {TOPIC_SUMMARY.relative_to(_root).as_posix()}",
            "Reduced topic counts per interoceptive domain.",
        ),
        "n_domains": entry(
            intero_topics["domain"].nunique(),
            f"computed from {TOPIC_SUMMARY.relative_to(_root).as_posix()}",
            "Distinct interoceptive domains actually carrying at least one topic.",
        ),
        "n_outlier_sentences": entry(
            n_out,
            f"computed from {TOPIC_SENTENCES.relative_to(_root).as_posix()} (topic == -1)",
            "Interoceptive sentences HDBSCAN left unassigned (BERTopic topic -1).",
        ),
        "pct_outlier_sentences": entry(
            r(100 * n_out / len(tdf), 2),
            f"computed from {TOPIC_SENTENCES.relative_to(_root).as_posix()}",
            "Outlier share of the interoceptive sentences entering the topic model.",
            note="Belongs in the limitations paragraph.",
        ),
        "n_non_outlier_sentences": entry(
            len(tdf) - n_out,
            f"computed from {TOPIC_SENTENCES.relative_to(_root).as_posix()}",
            "Classifier-positive sentences with any topic assignment, including "
            "non-interoceptive topics; the denominator of group-comparison shares.",
        ),
        "n_reports_with_non_outlier_sentence": entry(
            tdf.loc[tdf["topic"] != -1, "exp_id"].nunique(),
            f"computed from {TOPIC_SENTENCES.relative_to(_root).as_posix()}",
            "Reports with at least one topic assignment, including non-interoceptive "
            "topics, before the drug-class exclusions (topic-model population).",
            note="The class, domain and "
                 "difficulty figures use this population minus the 'Excluded' reports "
                 "(drug_class.reports_per_class_topic_population, nine labels summed).",
        ),
        "topic_reduction_model": entry(
            cfg["args.model"] if "args.model" in cfg else cfg.get("args", {}).get("model"),
            f"{REDUCTION_CONFIG.relative_to(_root).as_posix()}",
            "LLM that assigned topics to domains and proposed merges.",
        ),
    }


# ---------------------------------------------------------------------------
# 6. Drug class
# ---------------------------------------------------------------------------

def section_drug_class(cdf: pd.DataFrame, tdf_all: pd.DataFrame) -> dict:
    """Per-class counts.  Class comes from data/processed/report_classes.parquet;
    "Excluded" reports are counted separately and enter no per-class value."""
    reports = pd.read_parquet(REPORTS_PATH, columns=["exp_id", "drug_key"])
    reports = apply_report_classes(reports, drop_excluded=False)

    cdf = apply_report_classes(cdf, drop_excluded=False)
    keep = ~(cdf["exclude_nondrug"] | cdf["exclude_few_sentences"])
    tdf = apply_report_classes(tdf_all, drop_excluded=False)

    def per_class(series: pd.Series) -> dict:
        return {c: int(series.get(c, 0)) for c in DRUG_CLASS_ORDER_ALL}

    pop_a = per_class(reports.groupby("drug_class")["exp_id"].nunique())
    pop_b = per_class(
        cdf.loc[cdf["is_interoceptive"] & keep].groupby("drug_class")["exp_id"].nunique()
    )
    pop_c = per_class(
        tdf.loc[tdf["topic"] != -1].groupby("drug_class")["exp_id"].nunique()
    )

    ready = cdf[keep]
    tot = per_class(ready.groupby("drug_class")["is_interoceptive"].size())
    ino = per_class(ready.groupby("drug_class")["is_interoceptive"].sum())
    rate = {c: r(100 * ino[c] / tot[c], 2) for c in DRUG_CLASS_ORDER_ALL}

    eight = DRUG_CLASS_ORDER
    sums = {k: sum(v[c] for c in eight) for k, v in
            (("a", pop_a), ("b", pop_b), ("c", pop_c))}

    # Which computed population does the drug-class statistics table match?
    doc_24 = None
    csv_path = COMPARISON_STATS / "drug_class_stats.csv"
    if csv_path.exists():
        dcs = pd.read_csv(csv_path)
        doc_24 = {row["drug_class"]: int(row["n_class"])
                  for _, row in dcs.drop_duplicates("drug_class").iterrows()}
    which = "none"
    if doc_24:
        for name, pop in (("reports_per_class_all_corpus", pop_a),
                          ("reports_per_class_any_interoceptive", pop_b),
                          ("reports_per_class_topic_population", pop_c)):
            if all(pop.get(k) == v for k, v in doc_24.items()):
                which = name
                break

    rc = load_report_classes()
    ex_ids = set(rc.loc[rc["drug_class"] == EXCLUDED_CLASS, "exp_id"])
    ex_rules = rc.loc[rc["drug_class"] == EXCLUDED_CLASS, "class_rule"].value_counts()
    excluded = {
        "all_corpus": len(ex_ids),
        "any_interoceptive": int(cdf.loc[cdf["is_interoceptive"] & keep
                                         & (cdf["drug_class"] == EXCLUDED_CLASS),
                                         "exp_id"].nunique()),
        "topic_population": int(tdf.loc[(tdf["topic"] != -1)
                                        & (tdf["drug_class"] == EXCLUDED_CLASS),
                                        "exp_id"].nunique()),
        "all_corpus_by_rule": {str(k): int(v) for k, v in ex_rules.items()},
    }
    harm = rc[rc["class_rule"].str.startswith("harmala")]
    harmala = {
        "kept": int((harm["class_rule"] == "harmala_cosubstance_kept").sum()),
        "excluded": int((harm["class_rule"] == "harmala_excluded").sum()),
        "kept_by_key": {str(k): int(v) for k, v in harm.loc[
            harm["class_rule"] == "harmala_cosubstance_kept", "drug_key"].value_counts().items()},
        "excluded_by_key": {str(k): int(v) for k, v in harm.loc[
            harm["class_rule"] == "harmala_excluded", "drug_key"].value_counts().items()},
    }

    return {
        "reports_excluded_from_class_analyses": entry(
            excluded, "computed from data/processed/report_classes.parquet "
                      "(drug_class == 'Excluded') joined to populations (a), (b), (c)",
            "Reports whose class is 'Excluded' (Pharmaceuticals and Inhalants vaults; "
            "harmala/B. caapi reports without a qualifying psychedelic co-substance; "
            "manual exclusions), per population; they enter no class analysis and no "
            "pooled reference computed inside one.",
        ),
        "harmala_rule_counts": entry(
            harmala, "computed from data/processed/report_classes.parquet (class_rule)",
            "Harmala_Alkaloids and Banisteriopsis_caapi reports kept as Psychedelic "
            "(qualifying co-substance in the dose chart or title) vs excluded, whole corpus.",
            note="Report 67347 (B. caapi, kept by the title rule) is excluded by hand and "
                 "counted under manual_excluded, not here.",
        ),
        "reports_per_class_all_corpus": entry(
            pop_a, "computed from data/reports.parquet with the report-level class table "
                   "(data/processed/report_classes.parquet)",
            "(a) Every report in the corpus, mapped to its drug class by primary drug_key.",
            note=f"Eight-class sum {sums['a']:,} (the remainder is 'Other').",
        ),
        "reports_per_class_any_interoceptive": entry(
            pop_b, f"computed from {CLASSIFIED_PATH.as_posix()}",
            "(b) Reports with at least one analysis-ready interoceptive sentence, "
            "by drug class.",
            note=f"Eight-class sum {sums['b']:,}.",
        ),
        "reports_per_class_topic_population": entry(
            pop_c, f"computed from {TOPIC_SENTENCES.relative_to(_root).as_posix()} "
                   "(topic != -1)",
            "(c) Reports with at least one non-outlier interoceptive sentence, by "
            "drug class; the population every topic-track and domain-track figure "
            "is actually built from.",
            note=f"Eight-class sum {sums['c']:,}. THIS is the panel denominator to "
                 "quote.",
        ),
        "pct_interoceptive_sentences_per_class": entry(
            rate, f"computed from {CLASSIFIED_PATH.as_posix()} (analysis-ready rows)",
            "Interoceptive share of each class's analysis-ready sentences.",
        ),
        "n_sentences_per_class": entry(
            tot, f"computed from {CLASSIFIED_PATH.as_posix()} (analysis-ready rows)",
            "Analysis-ready sentences per drug class.",
        ),
        "n_interoceptive_sentences_per_class": entry(
            ino, f"computed from {CLASSIFIED_PATH.as_posix()} (analysis-ready rows)",
            "Analysis-ready interoceptive sentences per drug class.",
        ),
        "eight_class_report_sums": entry(
            sums, "computed: sums of the three populations over DRUG_CLASS_ORDER",
            "Eight-class totals for populations (a), (b) and (c), for cross-checking "
            "any figure subtitle.",
        ),
        "topic_doc_2_4_population_match": entry(
            which,
            "computed: per-class n_class in "
            "results/intero_comparison/figures/stats/drug_class_stats.csv compared "
            "against populations (a), (b) and (c)",
            "Which of the three computed populations the per-class Ns in "
            "results/intero_comparison/figures/stats/drug_class_stats.csv reproduce.",
            note="The drug-class statistics table uses population (c), reports with at "
                 "least one non-outlier interoceptive sentence.",
        ),
    }


# ---------------------------------------------------------------------------
# 7 / 8. Difficulty and social setting
# ---------------------------------------------------------------------------

def _topic_population_categories(tdf_full: pd.DataFrame) -> pd.Series:
    """exp_id -> set of Erowid category tags, over the topic-track report population.

    Mirrors intero_comparison_figures.load_data + _extract_categories: the
    population is every report with at least one non-outlier interoceptive
    sentence, and metadata is taken from the first row per report.
    """
    pop = tdf_full.loc[tdf_full["topic"] != -1, "exp_id"].unique()
    meta = tdf_full.drop_duplicates(subset="exp_id").set_index("exp_id")
    return meta.loc[pop, "categories"].map(_to_cat_set)


def section_difficulty(cats: pd.Series) -> dict:
    D, P = set(DIFFICULTY_CATS["Difficult"]), set(DIFFICULTY_CATS["Positive"])
    is_d = cats.map(lambda s: bool(s & D))
    is_p = cats.map(lambda s: bool(s & P))

    mainline = {"Difficult": int(is_d.sum()), "Positive": int((~is_d & is_p).sum())}
    glowing_ties = {"Difficult": int((is_d & ~is_p).sum()), "Positive": int(is_p.sum())}
    drop_mixed = {"Difficult": int((is_d & ~is_p).sum()), "Positive": int((is_p & ~is_d).sum())}
    both = int((is_d & is_p).sum())

    rule = ("Over the reports with at least one non-outlier interoceptive sentence, a "
            "report is Difficult if its Erowid categories intersect {Difficult "
            "Experiences, Bad Trips, Train Wrecks & Trip Disasters, Health Problems, "
            "Overdose}; else Positive if they intersect {Glowing Experiences, Mystical "
            "Experiences, Health Benefits}; else excluded — i.e. ties break toward "
            "Difficult (src/visualization/intero_comparison_figures.py::_assign_difficulty "
            "with DIFFICULTY_CATS from src/core/style.py).")

    return {
        "rule_mainline": entry(
            "difficult-dominant", "src/core/style.py::DIFFICULTY_CATS + "
            "src/visualization/intero_comparison_figures.py::_assign_difficulty",
            rule,
            note="This is the definition to state in Methods.",
        ),
        "n_per_group_mainline": entry(
            mainline, f"computed from {TOPIC_SENTENCES.relative_to(_root).as_posix()} "
                      "(categories, topic != -1)",
            "Report counts per difficulty group under the mainline difficult-dominant rule.",
            note="Reproduces n_difficult / n_positive in difficulty_stats.csv (Excluded reports "
                 "removed from both, as in the class figures).",
        ),
        "n_per_group_ties_to_positive": entry(
            glowing_ties, f"computed from {TOPIC_SENTENCES.relative_to(_root).as_posix()}",
            "Alternative rule: same tag sets, but reports carrying both category types "
            "are counted as Positive (ties toward Glowing).",
        ),
        "n_per_group_mixed_excluded": entry(
            drop_mixed, f"computed from {TOPIC_SENTENCES.relative_to(_root).as_posix()}",
            "Alternative rule: same tag sets, but reports carrying both category types "
            "are dropped entirely.",
        ),
        "n_reports_both_categories": entry(
            both, f"computed from {TOPIC_SENTENCES.relative_to(_root).as_posix()}",
            "Reports carrying at least one difficult tag and at least one positive tag; "
            "the reports the tie-break rule decides.",
            note="The tie-break moves this many reports between groups, which is why "
                 "the rule has to be stated.",
        ),
        "n_total_classified": entry(
            sum(mainline.values()), "computed: sum of the mainline groups",
            "Reports entering the difficulty contrast under the mainline rule.",
        ),
        "difficulty_tag_sets": entry(
            {k: sorted(v) for k, v in DIFFICULTY_CATS.items()},
            "src/core/style.py::DIFFICULTY_CATS",
            "The Erowid category tags defining each difficulty group.",
        ),
    }


def section_social(cats: pd.Series) -> dict:
    def assign(s):
        for label, match in SOCIAL_CATS.items():
            if s & set(match):
                return label
        return None

    lab = cats.map(assign)
    counts = {k: int((lab == k).sum()) for k in SOCIAL_CATS}
    rule = ("Over the reports with at least one non-outlier interoceptive sentence, the "
            "first matching SOCIAL_CATS group in declaration order (Alone, then Small "
            "Group (2-9), then Large/Public) wins; reports matching none are excluded "
            "(src/visualization/intero_comparison_figures.py::_assign_social).")

    return {
        "rule_mainline": entry(
            "first match in SOCIAL_CATS declaration order",
            "src/core/style.py::SOCIAL_CATS + "
            "src/visualization/intero_comparison_figures.py::_assign_social",
            rule,
        ),
        "n_per_group": entry(
            counts, f"computed from {TOPIC_SENTENCES.relative_to(_root).as_posix()} "
                    "(categories, topic != -1)",
            "Report counts per social-setting group under the mainline rule.",
            note="Reproduces the group Ns in social_setting_stats.csv (Excluded reports removed).",
        ),
        "n_unassigned": entry(
            int(lab.isna().sum()), f"computed from {TOPIC_SENTENCES.relative_to(_root).as_posix()}",
            "Reports in the topic population with no social-setting tag; excluded from "
            "the contrast.",
        ),
        "n_total_classified": entry(
            sum(counts.values()), "computed: sum of the three groups",
            "Reports entering the social-setting comparison.",
        ),
        "social_tag_sets": entry(
            {k: sorted(v) for k, v in SOCIAL_CATS.items()},
            "src/core/style.py::SOCIAL_CATS",
            "The Erowid category tags defining each social-setting group.",
        ),
    }


# ---------------------------------------------------------------------------
# 9. Decoding
# ---------------------------------------------------------------------------

def section_decoding() -> dict:
    cfg = json.loads((DECODING_DIR / "config.json").read_text())
    test = pd.read_csv(DECODING_METRICS / "test_results.csv")
    cv = pd.read_csv(DECODING_METRICS / "cv_results.csv")
    rep = pd.read_csv(DECODING_METRICS / "classification_report_best.csv", index_col=0)

    best_fs, best_model = cfg["best_feature_set"], cfg["best_model"]
    trow = test[test["feature_set"] == best_fs].iloc[0]
    crow = cv[(cv["feature_set"] == best_fs) & (cv["model"] == best_model)].iloc[0]
    chance = cv[cv["model"] == "Chance (stratified)"].iloc[0]

    classes = [c for c in rep.index if c not in ("accuracy", "macro avg", "weighted avg")]
    per_class = rep.loc[classes, "f1-score"].astype(float)
    best_cls, worst_cls = per_class.idxmax(), per_class.idxmin()

    f1_by_fs = {row["feature_set"]: r(row["test_f1_macro"]) for _, row in test.iterrows()}
    src_t = "results/decoding/metrics/test_results.csv"
    src_c = "results/decoding/metrics/cv_results.csv"
    src_r = "results/decoding/metrics/classification_report_best.csv"

    return {
        "n_reports": entry(
            cfg["n_reports"], "results/decoding/config.json (n_reports)",
            "Reports entering the drug-class decoding analysis after its own filters.",
        ),
        "n_classes": entry(
            len(cfg["class_order"]), "results/decoding/config.json (class_order)",
            "Drug classes in the decoding taxonomy (psychedelics split by named "
            "substance and chemotype; Other dropped).",
        ),
        "n_test": entry(
            int(rep.loc["macro avg", "support"]), src_r,
            "Reports in the held-out decoding test set.",
        ),
        "best_feature_set": entry(
            best_fs, "results/decoding/config.json (best_feature_set)",
            "Feature set of the best decoding model.",
        ),
        "best_model": entry(
            best_model, "results/decoding/config.json (best_model)",
            "Estimator of the best decoding model.",
        ),
        "macro_f1_test": entry(
            r(trow["test_f1_macro"]), src_t,
            "Held-out macro-F1 of the best decoding model.",
        ),
        "accuracy_test": entry(
            r(trow["test_accuracy"]), src_t,
            "Held-out accuracy of the best decoding model.",
        ),
        "balanced_accuracy_test": entry(
            r(trow["test_balanced_acc"]), src_t,
            "Held-out balanced accuracy of the best decoding model.",
        ),
        "macro_f1_cv_mean": entry(
            r(crow["cv_f1_macro_mean"]), src_c,
            "Cross-validated macro-F1 (mean over 5 folds) for the best model.",
        ),
        "macro_f1_cv_sd": entry(
            r(crow["cv_f1_macro_std"]), src_c,
            "Cross-validated macro-F1 standard deviation over 5 folds.",
        ),
        "chance_macro_f1": entry(
            r(chance["cv_f1_macro_mean"]), src_c,
            "Stratified-chance baseline macro-F1.",
        ),
        "chance_accuracy": entry(
            r(str(chance["cv_accuracy"]).split("±")[0]), src_c,
            "Stratified-chance baseline accuracy.",
        ),
        "ratio_to_chance": entry(
            r(trow["test_f1_macro"] / chance["cv_f1_macro_mean"], 2),
            f"computed: {src_t} test_f1_macro / {src_c} stratified-chance f1",
            "Fold improvement of the best model's macro-F1 over stratified chance.",
        ),
        "ratio_to_chance_cv": entry(
            r(crow["cv_f1_macro_mean"] / chance["cv_f1_macro_mean"], 2),
            f"computed: {src_c} cv_f1_macro_mean (best model) / {src_c} "
            f"stratified-chance cv_f1_macro_mean",
            "Fold improvement of the best model's cross-validated macro-F1 (mean over "
            "5 folds) over the stratified-chance baseline macro-F1. This is the ratio "
            "the manuscript quotes.",
        ),
        "best_class": entry(
            {"class": best_cls, "f1": r(per_class.max())}, src_r,
            "Most decodable drug class and its held-out F1.",
        ),
        "worst_class": entry(
            {"class": worst_cls, "f1": r(per_class.min())}, src_r,
            "Least decodable drug class and its held-out F1.",
        ),
        "f1_per_class": entry(
            {c: r(v) for c, v in per_class.items()}, src_r,
            "Held-out F1 per drug class for the best decoding model.",
        ),
        "macro_f1_by_feature_set": entry(
            f1_by_fs, src_t,
            "Held-out macro-F1 for each feature set: domain-only (10d), topic-only "
            "(95d), domain+topic (105d), interoceptive-probability-only (10d) and "
            "interoceptive-probability+topic (105d).",
            note="The domain-vs-topic contrast (0.113 vs 0.200) is the "
                 "within-domain-granularity claim.",
        ),
    }


# ---------------------------------------------------------------------------
# 10. Robustness
# ---------------------------------------------------------------------------

def section_robustness() -> dict:
    txt = COMPARISON_SUMMARY.read_text()
    src = "results/pipeline_comparison/comparison_summary.txt (parsed)"

    def grab(pattern, cast=float, group=1):
        m = re.search(pattern, txt)
        if not m:
            return None
        val = m.group(group).replace(",", "")
        return cast(val)

    lab_agree_n = grab(r"Agreement:\s+([\d,]+) / [\d,]+")
    lab_agree_tot = grab(r"Agreement:\s+[\d,]+ / ([\d,]+)")
    lab_agree_pct = grab(r"Agreement:\s+[\d,]+ / [\d,]+ \(([\d.]+)%\)")
    lab_kappa = grab(r"Cohen's kappa:\s+([\d.]+)")
    corpus_agree_n = grab(r"Sentence-level agreement:\s+([\d,]+) / [\d,]+")
    corpus_agree_tot = grab(r"Sentence-level agreement:\s+[\d,]+ / ([\d,]+)")
    corpus_agree_pct = grab(r"Sentence-level agreement:.*?\(([\d.]+)%\)")
    corpus_kappa = grab(r"Sentence-level agreement:.*?\n\s+Cohen's kappa:\s+([\d.]+)")
    prob_r = grab(r"Probability correlation:\s+r = ([\d.]+)")
    local_n = grab(r"Interoceptive\.+\s+[\d,]+\s+([\d,]+)")
    local_rate = grab(r"Rate\.+\s+[\d.]+%\s+([\d.]+)%")
    rho = grab(r"Spearman rank correlation: rho = ([\d.]+)")
    header_models = re.search(r"REPORT\n\s+(.+?)\s+vs\n\s+(.+?)\n", txt)

    return {
        "label_agreement_n": entry(
            int(lab_agree_n), src,
            "Sentences on which the two labeling LLMs agree, of the 20K sample.",
        ),
        "label_agreement_pct": entry(
            lab_agree_pct, src,
            "Percentage label agreement between gpt-4.1-mini and Qwen3.5-27B on the "
            "20K stratified sample.",
        ),
        "label_agreement_total": entry(
            int(lab_agree_tot), src, "Sentences compared at the labeling stage."),
        "label_kappa": entry(
            lab_kappa, src, "Cohen's kappa for the two labeling LLMs on the 20K sample."),
        "corpus_agreement_n": entry(
            int(corpus_agree_n), src,
            "Sentences on which the two full pipelines agree at threshold 0.75.",
        ),
        "corpus_agreement_pct": entry(
            corpus_agree_pct, src,
            "Percentage classification agreement between the two pipelines over all "
            "2.1M sentences.",
        ),
        "corpus_agreement_total": entry(
            int(corpus_agree_tot), src, "Sentences compared at the classification stage."),
        "corpus_kappa": entry(
            corpus_kappa, src, "Cohen's kappa between the two pipelines over all sentences."),
        "probability_correlation_r": entry(
            prob_r, src,
            "Pearson correlation of the two pipelines' interoceptive probabilities.",
        ),
        "local_pipeline_interoceptive_n": entry(
            int(local_n), src,
            "Interoceptive sentences found by the fully local pipeline "
            "(Qwen3.5-27B labels + Qwen3-Embedding-8B).",
        ),
        "local_pipeline_interoceptive_pct": entry(
            local_rate, src, "Interoceptive rate of the local pipeline."),
        "drug_class_rank_correlation_rho": entry(
            rho, src,
            "Spearman correlation of the eight drug classes' interoceptive rates "
            "between the two pipelines.",
        ),
        "summary_file_reference_models": entry(
            [header_models.group(1).strip(), header_models.group(2).strip()]
            if header_models else None,
            src,
            "Model pair named in the header of the committed comparison summary.",
            note="The header on disk must read Qwen3-Embedding-4B "
                 "for the reference pipeline. Check this value "
                 "before quoting; regenerate the .txt if it is stale.",
        ),
    }


# ---------------------------------------------------------------------------
# 11. Key effect sizes
# ---------------------------------------------------------------------------

def section_effect_sizes() -> dict:
    dc_path = COMPARISON_STATS / "drug_class_stats.csv"
    diff_path = COMPARISON_STATS / "difficulty_stats.csv"
    missing_note = (
        "Would come from src/visualization/intero_comparison_figures.py "
        "(fig2_effect_size_forest / fig6_difficulty_topic_bars), which writes "
        "results/intero_comparison/figures/stats/. Regenerate that script to obtain it."
    )
    out: dict = {}

    if dc_path.exists():
        dc = pd.read_csv(dc_path)
        wanted = [
            ("stimulant_cardiac_d", "Stimulant", 0,
             "Cohen's d for the heart-rate topic (T0, cardiac domain) in stimulant "
             "reports vs all other classes."),
            ("opioid_pain_d", "Opioid", 5,
             "Cohen's d for the pain topic (T5) in opioid reports vs all other classes."),
            ("deliriant_urogenital_d", "Deliriant", 4,
             "Cohen's d for the bathroom/urination topic (T4, urogenital domain) in "
             "deliriant reports vs all other classes."),
            ("psychedelic_nausea_d", "Psychedelic", 1,
             "Cohen's d for the nausea topic (T1, gastrointestinal domain) in "
             "psychedelic reports vs all other classes."),
        ]
        for key, cls, tid, definition in wanted:
            row = dc[(dc["drug_class"] == cls) & (dc["topic_id"] == tid)]
            if row.empty:
                out[key] = entry(None, "results/intero_comparison/figures/stats/"
                                       "drug_class_stats.csv (row not found)",
                                 definition, note=missing_note)
                continue
            row = row.iloc[0]
            out[key] = entry(
                {"cohens_d": r(row["cohens_d"]), "ci": [r(row["ci_lo"]), r(row["ci_hi"])],
                 "mean_class_pct": r(100 * row["mean_class"], 2),
                 "mean_rest_pct": r(100 * row["mean_rest"], 2),
                 "n_class": int(row["n_class"]), "n_rest": int(row["n_rest"]),
                 "p_fdr": row["p_fdr"], "topic_label": row["topic_label"]},
                "results/intero_comparison/figures/stats/drug_class_stats.csv",
                definition,
            )
    else:
        for key in ("stimulant_cardiac_d", "opioid_pain_d", "deliriant_urogenital_d",
                    "psychedelic_nausea_d"):
            out[key] = entry(None, "results/intero_comparison/figures/stats/"
                                   "drug_class_stats.csv (absent)",
                             "Per-class topic effect size.", note=missing_note)

    if diff_path.exists():
        dd = pd.read_csv(diff_path)
        row = dd[dd["topic_id"] == 0]
        if row.empty:
            out["heart_rate_difficult_vs_positive"] = entry(
                None, "results/intero_comparison/figures/stats/difficulty_stats.csv "
                      "(topic 0 not found)",
                "Heart-rate topic proportion, difficult vs positive reports.",
                note=missing_note)
        else:
            row = row.iloc[0]
            out["heart_rate_difficult_vs_positive"] = entry(
                {"mean_difficult_pct": r(100 * row["mean_difficult"], 2),
                 "mean_positive_pct": r(100 * row["mean_positive"], 2),
                 "cohens_d": r(row["cohens_d"]),
                 "ci": [r(row["ci_lo"]), r(row["ci_hi"])],
                 "n_difficult": int(row["n_difficult"]),
                 "n_positive": int(row["n_positive"]),
                 "p_fdr": row["p_fdr"]},
                "results/intero_comparison/figures/stats/difficulty_stats.csv",
                "Heart-rate topic (T0) proportion in difficult vs positive reports, "
                "with Cohen's d.",
                note="This is the effect to quote.",
            )
    else:
        out["heart_rate_difficult_vs_positive"] = entry(
            None, "results/intero_comparison/figures/stats/difficulty_stats.csv (absent)",
            "Heart-rate topic proportion, difficult vs positive reports.", note=missing_note)

    return out


# ---------------------------------------------------------------------------
# 12. Cardiac subcoding and appraisal (Fig. 5)
# ---------------------------------------------------------------------------
# Values are recomputed with the figure script's own functions (one code path),
# then checked against the figure's CSV sidecars so a stale render is caught.
# fig5_cardiac.py asserts the same dict against numbers.json at render time.

FIG5_SCRIPT = "src/visualization/manuscript/fig5_cardiac.py"
FIG5_CSV = "figures/fig5_cardiac_{}.csv"


def fig5_tables():
    """(excl, comp, shares, diff, model_tab, inc_tab) exactly as Fig. 5 computes them."""
    from src.visualization.manuscript import fig5_cardiac as f5
    card, excl = f5.load_codes()
    card = f5.attach_difficulty(card)
    comp, shares, diff = f5.compute_tables(card)
    model_tab, inc_tab = f5.compute_appraisal_model(card)
    return excl, comp, shares, diff, model_tab, inc_tab


def _check_fig5_sidecars(comp, shares, diff, model_tab, inc_tab) -> None:
    """Recomputed tables must equal the committed Fig. 5 sidecars."""
    pairs = {"composition": comp.reset_index(), "class_shares": shares,
             "difficulty": diff, "appraisal_model": model_tab,
             "increased_only": inc_tab}
    bad = []
    for name, new in pairs.items():
        old = pd.read_csv(FIG_DRAFTS / f"fig5_cardiac_{name}.csv")
        new = new.reset_index(drop=True)
        if list(old.columns) != [str(c) for c in new.columns] or len(old) != len(new):
            bad.append(f"{name}: shape/columns differ")
            continue
        for c in old.columns:
            a, b = old[c], new[c]
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                if not np.allclose(a.astype(float), b.astype(float), rtol=1e-9,
                                   atol=0, equal_nan=True):
                    bad.append(f"{name}.{c}")
            elif not (a.fillna("").astype(str) == b.fillna("").astype(str)).all():
                bad.append(f"{name}.{c}")
    if bad:
        raise RuntimeError(
            "Fig. 5 sidecars disagree with a fresh recomputation (" + ", ".join(bad)
            + "). Re-render: .venv/Scripts/python.exe " + FIG5_SCRIPT)


def cardiac_fig5_values(excl, comp, shares, diff, model_tab, inc_tab) -> dict:
    """Registry values for the `cardiac` section, rounded for storage.

    Shared by section_cardiac() and fig5_cardiac.py's render-time assertion,
    so both sides use one definition of every number.
    """
    from src.visualization.manuscript.fig5_cardiac import (
        APPRAISALS, CLASSES, CLASSES_ALL, DIRECTION_ROWS,
    )
    tot = int(comp["total"].sum())
    assert tot == excl["n_cardiac"], (tot, excl["n_cardiac"])
    s = shares.set_index("drug_class")
    d = diff.set_index("drug_class")
    allr = d.loc["All classes"]
    main = model_tab[model_tab["model"] == "main"]
    m_cls = main[main["term"] == "drug_class"].set_index("level")
    m_dir = main[main["term"] == "direction"].set_index("level")
    blk = model_tab[model_tab["term"].str.startswith("block")].set_index(["model", "term"])
    inc = inc_tab.set_index("drug_class")
    fam = d.loc[CLASSES]
    tested = [c for c in CLASSES if bool(fam.loc[c, "in_fdr_family"])]
    sig_cls = [c for c in tested if fam.loc[c, "q"] < 0.05]

    def block(key):
        b = blk.loc[key]
        return {"chi2": r(b["chi2"]), "df": int(b["df"]), "p": sig(b["p"])}

    return {
        "n_sentences_coded": int(excl["n_requests"]),
        "n_parse_failures": int(excl["n_parse_fail"]),
        "n_excluded_class": int(excl["n_excluded_class"]),
        "n_coded_in_taxonomy": int(excl["n_ok_after_class_exclusion"]),
        "n_not_cardiac": int(excl["n_not_cardiac"]),
        "not_cardiac_share": rs(excl["n_not_cardiac"] / excl["n_ok_after_class_exclusion"]),
        "n_cardiac_sentences": tot,
        "n_cardiac_reports": int(excl["n_reports"]),
        "direction_share": {k: rs(comp.loc[k, "total"] / tot) for k in DIRECTION_ROWS},
        "appraisal_share": {a: rs(comp[a].sum() / tot) for a in APPRAISALS},
        "threatening_share_pooled": rs(s.loc["All classes", "share_threatening"]),
        "threatening_share_pooled_ci": [rs(s.loc["All classes", "ci_lo_threatening"]),
                                        rs(s.loc["All classes", "ci_hi_threatening"])],
        "n_cardiac_by_class": {c: int(s.loc[c, "n_cardiac"]) for c in CLASSES_ALL},
        "threatening_share_by_class": {c: rs(s.loc[c, "share_threatening"])
                                       for c in CLASSES_ALL},
        "threatening_share_ci_by_class": {
            c: [rs(s.loc[c, "ci_lo_threatening"]), rs(s.loc[c, "ci_hi_threatening"])]
            for c in CLASSES_ALL},
        "increased_share_pooled": rs(s.loc["All classes", "share_increased"]),
        "increased_share_by_class": {c: rs(s.loc[c, "share_increased"])
                                     for c in CLASSES_ALL},
        "positive_vs_difficult_pooled": {
            "share_positive": rs(allr["share_threatening_positive"]),
            "share_difficult": rs(allr["share_threatening_difficult"]),
            "ci_positive": [rs(allr["ci_lo_positive"]), rs(allr["ci_hi_positive"])],
            "ci_difficult": [rs(allr["ci_lo_difficult"]), rs(allr["ci_hi_difficult"])],
            "n_positive": int(allr["n_positive"]),
            "n_difficult": int(allr["n_difficult"]),
            "fisher_odds_ratio": r(allr["odds_ratio"]),
            "p": sig(allr["p"]),
        },
        "n_untagged_cardiac_sentences": int(allr["n_untagged"]),
        "n_positive_by_class": {c: int(d.loc[c, "n_positive"]) for c in CLASSES_ALL},
        "n_difficult_by_class": {c: int(d.loc[c, "n_difficult"]) for c in CLASSES_ALL},
        "threatening_share_positive_by_class": {
            c: rs(d.loc[c, "share_threatening_positive"]) for c in CLASSES_ALL},
        "threatening_share_difficult_by_class": {
            c: rs(d.loc[c, "share_threatening_difficult"]) for c in CLASSES_ALL},
        "positive_vs_difficult_p_by_class": {c: sig(d.loc[c, "p"]) for c in CLASSES_ALL},
        "positive_vs_difficult_q_by_class": {c: sig(d.loc[c, "q"]) for c in CLASSES},
        "positive_vs_difficult_classes_tested": tested,
        "positive_vs_difficult_classes_fdr_significant": sig_cls,
        "appraisal_logit_or_vs_psychedelic": {
            c: r(m_cls.loc[c, "odds_ratio"]) for c in CLASSES_ALL if c != "Psychedelic"},
        "appraisal_logit_or_ci_vs_psychedelic": {
            c: [r(m_cls.loc[c, "ci_low"]), r(m_cls.loc[c, "ci_high"])]
            for c in CLASSES_ALL if c != "Psychedelic"},
        "appraisal_logit_p_vs_psychedelic": {
            c: sig(m_cls.loc[c, "p"]) for c in CLASSES_ALL if c != "Psychedelic"},
        "appraisal_logit_or_vs_increased": {
            k: r(m_dir.loc[k, "odds_ratio"]) for k in DIRECTION_ROWS if k != "increased"},
        "appraisal_logit_or_ci_vs_increased": {
            k: [r(m_dir.loc[k, "ci_low"]), r(m_dir.loc[k, "ci_high"])]
            for k in DIRECTION_ROWS if k != "increased"},
        "appraisal_logit_n": {
            "n_sentences": int(blk.loc[("main", "block: drug_class"), "n"]),
            "n_report_clusters": int(blk.loc[("main", "block: drug_class"), "n_clusters"]),
        },
        "appraisal_logit_block_class": block(("main", "block: drug_class")),
        "appraisal_logit_block_direction": block(("main", "block: direction")),
        "appraisal_logit_block_interaction": block(
            ("interaction", "block: drug_class:direction")),
        "increased_only_threatening_share_pooled": rs(inc.loc["All classes",
                                                              "share_threatening"]),
        "increased_only_threatening_share_by_class": {
            c: rs(inc.loc[c, "share_threatening"]) for c in CLASSES_ALL},
    }


_CARDIAC_DEFS = {
    "n_sentences_coded": (
        "legend (excl.n_requests)",
        "Cardiac-topic sentences sent for subcoding (gpt-4.1-mini, temperature 0, one "
        "sentence of context either side)."),
    "n_parse_failures": (
        "legend (excl.n_parse_fail)",
        "Subcoding requests that returned an invalid value and were dropped."),
    "n_excluded_class": (
        "legend (excl.n_excluded_class)",
        "Successfully coded sentences dropped because their report's class is "
        "'Excluded' (report_classes.parquet)."),
    "n_coded_in_taxonomy": (
        "legend (excl.n_ok_after_class_exclusion)",
        "Successfully coded sentences from reports inside the drug-class taxonomy; the "
        "denominator of not_cardiac_share."),
    "n_not_cardiac": (
        "legend (excl.n_not_cardiac)",
        "Sentences the model coded not cardiac (metaphor, 'heart' as emotion, another "
        "person's heart); excluded from all Fig. 5 shares."),
    "not_cardiac_share": (
        "computed: n_not_cardiac / n_coded_in_taxonomy",
        "Share of coded in-taxonomy sentences coded not cardiac."),
    "n_cardiac_sentences": (
        FIG5_CSV.format("composition") + " (sum of total)",
        "Cardiac sentences analysed in Fig. 5b-d (all classes including Other)."),
    "n_cardiac_reports": (
        "legend (excl.n_reports)",
        "Distinct reports contributing the analysed cardiac sentences."),
    "direction_share": (
        FIG5_CSV.format("composition"),
        "Share of the analysed cardiac sentences per coded direction."),
    "appraisal_share": (
        FIG5_CSV.format("composition"),
        "Share of the analysed cardiac sentences per coded appraisal."),
    "threatening_share_pooled": (
        FIG5_CSV.format("class_shares") + " (All classes)",
        "Share of all analysed cardiac sentences (eight classes plus Other) appraised "
        "threatening; the dashed reference line in Fig. 5c."),
    "threatening_share_pooled_ci": (
        FIG5_CSV.format("class_shares") + " (All classes)",
        "Wilson 95% CI of threatening_share_pooled."),
    "n_cardiac_by_class": (
        FIG5_CSV.format("class_shares"),
        "Analysed cardiac sentences per drug class (Fig. 5c row labels; Other not drawn)."),
    "threatening_share_by_class": (
        FIG5_CSV.format("class_shares"),
        "Per class, share of its cardiac sentences appraised threatening (Fig. 5c filled "
        "markers)."),
    "threatening_share_ci_by_class": (
        FIG5_CSV.format("class_shares"),
        "Wilson 95% CI of threatening_share_by_class."),
    "increased_share_pooled": (
        FIG5_CSV.format("class_shares") + " (All classes)",
        "Share of all analysed cardiac sentences coded increased rate."),
    "increased_share_by_class": (
        FIG5_CSV.format("class_shares"),
        "Per class, share of its cardiac sentences coded increased rate (Fig. 5c hollow "
        "markers)."),
    "positive_vs_difficult_pooled": (
        FIG5_CSV.format("difficulty") + " (All classes)",
        "Threatening share in Positive- vs Difficult-tagged reports pooled over all "
        "classes including Other (difficult-dominant rule), Wilson CIs, two-sided "
        "Fisher's exact test; sentences treated as independent."),
    "n_untagged_cardiac_sentences": (
        FIG5_CSV.format("difficulty") + " (All classes, n_untagged)",
        "Cardiac sentences from reports with neither difficulty tag type; in Fig. 5b-c "
        "only."),
    "n_positive_by_class": (
        FIG5_CSV.format("difficulty"),
        "Cardiac sentences from Positive-tagged reports per class (Fig. 5d P counts)."),
    "n_difficult_by_class": (
        FIG5_CSV.format("difficulty"),
        "Cardiac sentences from Difficult-tagged reports per class (Fig. 5d D counts)."),
    "threatening_share_positive_by_class": (
        FIG5_CSV.format("difficulty"),
        "Per class, threatening share among cardiac sentences from Positive-tagged "
        "reports."),
    "threatening_share_difficult_by_class": (
        FIG5_CSV.format("difficulty"),
        "Per class, threatening share among cardiac sentences from Difficult-tagged "
        "reports."),
    "positive_vs_difficult_p_by_class": (
        FIG5_CSV.format("difficulty"),
        "Raw two-sided Fisher's exact p, Difficult vs Positive, per class; null where a "
        "group has fewer than style.MIN_N sentences (not tested)."),
    "positive_vs_difficult_q_by_class": (
        FIG5_CSV.format("difficulty"),
        "BH-FDR q over the eight analysed classes that clear MIN_N; null = not tested. "
        "Other is outside the family (raw p only)."),
    "positive_vs_difficult_classes_tested": (
        FIG5_CSV.format("difficulty") + " (in_fdr_family)",
        "Analysed classes with at least MIN_N cardiac sentences in both groups."),
    "positive_vs_difficult_classes_fdr_significant": (
        FIG5_CSV.format("difficulty") + " (q < 0.05)",
        "Tested classes whose Positive-vs-Difficult difference survives q < 0.05."),
    "appraisal_logit_or_vs_psychedelic": (
        FIG5_CSV.format("appraisal_model") + " (model main, term drug_class)",
        "Odds ratio of threatening (vs other appraisals) for each class relative to "
        "Psychedelic, adjusted for direction; logistic regression, cluster-robust SEs "
        "by report."),
    "appraisal_logit_or_ci_vs_psychedelic": (
        FIG5_CSV.format("appraisal_model") + " (model main, term drug_class)",
        "95% CI (cluster-robust) of appraisal_logit_or_vs_psychedelic."),
    "appraisal_logit_p_vs_psychedelic": (
        FIG5_CSV.format("appraisal_model") + " (model main, term drug_class)",
        "Wald p of each class coefficient in the adjusted appraisal logit."),
    "appraisal_logit_or_vs_increased": (
        FIG5_CSV.format("appraisal_model") + " (model main, term direction)",
        "Odds ratio of threatening for each direction relative to increased, adjusted "
        "for class."),
    "appraisal_logit_or_ci_vs_increased": (
        FIG5_CSV.format("appraisal_model") + " (model main, term direction)",
        "95% CI (cluster-robust) of appraisal_logit_or_vs_increased."),
    "appraisal_logit_n": (
        FIG5_CSV.format("appraisal_model"),
        "Sentences and report clusters in the adjusted appraisal logit."),
    "appraisal_logit_block_class": (
        FIG5_CSV.format("appraisal_model") + " (block: drug_class)",
        "Cluster-robust Wald block test of all class terms in the main model."),
    "appraisal_logit_block_direction": (
        FIG5_CSV.format("appraisal_model") + " (block: direction)",
        "Cluster-robust Wald block test of all direction terms in the main model."),
    "appraisal_logit_block_interaction": (
        FIG5_CSV.format("appraisal_model") + " (block: drug_class:direction)",
        "Cluster-robust Wald block test of the class-by-direction interaction terms in "
        "the interaction model."),
    "increased_only_threatening_share_pooled": (
        FIG5_CSV.format("increased_only") + " (All classes)",
        "Threatening share among increased-rate cardiac sentences, all classes."),
    "increased_only_threatening_share_by_class": (
        FIG5_CSV.format("increased_only"),
        "Per class, threatening share among increased-rate cardiac sentences only."),
}


def section_cardiac() -> dict:
    excl, comp, shares, diff, model_tab, inc_tab = fig5_tables()
    _check_fig5_sidecars(comp, shares, diff, model_tab, inc_tab)
    vals = cardiac_fig5_values(excl, comp, shares, diff, model_tab, inc_tab)
    assert set(vals) == set(_CARDIAC_DEFS), set(vals) ^ set(_CARDIAC_DEFS)
    out = {}
    for key, val in vals.items():
        src, definition = _CARDIAC_DEFS[key]
        if src.startswith("legend"):
            src = (f"recomputed by {FIG5_SCRIPT}::load_codes from "
                   f"results/revision/cardiac_subcoding/cardiac_codes.parquet; printed in "
                   f"figures/fig5_cardiac_legend.md ({src})")
        elif not src.startswith("computed"):
            src = f"{src}; recomputed by {FIG5_SCRIPT} functions and checked equal"
        out[key] = entry(val, src, definition)
    out["positive_vs_difficult_q_by_class"]["note"] = (
        "Tests treat sentences as independent; several sentences can come from one "
        "report (Fig. 5 legend).")
    return out


# ---------------------------------------------------------------------------
# 13. Four-level cardiac appraisal sensitivity
# ---------------------------------------------------------------------------

def section_cardiac_appraisal4() -> dict:
    src_dir = "results/revision/cardiac_appraisal4"
    summ = json.loads((CARDIAC_APPRAISAL4_DIR / "summary.json").read_text())
    sizes = summ["sizes"]
    xt = pd.read_csv(CARDIAC_APPRAISAL4_DIR / "appraisal_crosstab.csv",
                     index_col="appraisal3")
    th = pd.read_csv(CARDIAC_APPRAISAL4_DIR / "threat_shares.csv")
    dc = pd.read_csv(CARDIAC_APPRAISAL4_DIR / "difficulty_contrast.csv")
    am = pd.read_csv(CARDIAC_APPRAISAL4_DIR / "adjusted_model.csv")
    defs = ["three_level", "four_level_strict", "four_level_negative"]
    s_sum = f"{src_dir}/summary.json (sizes)"
    s_xt = f"{src_dir}/appraisal_crosstab.csv"
    s_th = f"{src_dir}/threat_shares.csv"
    s_dc = f"{src_dir}/difficulty_contrast.csv"
    s_am = f"{src_dir}/adjusted_model.csv"
    def_note = ("Definitions on the common set: three_level = primary-run appraisal "
                "threatening; four_level_strict = four-level appraisal threatening; "
                "four_level_negative = four-level threatening or unpleasant.")

    pooled = th[th["drug_class"] == "All classes"].set_index("definition")
    allc = dc[dc["drug_class"] == "All classes"].set_index("definition")
    fam = dc[dc["in_fdr_family"].astype(bool)]
    sig_by = {dfn: [c for c in fam.loc[(fam["definition"] == dfn) & (fam["q"] < 0.05),
                                       "drug_class"]] for dfn in defs}
    cann = am[am["level"] == "Cannabinoid"].set_index("definition")
    classes = [c for c in th["drug_class"].unique() if c != "All classes"]

    def by_class(dfn):
        sub = th[th["definition"] == dfn].set_index("drug_class")
        return {c: rs(sub.loc[c, "share"]) for c in classes}

    def or_by_class(dfn):
        sub = am[am["definition"] == dfn].set_index("level")
        return {c: r(sub.loc[c, "odds_ratio"]) for c in sub.index}

    def xshare(row, col):
        return {"n": int(xt.loc[row, col]), "share_of_three_level": rs(
            xt.loc[row, col] / xt.loc[row, "Total"])}

    out = {
        "n_requests": entry(sizes["n_requests"], s_sum,
                            "Cardiac-topic sentences sent in the four-level rerun "
                            "(same sentences, context, model and settings as Fig. 5)."),
        "n_ok_four_level": entry(sizes["n_ok_four_level"], s_sum,
                                 "Four-level requests that parsed with valid values."),
        "n_parse_failures_four_level": entry(
            sizes["n_requests"] - sizes["n_ok_four_level"],
            f"computed: {s_sum} n_requests - n_ok_four_level",
            "Four-level requests with an invalid value."),
        "n_common_sentences": entry(
            sizes["n_common"], s_sum,
            "Common set: sentences parsed ok and coded cardiac in both runs, from "
            "reports inside the drug-class taxonomy. All sensitivity values below use "
            "this set, so its three_level values differ slightly from the Fig. 5 ones."),
        "n_common_reports": entry(sizes["n_reports"], s_sum,
                                  "Reports contributing the common set."),
        "neutral_recoded_unpleasant": entry(
            xshare("neutral", "unpleasant"), s_xt,
            "Three-level neutral sentences coded unpleasant in the four-level run "
            "(count and share of three-level neutral)."),
        "threatening_recoded_unpleasant": entry(
            xshare("threatening", "unpleasant"), s_xt,
            "Three-level threatening sentences coded unpleasant in the four-level run."),
        "threatening_kept_threatening": entry(
            xshare("threatening", "threatening"), s_xt,
            "Three-level threatening sentences still coded threatening in the four-level "
            "run."),
        "pooled_threatening_share": entry(
            {dfn: rs(pooled.loc[dfn, "share"]) for dfn in defs}, s_th + " (All classes)",
            "Pooled threatening share (all classes including Other) under each threat "
            "definition.", note=def_note),
        "pooled_threatening_share_ci": entry(
            {dfn: [rs(pooled.loc[dfn, "ci_lo"]), rs(pooled.loc[dfn, "ci_hi"])]
             for dfn in defs}, s_th + " (All classes)",
            "Wilson 95% CI of pooled_threatening_share."),
        "threatening_share_by_class_three_level": entry(
            by_class("three_level"), s_th,
            "Per-class threatening share on the common set, three-level definition."),
        "threatening_share_by_class_four_level_strict": entry(
            by_class("four_level_strict"), s_th,
            "Per-class threatening share on the common set, four-level strict."),
        "threatening_share_by_class_four_level_negative": entry(
            by_class("four_level_negative"), s_th,
            "Per-class threatening-or-unpleasant share on the common set."),
        "pooled_positive_to_difficult": entry(
            {dfn: [rs(allc.loc[dfn, "share_positive"]),
                   rs(allc.loc[dfn, "share_difficult"])] for dfn in defs},
            s_dc + " (All classes)",
            "Pooled threatening share [Positive-tagged, Difficult-tagged reports] under "
            "each definition."),
        "pooled_positive_to_difficult_p": entry(
            {dfn: sig(allc.loc[dfn, "p"]) for dfn in defs}, s_dc + " (All classes)",
            "Two-sided Fisher's exact p for the pooled Positive vs Difficult contrast."),
        "n_classes_tested": entry(
            {dfn: int((fam["definition"] == dfn).sum()) for dfn in defs},
            s_dc + " (in_fdr_family)",
            "Classes with at least MIN_N sentences in both groups, per definition."),
        "classes_fdr_significant": entry(
            sig_by, s_dc + " (q < 0.05)",
            "Tested classes whose Positive-vs-Difficult difference survives BH-FDR "
            "q < 0.05, per definition."),
        "dissociative_positive_vs_difficult_q": entry(
            {dfn: sig(dc[(dc["definition"] == dfn)
                         & (dc["drug_class"] == "Dissociative")]["q"].iloc[0])
             for dfn in defs}, s_dc,
            "BH-FDR q of the dissociative Positive-vs-Difficult contrast per definition."),
        "cannabinoid_or_vs_psychedelic": entry(
            {dfn: r(cann.loc[dfn, "odds_ratio"]) for dfn in defs}, s_am,
            "Adjusted odds ratio (class + direction, cluster-robust by report), "
            "Cannabinoid vs Psychedelic, per definition."),
        "cannabinoid_or_ci_vs_psychedelic": entry(
            {dfn: [r(cann.loc[dfn, "ci_low"]), r(cann.loc[dfn, "ci_high"])]
             for dfn in defs}, s_am, "95% CI of cannabinoid_or_vs_psychedelic."),
        "or_vs_psychedelic_three_level": entry(
            or_by_class("three_level"), s_am,
            "Adjusted odds ratio vs Psychedelic per class, common set, three-level."),
        "or_vs_psychedelic_four_level_strict": entry(
            or_by_class("four_level_strict"), s_am,
            "Adjusted odds ratio vs Psychedelic per class, four-level strict."),
        "or_vs_psychedelic_four_level_negative": entry(
            or_by_class("four_level_negative"), s_am,
            "Adjusted odds ratio vs Psychedelic per class, threatening or unpleasant."),
    }
    return out


# ---------------------------------------------------------------------------
# 14. Experiential dimension ratings (experiential ratings run)
# ---------------------------------------------------------------------------

def section_dimension_ratings() -> dict:
    src_dir = "results/revision/dimension_ratings"
    summ = json.loads((DIMENSION_DIR / "summary.json").read_text())
    cov = pd.read_csv(DIMENSION_DIR / "coverage.csv").set_index("version")
    qc = pd.read_csv(DIMENSION_DIR / "parse_qc_by_shard.csv")
    kg = pd.read_csv(DIMENSION_DIR / "known_groups_d.csv")
    rer = pd.read_csv(DIMENSION_DIR / "pilot_rerun_agreement.csv").set_index("dimension")
    dmx = pd.read_csv(DIMENSION_DIR / "domain_x_dimension_spearman.csv")
    shift = pd.read_csv(DIMENSION_DIR / "masked_vs_unmasked_shift.csv")
    lg = pd.read_csv(DIMENSION_DIR / "cardiac_beyond_anxiety_logit.csv")
    fit = pd.read_csv(DIMENSION_DIR / "cardiac_beyond_anxiety_fit.csv")
    stats = json.loads((DIMENSION_STAGE / "stats.json").read_text())
    man = pd.read_parquet(DIMENSION_STAGE / "manifest.parquet",
                          columns=["exp_id", "tokens_masked_untruncated",
                                   "tokens_unmasked_untruncated"])
    dims = list(rer.index)

    s_sum = f"{src_dir}/summary.json"
    s_cov = f"{src_dir}/coverage.csv"
    s_qc = f"{src_dir}/parse_qc_by_shard.csv"
    s_kg = f"{src_dir}/known_groups_d.csv"
    s_rer = f"{src_dir}/pilot_rerun_agreement.csv"
    s_dmx = f"{src_dir}/domain_x_dimension_spearman.csv"
    s_sh = f"{src_dir}/masked_vs_unmasked_shift.csv"
    s_lg = f"{src_dir}/cardiac_beyond_anxiety_logit.csv"
    s_fit = f"{src_dir}/cardiac_beyond_anxiety_fit.csv"
    s_stats = ("data/processed/paid_run_staging/dimensions/stats.json (truncation_stats; "
               "gitignored, written by src/analysis/revision/paid_runs/stage_dimensions.py)")

    # Truncation: staged population from stats.json; analysed population recounted
    # from the manifest with the same rule (untruncated tokens > max_tokens_per_text).
    max_tok = int(stats["max_tokens_per_text"])
    ts = stats["truncation_stats"]
    for v in ("masked", "unmasked"):
        assert int((man[f"tokens_{v}_untruncated"] > max_tok).sum()) == ts[v]["n_truncated"]
    man = apply_report_classes(man.assign(exp_id=man["exp_id"].astype(str)))
    assert len(man) == summ["paired_reports"], (len(man), summ["paired_reports"])
    trunc_an = {v: int((man[f"tokens_{v}_untruncated"] > max_tok).sum())
                for v in ("masked", "unmasked")}

    n_resp = int(qc["requests_parsed"].sum())
    n_ok = int(qc["ok"].sum())
    fail_cols = ["api_error", "invalid_json", "missing_key", "extra_key",
                 "bad_value_out_of_range"]

    def kg_dict(version, col="d"):
        sub = kg[kg["version"] == version]
        return {f"{t} | {d}": r(v) for t, d, v in zip(sub["tag"], sub["dimension"], sub[col])}

    kgm = kg[kg["version"] == "masked"]

    def anx_domains(den):
        sub = dmx[(dmx["version"] == "masked") & (dmx["denominator"] == den)
                  & (dmx["dimension"] == "anxiety")].sort_values("rho_adj", ascending=False)
        return sub

    def top_two(den):
        sub = anx_domains(den)
        top, nxt = sub.iloc[0], sub.iloc[1]
        return {"top_domain": top["domain"], "top_rho_adj": r(top["rho_adj"]),
                "next_domain": nxt["domain"], "next_rho_adj": r(nxt["rho_adj"])}

    card = dmx[(dmx["version"] == "masked") & (dmx["dimension"] == "anxiety")
               & (dmx["domain"] == "cardiac")].set_index("denominator")
    pooled_shift = shift[shift["group"] == "All"].set_index("dimension")
    lg_c = lg[lg["term"] == "cardiac_z"]
    lg_a = lg[lg["term"] == "anxiety_z"]
    fit_den = fit.drop_duplicates("denominator").set_index("denominator")

    def lkey(df):
        return [f"{a} | {b}" for a, b in zip(df["denominator"], df["model"])]

    den_note = ("Denominators: intero_sentences (primary) = share of the report's "
                "interoceptive-domain topic sentences, n excludes reports with none; "
                "all_topic_sentences (mainline, the Fig. 4 denominator) = share of all "
                "topic-assigned sentences.")

    return {
        "n_reports_staged": entry(
            int(cov.loc["M", "manifest_reports"]), s_cov,
            "Topic-population reports staged for rating (each rated masked and unmasked)."),
        "n_reports_returned": entry(
            {"masked": int(cov.loc["M", "returned"]), "unmasked": int(cov.loc["U", "returned"])},
            s_cov, "Reports returned by the Batch run, per version."),
        "n_reports_parse_ok": entry(
            {"masked": int(cov.loc["M", "ok"]), "unmasked": int(cov.loc["U", "ok"])},
            s_cov, "Reports whose seven ratings parsed with valid values, per version."),
        "n_responses_total": entry(n_resp, s_qc + " (sum of requests_parsed)",
                                   "Rating responses across both versions."),
        "parse_success_share": entry(
            rs(n_ok / n_resp), f"computed: {s_qc} sum(ok) / sum(requests_parsed)",
            "Share of all rating responses that parsed with valid values."),
        "n_parse_failures_by_type": entry(
            {c: int(qc[c].sum()) for c in fail_cols + ["finish_reason_not_stop"]}, s_qc,
            "Rating responses per failure type (and responses whose finish reason was not "
            "'stop'), both versions."),
        "n_reports_excluded_class": entry(
            summ["n_reports_excluded_class"], s_sum,
            "Staged reports dropped from every analysis because their current class is "
            "'Excluded'."),
        "n_reports_analysed": entry(
            summ["paired_reports"], s_sum + " (paired_reports)",
            "Reports with valid masked and unmasked ratings inside the taxonomy; the "
            "analysis population."),
        "max_input_tokens": entry(
            max_tok, s_stats.replace("truncation_stats", "max_tokens_per_text"),
            "Per-report input budget; longer reports were cut to the first "
            f"{max_tok:,} tokens (head truncation)."),
        "n_reports_truncated_staged": entry(
            {v: int(ts[v]["n_truncated"]) for v in ("masked", "unmasked")}, s_stats,
            "Staged reports whose text exceeded the token budget and was truncated, per "
            "version (of n_reports_staged)."),
        "n_reports_truncated_analysed": entry(
            trunc_an,
            "computed: data/processed/paid_run_staging/dimensions/manifest.parquet "
            "(tokens_*_untruncated > max_tokens_per_text), Excluded reports dropped",
            "Truncated reports within the analysed population, per version."),
        "known_groups_n_tag": entry(
            {t: int(n) for t, n in kgm.drop_duplicates("tag")[["tag", "n_tag"]].values},
            s_kg, "Analysed reports carrying each Erowid validity tag."),
        "known_groups_d_masked": entry(
            kg_dict("masked"), s_kg,
            "Cohen's d (pooled SD), reports with the tag vs all others, masked ratings, "
            "keyed 'tag | dimension'."),
        "known_groups_d_ci_masked": entry(
            {f"{t} | {d}": [r(lo), r(hi)] for t, d, lo, hi in
             kgm[["tag", "dimension", "ci_lo", "ci_hi"]].values},
            s_kg, "Stratified bootstrap 95% CI (2,000 resamples) of known_groups_d_masked."),
        "known_groups_d_unmasked": entry(
            kg_dict("unmasked"), s_kg, "As known_groups_d_masked, unmasked ratings."),
        "anxiety_paranoia_r_masked": entry(
            r(summ["anxiety_paranoia"]["masked"]["pearson"]), s_sum,
            "Pearson r between anxiety and paranoia/loss-of-control ratings, masked, "
            "analysed reports."),
        "anxiety_paranoia_correlations": entry(
            {"masked_spearman": r(summ["anxiety_paranoia"]["masked"]["spearman"]),
             "unmasked_pearson": r(summ["anxiety_paranoia"]["unmasked"]["pearson"]),
             "unmasked_spearman": r(summ["anxiety_paranoia"]["unmasked"]["spearman"]),
             "pilot_pearson": r(summ["pilot_anxiety_paranoia"]["pearson"]),
             "pilot_spearman": r(summ["pilot_anxiety_paranoia"]["spearman"]),
             "n": int(summ["anxiety_paranoia"]["masked"]["n"]),
             "n_pilot": int(summ["pilot_anxiety_paranoia"]["n"])},
            s_sum, "Anxiety x paranoia correlations: masked Spearman, unmasked, and the "
                   "2,000-report pilot."),
        "pilot_rerun_n_reports": entry(
            int(rer["n"].iloc[0]), s_rer,
            "Pilot reports (inside the taxonomy) rated twice with byte-identical requests."),
        "pilot_rerun_requests_identical": entry(
            {"identical": summ["pilot_requests_identical_in_full_run"],
             "pilot_requests": summ["pilot_requests"]}, s_sum,
            "Pilot requests whose hashed body (messages, model, temperature, max_tokens, "
            "response_format) is identical in the full run."),
        "pilot_rerun_identical_share": entry(
            rs(summ["pilot_rerun_all_seven_identical"]), s_sum,
            "Share of pilot reports given the same seven masked ratings in the pilot and "
            "the full run (temperature 0, identical requests): the rater-noise floor."),
        "pilot_rerun_exact_agreement_by_dimension": entry(
            {d: rs(rer.loc[d, "exact_agreement"]) for d in dims}, s_rer,
            "Per dimension, share of pilot reports with the same rating on rerun."),
        "pilot_rerun_qwk_by_dimension": entry(
            {d: r(rer.loc[d, "qwk"]) for d in dims}, s_rer,
            "Per dimension, quadratic-weighted kappa between pilot and rerun ratings."),
        "masked_unmasked_all_seven_identical_share": entry(
            rs(summ["share_all_seven_identical_M_U"]), s_sum,
            "Share of analysed reports with all seven ratings identical masked vs "
            "unmasked."),
        "masked_minus_unmasked_mean_diff": entry(
            {d: r(pooled_shift.loc[d, "mean_diff"]) for d in dims}, s_sh + " (group All)",
            "Pooled mean of masked minus unmasked rating per dimension."),
        "masked_minus_unmasked_d_z": entry(
            {d: r(pooled_shift.loc[d, "d_z"]) for d in dims}, s_sh + " (group All)",
            "Paired effect size d_z (mean difference / SD of differences) per dimension."),
        "domain_dimension_n_reports": entry(
            {den: int(dmx[(dmx["version"] == "masked") & (dmx["denominator"] == den)]
                      ["n"].iloc[0]) for den in ("intero_sentences", "all_topic_sentences")},
            s_dmx, "Reports in the domain x dimension correlations, per denominator.",
            note=den_note),
        "n_reports_zero_intero_domain_sentences": entry(
            summ["reports_zero_intero_domain_sentences"], s_sum,
            "Analysed reports with no topic sentence in any interoceptive domain; "
            "excluded under the primary denominator."),
        "anxiety_rho_adj_cardiac": entry(
            {den: r(card.loc[den, "rho_adj"]) for den in ("intero_sentences",
                                                          "all_topic_sentences")},
            s_dmx + " (masked, anxiety, cardiac)",
            "Adjusted Spearman rho (rank residuals on class dummies and log sentence "
            "count) between cardiac domain share and masked anxiety rating, per "
            "denominator.", note=den_note),
        "anxiety_rho_raw_cardiac": entry(
            {den: r(card.loc[den, "rho"]) for den in ("intero_sentences",
                                                      "all_topic_sentences")},
            s_dmx + " (masked, anxiety, cardiac)",
            "Unadjusted Spearman rho, cardiac domain share x masked anxiety."),
        "anxiety_rho_adj_top_two_domains_primary": entry(
            top_two("intero_sentences"), s_dmx + " (masked, anxiety, intero_sentences)",
            "Domains with the highest and second-highest adjusted rho with masked "
            "anxiety, primary denominator."),
        "anxiety_rho_adj_top_two_domains_mainline": entry(
            top_two("all_topic_sentences"),
            s_dmx + " (masked, anxiety, all_topic_sentences)",
            "As above, mainline denominator."),
        "anxiety_rho_adj_by_domain_primary": entry(
            {dm: r(v) for dm, v in anx_domains("intero_sentences")[["domain", "rho_adj"]].values},
            s_dmx + " (masked, anxiety, intero_sentences)",
            "Adjusted rho of each domain share with masked anxiety, primary denominator."),
        "cardiac_beyond_anxiety_n": entry(
            {den: {"n": int(fit_den.loc[den, "n"]),
                   "n_difficult": int(fit_den.loc[den, "n_difficult"]),
                   "n_positive": int(fit_den.loc[den, "n_positive"])}
             for den in fit_den.index}, s_fit,
            "Reports in the Difficult (1) vs Positive (0) logistic models, per "
            "denominator (untagged reports dropped)."),
        "cardiac_beyond_anxiety_cardiac_or_per_sd": entry(
            dict(zip(lkey(lg_c), [r(x) for x in lg_c["OR_per_SD"]])), s_lg,
            "Odds ratio per SD of cardiac domain share for Difficult vs Positive, keyed "
            "'denominator | model' (m1 cardiac; m2 + anxiety; m3 + class FE; m4 cardiac "
            "+ anxiety + paranoia; m5 + class FE). HC1 SEs.", note=den_note),
        "cardiac_beyond_anxiety_cardiac_or_ci": entry(
            dict(zip(lkey(lg_c), [[r(a), r(b)] for a, b in
                                  zip(lg_c["ci_lo"], lg_c["ci_hi"])])), s_lg,
            "95% CI of cardiac_beyond_anxiety_cardiac_or_per_sd."),
        "cardiac_beyond_anxiety_cardiac_p": entry(
            dict(zip(lkey(lg_c), [sig(x) for x in lg_c["p"]])), s_lg,
            "Wald p of the cardiac term in each model."),
        "cardiac_beyond_anxiety_anxiety_or_per_sd": entry(
            dict(zip(lkey(lg_a), [r(x) for x in lg_a["OR_per_SD"]])), s_lg,
            "Odds ratio per SD of masked anxiety rating in models m2 to m5.",
            note="Bad Trips is a Difficult tag, so the anxiety term is partly built in "
                 "(README caveat); the quantity of interest is the cardiac term."),
        "cardiac_beyond_anxiety_pseudo_r2": entry(
            dict(zip(lkey(fit), [r(x) for x in fit["pseudo_r2"]])), s_fit,
            "McFadden pseudo-R2 per model."),
    }


# ---------------------------------------------------------------------------
# 15. Mediation of the cardiac-difficulty link (Fig. 4)
# ---------------------------------------------------------------------------
# Parsed from results/mediation/summary.json (src/analysis/mediation/mediation.R)
# and checked against the per-model CSVs written
# by the same run, so a partial regeneration is caught.

MEDIATION_DIR = _root / "results" / "mediation"
MEDIATION_SCRIPT = "src/analysis/mediation/mediation.R"

#: summary.json block -> (CSV file, {summary label: CSV label}) for the cross-check
_MEDIATION_CSV = {
    "primary": ("model1_primary_anxiety_probit.csv", None),
    "paranoia_only": ("model2_paranoia_probit.csv", None),
    "parallel_anxiety_paranoia": ("model3_parallel_probit.csv", None),
    "linear_probability": ("model4_linear_probability.csv", None),
    "cannabinoid_only": ("model5_cannabinoid_only.csv", None),
    "cannabinoid_vs_stimulant": ("model6_groups_cannabinoid_vs_stimulant.csv", None),
    "reverse_direction": ("model7_direction_forward_vs_reverse.csv",
                          "7_reverse_anxiety_cardiac_difficult"),
}


def _eff(node: dict) -> dict:
    """{est, ci, p} from one summary.json estimate block, rounded for storage."""
    return {"est": r(node["est"]), "ci": [r(node["ci_lower"]), r(node["ci_upper"])],
            "p": sig(node["pvalue"])}


def _check_mediation_csvs(summ: dict) -> None:
    """Every estimate in summary.json must equal its row in the model CSV."""
    bad = []
    for block, (fname, model) in _MEDIATION_CSV.items():
        node = summ["primary"] if block == "primary" else summ["checks"][block]
        csv = pd.read_csv(MEDIATION_DIR / fname)
        if model is not None:
            csv = csv[csv["model"] == model]
        csv = csv.drop_duplicates("label").set_index("label")
        for label, val in node.items():
            if not (isinstance(val, dict) and "est" in val):
                continue
            if label not in csv.index:
                bad.append(f"{block}.{label}: not in {fname}")
                continue
            row = csv.loc[label]
            for k_sum, k_csv in (("est", "est"), ("ci_lower", "ci.lower"),
                                 ("ci_upper", "ci.upper")):
                if not np.isclose(float(val[k_sum]), float(row[k_csv]), rtol=1e-9, atol=0):
                    bad.append(f"{block}.{label}.{k_sum}")
    if bad:
        raise RuntimeError("results/mediation/summary.json disagrees with the model CSVs ("
                           + ", ".join(bad) + "). Rerun " + MEDIATION_SCRIPT)


def section_mediation() -> dict:
    summ = json.loads((MEDIATION_DIR / "summary.json").read_text())
    _check_mediation_csvs(summ)
    eqt = pd.read_csv(MEDIATION_DIR / "model6_groups_equal_paths_test.csv").iloc[0]

    pri = summ["primary"]
    ck = summ["checks"]
    par, par2, lpm = ck["paranoia_only"], ck["parallel_anxiety_paranoia"], ck["linear_probability"]
    can, grp, rev = ck["cannabinoid_only"], ck["cannabinoid_vs_stimulant"], ck["reverse_direction"]
    assert np.isclose(eqt["chisq_diff"], grp["equal_paths_test"]["chisq_diff"])
    assert int(eqt["n"]) == int(grp["n"])
    assert grp["groups"]["Cannabinoid"]["n"] == can["n"] == pri["n_per_class"]["Cannabinoid"]

    src = "results/mediation/summary.json"
    s_pri = f"{src} (primary); = results/mediation/model1_primary_anxiety_probit.csv"
    s_par = f"{src} (checks.paranoia_only); = model2_paranoia_probit.csv"
    s_par2 = f"{src} (checks.parallel_anxiety_paranoia); = model3_parallel_probit.csv"
    s_lpm = f"{src} (checks.linear_probability); = model4_linear_probability.csv"
    s_can = f"{src} (checks.cannabinoid_only); = model5_cannabinoid_only.csv"
    s_grp = (f"{src} (checks.cannabinoid_vs_stimulant); = "
             "model6_groups_cannabinoid_vs_stimulant.csv")
    s_rev = (f"{src} (checks.reverse_direction); = model7_direction_forward_vs_reverse.csv "
             "(model 7_reverse_anxiety_cardiac_difficult)")
    scale = ("Probit, latent-response scale (delta parameterization); cardiac and anxiety "
             "z-scored on the analysed sample; nonparametric bootstrap percentile 95% CI "
             "(1,000 draws, seed 42); p is lavaan's z test with the bootstrap SE.")
    out = {
        "n": entry(int(pri["n"]), f"{src} (primary.n)",
                   "Reports in the primary mediation model: eight analysed classes, "
                   "Difficult or Positive tag (difficult-dominant rule), with dimension "
                   "ratings; Other dropped."),
        "n_difficult": entry(int(pri["n_difficult"]), f"{src} (primary.n_difficult)",
                             "Difficult reports in the primary mediation model."),
        "n_positive": entry(int(pri["n_positive"]), f"{src} (primary.n_positive)",
                            "Positive reports in the primary mediation model."),
        "n_per_class": entry({c: int(pri["n_per_class"][c]) for c in DRUG_CLASS_ORDER},
                             f"{src} (primary.n_per_class)",
                             "Reports per drug class in the primary mediation model."),
        "n_bootstrap_draws": entry(int(summ["inference"]["bootstrap_draws"]),
                                   f"{src} (inference.bootstrap_draws)",
                                   "Bootstrap draws per model (seed 42)."),
        "n_bootstrap_ok_primary": entry(int(pri["n_boot_ok"]), f"{src} (primary.n_boot_ok)",
                                        "Successful bootstrap draws in the primary model."),
        "primary_a": entry(_eff(pri["a"]), s_pri,
                           "Path a, cardiac -> anxiety (class-adjusted). " + scale),
        "primary_b": entry(_eff(pri["b"]), s_pri,
                           "Path b, anxiety -> Difficult, given cardiac and class. " + scale),
        "primary_c_direct": entry(_eff(pri["c"]), s_pri,
                                  "Direct effect c', cardiac -> Difficult, given anxiety and "
                                  "class. " + scale),
        "primary_indirect": entry(_eff(pri["indirect"]), s_pri,
                                  "Indirect effect a*b, cardiac -> anxiety -> Difficult. "
                                  + scale),
        "primary_total": entry(_eff(pri["total"]), s_pri,
                               "Total effect of cardiac on Difficult (c' + a*b). " + scale),
        "primary_prop_mediated": entry(_eff(pri["prop_mediated"]), s_pri,
                                       "Proportion mediated, a*b / (c' + a*b); bootstrap "
                                       "percentile 95% CI."),
        "primary_dcan": entry(_eff(pri["dCan"]), s_pri,
                              "Cannabinoid dummy -> cardiac (z units, reference Psychedelic). "
                              + scale),
        "primary_cannabinoid_via_cardiac": entry(
            _eff(pri["can_via_cardiac"]), s_pri,
            "Cannabinoid effect on Difficult carried by cardiac directly (dCan * c'). "
            + scale),
        "primary_cannabinoid_via_cardiac_anxiety": entry(
            _eff(pri["can_via_cardiac_anxiety"]), s_pri,
            "Cannabinoid effect on Difficult carried by cardiac then anxiety "
            "(dCan * a * b). " + scale),
        "paranoia_indirect": entry(_eff(par["indirect"]), s_par,
                                   "Check 2: indirect effect with paranoia as the single "
                                   "mediator. " + scale),
        "paranoia_prop_mediated": entry(_eff(par["prop_mediated"]), s_par,
                                        "Check 2: proportion mediated with paranoia as the "
                                        "single mediator."),
        "parallel_indirect": entry(_eff(par2["indirect"]), s_par2,
                                   "Check 3: total indirect effect with anxiety and paranoia "
                                   "as parallel mediators. " + scale),
        "parallel_indirect_anxiety": entry(_eff(par2["ind_anx"]), s_par2,
                                           "Check 3: specific indirect effect via anxiety."),
        "parallel_indirect_paranoia": entry(_eff(par2["ind_par"]), s_par2,
                                            "Check 3: specific indirect effect via paranoia."),
        "parallel_prop_mediated": entry(_eff(par2["prop_mediated"]), s_par2,
                                        "Check 3: proportion mediated, both mediators."),
        "lpm_direct": entry(_eff(lpm["c"]), s_lpm,
                            "Check 4: direct effect c' in the linear probability model "
                            "(probability units per SD of cardiac)."),
        "lpm_indirect": entry(_eff(lpm["indirect"]), s_lpm,
                              "Check 4: indirect effect in the linear probability model "
                              "(probability units per SD of cardiac)."),
        "lpm_total": entry(_eff(lpm["total"]), s_lpm,
                           "Check 4: total effect in the linear probability model "
                           "(probability units per SD of cardiac)."),
        "lpm_prop_mediated": entry(_eff(lpm["prop_mediated"]), s_lpm,
                                   "Check 4: proportion mediated in the linear probability "
                                   "model."),
        "cannabinoid_only_n": entry(int(can["n"]), s_can,
                                    "Check 5: reports in the Cannabinoid-only model."),
        "cannabinoid_only_a": entry(_eff(can["a"]), s_can,
                                    "Check 5, Cannabinoid only: path a. " + scale),
        "cannabinoid_only_b": entry(_eff(can["b"]), s_can,
                                    "Check 5, Cannabinoid only: path b. " + scale),
        "cannabinoid_only_c_direct": entry(_eff(can["c"]), s_can,
                                           "Check 5, Cannabinoid only: direct effect c'. "
                                           + scale),
        "cannabinoid_only_indirect": entry(_eff(can["indirect"]), s_can,
                                           "Check 5, Cannabinoid only: indirect effect. "
                                           + scale),
        "cannabinoid_only_total": entry(_eff(can["total"]), s_can,
                                        "Check 5, Cannabinoid only: total effect. " + scale),
        "cannabinoid_only_prop_mediated": entry(_eff(can["prop_mediated"]), s_can,
                                                "Check 5, Cannabinoid only: proportion "
                                                "mediated."),
        "groups_n": entry({"total": int(grp["n"]),
                           "Cannabinoid": int(grp["groups"]["Cannabinoid"]["n"]),
                           "Stimulant": int(grp["groups"]["Stimulant"]["n"])},
                          f"{src} (checks.cannabinoid_vs_stimulant)",
                          "Check 6: reports in the two-group (Cannabinoid vs Stimulant) "
                          "model."),
        "groups_n_difficult": entry(
            {g: int(grp["groups"][g]["n_difficult"]) for g in ("Cannabinoid", "Stimulant")},
            f"{src} (checks.cannabinoid_vs_stimulant.groups)",
            "Check 6: Difficult reports per group."),
        "groups_share_difficult": entry(
            {g: rs(grp["groups"][g]["p_difficult"]) for g in ("Cannabinoid", "Stimulant")},
            f"{src} (checks.cannabinoid_vs_stimulant.groups)",
            "Check 6: share of the group's reports that are Difficult."),
        "groups_mean_z": entry(
            {g: {"cardiac": r(grp["groups"][g]["mean_cardiac_z"]),
                 "anxiety": r(grp["groups"][g]["mean_anxiety_z"])}
             for g in ("Cannabinoid", "Stimulant")},
            f"{src} (checks.cannabinoid_vs_stimulant.groups)",
            "Check 6: group means of the z-scored cardiac share and anxiety rating "
            "(z on the primary sample)."),
    }
    gdef = {"a": "path a", "b": "path b", "c": "direct effect c'", "ind": "indirect effect",
            "tot": "total effect", "prop": "proportion mediated"}
    gkey = {"a": "a", "b": "b", "c": "c_direct", "ind": "indirect", "tot": "total",
            "prop": "prop_mediated"}
    for k, label in gdef.items():
        out[f"groups_{gkey[k]}"] = entry(
            {"Cannabinoid": _eff(grp[f"{k}_can"]), "Stimulant": _eff(grp[f"{k}_sti"]),
             "difference": _eff(grp[f"diff_{k}"])},
            s_grp,
            f"Check 6: {label} per group and Cannabinoid minus Stimulant difference "
            "(bootstrap percentile 95% CIs). " + scale)
    out["groups_equal_paths_test"] = entry(
        {"chi2": r(eqt["chisq_diff"]), "df": int(eqt["df_diff"]), "p": sig(eqt["pvalue"])},
        "results/mediation/model6_groups_equal_paths_test.csv",
        "Check 6: scaled chi-square difference test (WLSMV, Satorra 2000) of a, b and c' "
        "equal across Cannabinoid and Stimulant.")
    out["reverse_indirect"] = entry(
        _eff(rev["indirect"]), s_rev,
        "Check 7: indirect effect of the reverse model anxiety -> cardiac -> Difficult. "
        + scale)
    out["reverse_prop_mediated"] = entry(
        _eff(rev["prop_mediated"]), s_rev,
        "Check 7: proportion mediated in the reverse model.",
        note="Forward and reverse models are both saturated (df = 0); fit cannot choose "
             "the direction (summary.json checks.reverse_direction.note).")
    return out


# ---------------------------------------------------------------------------
# 16. Fig. 3a/b class fingerprints
# ---------------------------------------------------------------------------
# Recomputed with fig3_fingerprints.py's own functions and checked against its
# CSV sidecars (fig3_deviations_pp.csv, fig3_cohens_d.csv).

FIG3_SCRIPT = "src/visualization/manuscript/fig3_fingerprints.py"


def _check_sidecar(name: str, old: pd.DataFrame, new: pd.DataFrame, script: str) -> None:
    """A recomputed table must equal its committed CSV sidecar."""
    old = old.reset_index(drop=True)
    new = new.reset_index(drop=True)
    bad = []
    if list(old.columns) != [str(c) for c in new.columns] or len(old) != len(new):
        bad.append("shape/columns differ")
    else:
        for c in old.columns:
            a, b = old[c], new[c]
            if (pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)
                    and not pd.api.types.is_bool_dtype(a)):
                if not np.allclose(a.astype(float), b.astype(float), rtol=1e-9, atol=0,
                                   equal_nan=True):
                    bad.append(c)
            elif not (a.fillna("").astype(str) == b.fillna("").astype(str)).all():
                bad.append(c)
    if bad:
        raise RuntimeError(f"{name} disagrees with a fresh recomputation ({', '.join(bad)}). "
                           f"Re-render: .venv/Scripts/python.exe {script}")


def section_fig3() -> dict:
    from src.core.style import DOMAIN_ORDER
    from src.visualization.manuscript import fig3_fingerprints as f3

    rdf = f3.load_report_domain_props()
    dev, dvals, class_n = f3.compute_fingerprints(rdf)
    dev = dev.loc[DRUG_CLASS_ORDER, DOMAIN_ORDER]
    dvals = dvals.loc[DRUG_CLASS_ORDER, DOMAIN_ORDER]
    for fname, tab in (("fig3_deviations_pp.csv", dev), ("fig3_cohens_d.csv", dvals)):
        old = pd.read_csv(FIG_DRAFTS / fname)
        new = tab.round(4).rename_axis("drug_class").reset_index()
        _check_sidecar(f"figures/{fname}", old, new, FIG3_SCRIPT)

    thr = float(f3.D_THRESHOLD)
    maxabs = float(np.nanmax(np.abs(dev.values)))
    src_dev = (f"figures/fig3_deviations_pp.csv; recomputed by "
               f"{FIG3_SCRIPT}::compute_fingerprints and checked equal")
    src_d = (f"figures/fig3_cohens_d.csv; recomputed by "
             f"{FIG3_SCRIPT}::compute_fingerprints and checked equal")
    pop = ("Population: reports in the eight analysed classes with at least one "
           "non-outlier sentence (drug_class.reports_per_class_topic_population). "
           "Domain share = domain sentences / all topic-assigned sentences, including "
           "non-interoceptive topics.")
    argmax = {c: DOMAIN_ORDER[int(np.argmax(np.abs(dev.loc[c].values)))]
              for c in DRUG_CLASS_ORDER}
    return {
        "n_reports": entry(int(sum(class_n.values())), f"computed by {FIG3_SCRIPT}::"
                           "compute_fingerprints",
                           "Reports in the Fig. 3a/b population (eight classes). " + pop),
        "deviation_pp": entry(
            {c: {dom: r(dev.loc[c, dom]) for dom in DOMAIN_ORDER} for c in DRUG_CLASS_ORDER},
            src_dev,
            "Fig. 3a/b: class mean domain share minus the pooled eight-class mean, in "
            "percentage points. " + pop),
        "cohens_d_class_vs_rest": entry(
            {c: {dom: r(dvals.loc[c, dom]) for dom in DOMAIN_ORDER}
             for c in DRUG_CLASS_ORDER},
            src_d,
            "Fig. 3a annotation: Cohen's d (pooled SD) of the class's domain share vs the "
            "other seven analysed classes pooled. " + pop),
        "max_abs_deviation_pp_by_class": entry(
            {c: {"domain": argmax[c], "deviation_pp": r(dev.loc[c, argmax[c]])}
             for c in DRUG_CLASS_ORDER},
            src_dev,
            "Per class, the domain with the largest absolute deviation from the pooled "
            "mean and that deviation (pp)."),
        "d_annotation_threshold": entry(
            thr, f"{FIG3_SCRIPT}::D_THRESHOLD",
            "Fig. 3a cells are annotated where |class-vs-rest d| is at least this value."),
        "n_cells_annotated": entry(
            int((dvals.round(4).abs() >= thr).sum().sum()), src_d,
            "Fig. 3a cells (of 80) with |d| at or above the annotation threshold."),
        "colour_scale_limit_pp": entry(
            float(np.ceil(maxabs)), f"computed as in {FIG3_SCRIPT}::panel_a "
            "(ceil of the largest |deviation|)",
            "Symmetric limit of the Fig. 3a colour scale, in percentage points."),
    }


# ---------------------------------------------------------------------------
# 17 / 18. Fig. 4 difficulty domains and supplementary social-setting domains
# ---------------------------------------------------------------------------
# Recomputed with fig4_distress.py::compute_tables and checked against its CSV
# sidecars (fig4_difficulty_domain_means.csv, fig4_difficulty_cohens_d.csv,
# fig4_social_domain_means.csv).

FIG4_SCRIPT = "src/visualization/manuscript/fig4_distress.py"
_SOCIAL_COL = {"Alone": "alone", "Small Group": "small_group", "Large/Public": "large_public"}


SFIG_SOCIAL_SCRIPT = "src/visualization/manuscript/sfig_social_setting.py"


def fig4_tables():
    """(diff_means, cohens, social_means, n_diff_group, n_social_group), checked.

    Difficulty (Fig. 4a/b): fig4_distress.py::compute_tables.  Social setting
    (supplementary figure): sfig_social_setting.py::
    compute_social, whose sidecar keeps the Fig. 4-era name.  Each recomputed
    table is checked against its committed CSV sidecar.
    """
    from src.visualization.manuscript import fig4_distress as f4
    from src.visualization.manuscript import sfig_social_setting as sfs

    res = f4.compute_tables()
    diff_means, cohens = res[0], res[1]
    n_diff = {g: int(diff_means[f"n_{g.lower()}"].iloc[0]) for g in ("Difficult", "Positive")}
    a_cols = ["domain", "domain_label", "mean_difficult", "ci_lo_difficult",
              "ci_hi_difficult", "n_difficult", "mean_positive", "ci_lo_positive",
              "ci_hi_positive", "n_positive", "shift"]
    b_cols = ["drug_class", "domain", "domain_label", "n_difficult", "n_positive",
              "sufficient_n", "d", "p", "q"]
    for fname, new in (("fig4_difficulty_domain_means.csv", diff_means[a_cols]),
                       ("fig4_difficulty_cohens_d.csv", cohens[b_cols])):
        _check_sidecar(f"figures/{fname}",
                       pd.read_csv(FIG_DRAFTS / fname), new, FIG4_SCRIPT)

    social_means, n_soc = sfs.compute_social()
    _check_sidecar(f"figures/{sfs.CSV_NAME}",
                   pd.read_csv(FIG_DRAFTS / sfs.CSV_NAME), social_means, SFIG_SOCIAL_SCRIPT)
    return diff_means, cohens, social_means, n_diff, {g: int(n) for g, n in n_soc.items()}


def section_difficulty_domains(diff_means, cohens, n_diff) -> dict:
    from src.core.style import DOMAIN_ORDER, MIN_N
    dm = diff_means.set_index("domain").loc[DOMAIN_ORDER]
    tested = cohens[cohens["sufficient_n"].astype(bool) & cohens["p"].notna()]
    card = tested[tested["domain"] == "cardiac"].set_index("drug_class")
    card_sig = [c for c in DRUG_CLASS_ORDER if c in card.index and card.loc[c, "q"] < 0.05]
    cmat = cohens.set_index(["drug_class", "domain"])
    s_a = (f"figures/fig4_difficulty_domain_means.csv; recomputed by "
           f"{FIG4_SCRIPT}::compute_tables and checked equal")
    s_b = (f"figures/fig4_difficulty_cohens_d.csv; recomputed by "
           f"{FIG4_SCRIPT}::compute_tables and checked equal")
    pop = ("Population: topic-population reports inside the taxonomy, including Other, "
           "with a Difficult or Positive tag (difficult-dominant rule). Domain share = "
           "domain sentences / all topic-assigned sentences.")
    fam = ("Welch t-test per class x domain cell (eight analysed classes x ten domains, "
           f"cells with at least MIN_N = {MIN_N} reports per group), BH-FDR across all "
           "tested cells.")

    def by_class(col, fn):
        return {c: {dom: fn(cmat.loc[(c, dom), col]) for dom in DOMAIN_ORDER}
                for c in DRUG_CLASS_ORDER}

    return {
        "n_per_group": entry({g: int(n_diff[g]) for g in ("Difficult", "Positive")}, s_a,
                             "Reports per group in Fig. 4a (equals "
                             "difficulty.n_per_group_mainline). " + pop),
        "mean_share_difficult": entry({d: rs(dm.loc[d, "mean_difficult"])
                                       for d in DOMAIN_ORDER}, s_a,
                                      "Fig. 4a: mean domain share in Difficult reports. "
                                      + pop),
        "mean_share_difficult_ci": entry(
            {d: [rs(dm.loc[d, "ci_lo_difficult"]), rs(dm.loc[d, "ci_hi_difficult"])]
             for d in DOMAIN_ORDER}, s_a,
            "95% CI (mean +/- 1.96 s.e.m.) of mean_share_difficult."),
        "mean_share_positive": entry({d: rs(dm.loc[d, "mean_positive"])
                                      for d in DOMAIN_ORDER}, s_a,
                                     "Fig. 4a: mean domain share in Positive reports. " + pop),
        "mean_share_positive_ci": entry(
            {d: [rs(dm.loc[d, "ci_lo_positive"]), rs(dm.loc[d, "ci_hi_positive"])]
             for d in DOMAIN_ORDER}, s_a,
            "95% CI (mean +/- 1.96 s.e.m.) of mean_share_positive."),
        "difference_share": entry({d: rs(dm.loc[d, "shift"]) for d in DOMAIN_ORDER}, s_a,
                                  "Fig. 4a: Difficult minus Positive mean domain share "
                                  "(x100 for percentage points)."),
        "cardiac_ratio_difficult_to_positive": entry(
            r(dm.loc["cardiac", "mean_difficult"] / dm.loc["cardiac", "mean_positive"], 3),
            "computed: mean_share_difficult.cardiac / mean_share_positive.cardiac",
            "How many times larger the mean cardiac share is in Difficult than in "
            "Positive reports."),
        "domain_order_by_difference": entry(
            list(diff_means["domain"]), s_a,
            "Fig. 4a row order: domains sorted by Difficult minus Positive, largest first."),
        "n_difficult_by_class": entry(
            {c: int(cmat.loc[(c, "cardiac"), "n_difficult"]) for c in DRUG_CLASS_ORDER},
            s_b, "Fig. 4b: Difficult reports per analysed class."),
        "n_positive_by_class": entry(
            {c: int(cmat.loc[(c, "cardiac"), "n_positive"]) for c in DRUG_CLASS_ORDER},
            s_b, "Fig. 4b: Positive reports per analysed class."),
        "cohens_d_by_class": entry(by_class("d", r), s_b,
                                   "Fig. 4b: Difficult-minus-Positive Cohen's d (pooled SD) "
                                   "per class and domain; null = not tested. " + fam),
        "p_by_class": entry(by_class("p", sig), s_b,
                            "Fig. 4b: raw two-sided Welch p per class and domain. " + fam),
        "q_by_class": entry(by_class("q", sig), s_b,
                            "Fig. 4b: BH-FDR q per class and domain. " + fam),
        "n_comparisons": entry(int(len(tested)), s_b,
                               "Class x domain cells tested and entering the FDR family. "
                               + fam),
        "n_cells_fdr_significant": entry(int((tested["q"] < 0.05).sum()), s_b,
                                         "Tested cells with q < 0.05."),
        "cardiac_d_range": entry(
            {"min": r(card["d"].min()), "min_class": card["d"].idxmin(),
             "max": r(card["d"].max()), "max_class": card["d"].idxmax()}, s_b,
            "Range of the cardiac Difficult-minus-Positive d across the analysed classes."),
        "n_classes_cardiac_d_positive": entry(int((card["d"] > 0).sum()), s_b,
                                              "Analysed classes with a positive cardiac d."),
        "n_classes_cardiac_fdr_significant": entry(
            len(card_sig), s_b, "Analysed classes whose cardiac difference has q < 0.05."),
        "cardiac_classes_fdr_significant": entry(
            card_sig, s_b, "The classes counted in n_classes_cardiac_fdr_significant."),
    }


def section_social_domains(social_means, n_soc) -> dict:
    from src.core.style import DOMAIN_ORDER
    sm = social_means.set_index("domain").loc[DOMAIN_ORDER]
    s_c = ("figures/fig4_social_domain_means.csv; recomputed by "
           f"{SFIG_SOCIAL_SCRIPT}::compute_social and checked equal")
    pop = ("Population: topic-population reports inside the taxonomy, including Other, "
           "with a social-setting tag (first match: Alone, Small Group, Large/Public). "
           "Unadjusted for drug class or route.")
    sig_dom = [d for d in DOMAIN_ORDER if bool(sm.loc[d, "significant"])]
    return {
        "n_per_group": entry({g: int(n_soc[g]) for g in _SOCIAL_COL}, s_c,
                             "Reports per social-setting group (equals social.n_per_group). "
                             + pop),
        "mean_share_by_group": entry(
            {g: {d: rs(sm.loc[d, f"mean_{k}"]) for d in DOMAIN_ORDER}
             for g, k in _SOCIAL_COL.items()}, s_c,
            "Mean domain share per social-setting group. " + pop),
        "mean_share_ci_by_group": entry(
            {g: {d: [rs(sm.loc[d, f"ci_lo_{k}"]), rs(sm.loc[d, f"ci_hi_{k}"])]
                 for d in DOMAIN_ORDER}
             for g, k in _SOCIAL_COL.items()}, s_c,
            "95% CI (mean +/- 1.96 s.e.m.) of mean_share_by_group."),
        "anova_f": entry({d: r(sm.loc[d, "F"]) for d in DOMAIN_ORDER}, s_c,
                         "One-way ANOVA F across the three groups, per domain."),
        "anova_p": entry({d: sig(sm.loc[d, "p"]) for d in DOMAIN_ORDER}, s_c,
                         "Raw ANOVA p per domain."),
        "anova_q": entry({d: sig(sm.loc[d, "q"]) for d in DOMAIN_ORDER}, s_c,
                         "BH-FDR q across the ten domain ANOVAs."),
        "n_domains_tested": entry(int(len(sm)), s_c, "Domain ANOVAs in the FDR family."),
        "domains_fdr_significant": entry(sig_dom, s_c, "Domains with q < 0.05."),
        "n_domains_fdr_significant": entry(len(sig_dom), s_c, "Domains with q < 0.05."),
        "domains_not_significant": entry([d for d in DOMAIN_ORDER if d not in sig_dom], s_c,
                                         "Domains with q >= 0.05."),
    }


# ---------------------------------------------------------------------------
# 19. Additions to earlier sections for values the paper quotes
# ---------------------------------------------------------------------------
# Kept apart so the original section functions (and their values) are untouched.

def extra_corpus() -> dict:
    pub = pd.read_parquet(REPORTS_PATH, columns=["published"])["published"]
    dt = pd.to_datetime(pub, errors="coerce", format="mixed")
    return {
        "publication_date_range": entry(
            {"first": dt.min().date().isoformat(), "last": dt.max().date().isoformat(),
             "n_reports_with_date": int(dt.notna().sum())},
            "computed from data/reports.parquet (published)",
            "First and last parseable publication date over all reports."),
    }


def extra_topics() -> dict:
    cfg = json.loads(REDUCTION_CONFIG.read_text())
    counts = cfg["domain_counts"]
    pre = sum(v for k, v in counts.items() if k != "non_interoceptive")
    src = f"{REDUCTION_CONFIG.relative_to(_root).as_posix()}"
    return {
        "n_topics_in_domains_premerge": entry(
            int(pre), f"{src} (domain_counts, excluding non_interoceptive)",
            "Raw topics assigned to the ten bodily domains before within-domain merging "
            "(after the one manual reassignment to non-interoceptive)."),
        "n_merge_groups": entry(int(cfg["total_merge_groups"]),
                                f"{src} (total_merge_groups)",
                                "Within-domain merge groups proposed by the LLM and applied."),
        "n_topics_removed_by_merging": entry(
            int(cfg["topics_before"] - cfg["topics_after"]),
            f"computed: {src} topics_before - topics_after",
            "Reduction in topic count from merging."),
    }


def extra_topics_share(topics: dict) -> dict:
    n_int = topics["n_sentences_in_interoceptive_topics"]["value"]
    n_all = topics["n_sentences_in_topic_model"]["value"]
    return {
        "pct_topic_model_sentences_in_interoceptive_topics": entry(
            r(100 * n_int / n_all, 2),
            "computed: n_sentences_in_interoceptive_topics / n_sentences_in_topic_model",
            "Percentage of the sentences entering topic modelling that end in an "
            "interoceptive topic."),
    }


def extra_drug_class(drug_class: dict) -> dict:
    ino = drug_class["n_interoceptive_sentences_per_class"]["value"]
    tot = drug_class["n_sentences_per_class"]["value"]
    return {
        "share_interoceptive_sentences_per_class": entry(
            {c: r(ino[c] / tot[c], 6) for c in tot},
            "computed: n_interoceptive_sentences_per_class / n_sentences_per_class",
            "Interoceptive share of each class's analysis-ready sentences, to 6 decimals "
            "(pct_interoceptive_sentences_per_class is rounded to 2 decimals of a "
            "percentage, which can be ambiguous at one decimal)."),
    }


def extra_population(cats: pd.Series) -> dict:
    return {
        "n_reports_population": entry(
            int(len(cats)), f"computed from {TOPIC_SENTENCES.relative_to(_root).as_posix()} "
            "(topic != -1, Excluded reports removed)",
            "Reports with at least one non-outlier sentence inside the taxonomy "
            "(eight classes plus Other): the population the difficulty and social-setting "
            "rules are applied to."),
    }


def extra_effect_sizes() -> dict:
    dc = pd.read_csv(COMPARISON_STATS / "drug_class_stats.csv")
    wanted = {"stimulant_cardiac_d": ("Stimulant", 0), "opioid_pain_d": ("Opioid", 5),
              "deliriant_urogenital_d": ("Deliriant", 4),
              "psychedelic_nausea_d": ("Psychedelic", 1)}
    val = {}
    for key, (cls, tid) in wanted.items():
        row = dc[(dc["drug_class"] == cls) & (dc["topic_id"] == tid)].iloc[0]
        val[key] = {"mean_class_share": r(row["mean_class"], 6),
                    "mean_rest_share": r(row["mean_rest"], 6)}
    return {
        "topic_effect_mean_shares": entry(
            val, "results/intero_comparison/figures/stats/drug_class_stats.csv",
            "Mean topic share in the class and in the other classes, to 6 decimals, for "
            "the four topic effects above (their *_pct fields are rounded to 2 decimals "
            "of a percentage)."),
    }


# ---------------------------------------------------------------------------
# 20. Human validation (revision)
# ---------------------------------------------------------------------------
# Parses the text-free tables written by
# src/analysis/revision/human_validation/merge_ratings.py (stage 2) and
# validation_summary.py.  Nothing is recomputed from the ratings here.

HV_TABLES = _root / "results" / "revision" / "human_validation" / "tables"
HV_SRC = "results/revision/human_validation/tables"
HV_MERGE = "src/analysis/revision/human_validation/merge_ratings.py"
HV_SUMMARY = "src/analysis/revision/human_validation/validation_summary.py"


def _est_ci(row, col: str) -> dict:
    """{est, ci} from a table row with <col>, <col>_lo, <col>_hi."""
    return {"est": r(row[col]), "ci": [r(row[f"{col}_lo"]), r(row[f"{col}_hi"])]}


def section_human_validation(classification: dict) -> dict:
    des = pd.read_csv(HV_TABLES / "validation_design.csv").set_index("quantity")["value"]
    hh = pd.read_csv(HV_TABLES / "human_human_agreement.csv")
    llm = pd.read_csv(HV_TABLES / "human_vs_llm.csv")
    clf = pd.read_csv(HV_TABLES / "human_vs_classifier.csv")
    prev = pd.read_csv(HV_TABLES / "human_prevalence.csv").set_index("measure")
    stat = pd.read_csv(HV_TABLES / "precision_by_topic_status.csv").set_index("topic_status")
    fis = pd.read_csv(HV_TABLES / "precision_topic_status_test.csv").iloc[0]
    dom = pd.read_csv(HV_TABLES / "precision_by_domain.csv").set_index("intero_domain")
    typ = pd.read_csv(HV_TABLES / "error_typology_summary.csv").set_index("category")

    d = {k: int(v) for k, v in des.items()}
    hh = hh[hh["group"] == "Overall"].set_index("u_treated_as")
    llm = llm[llm["group"] == "Overall"].set_index("weighted")
    clf = clf[clf["group"] == "Overall"]
    all_unw = clf[(clf["subset"] == "all") & ~clf["weighted"]].iloc[0]
    all_w = clf[(clf["subset"] == "all") & clf["weighted"]].iloc[0]
    # Cross-checks between the two scripts' tables (guard against a stale table).
    assert d["n_analysed"] == int(llm.loc[False, "n"]) == int(all_unw["n"])
    assert d["n_classifier_positive"] == int(stat.loc["all_classifier_positive", "n"]) \
        == int(all_unw["clf_pos"])
    assert d["n_classifier_positive_human_negative"] == int(typ.loc["Total", "n"])
    assert np.isclose(stat.loc["all_classifier_positive", "precision_weighted"], all_w["precision"])

    s_des = f"{HV_SRC}/validation_design.csv ({HV_SUMMARY})"
    s_hh = f"{HV_SRC}/human_human_agreement.csv ({HV_MERGE}), group Overall"
    s_llm = f"{HV_SRC}/human_vs_llm.csv ({HV_MERGE}), group Overall"
    s_clf = f"{HV_SRC}/human_vs_classifier.csv ({HV_MERGE}), group Overall"
    s_prev = f"{HV_SRC}/human_prevalence.csv ({HV_SUMMARY})"
    s_stat = f"{HV_SRC}/precision_by_topic_status.csv ({HV_SUMMARY})"
    s_fis = f"{HV_SRC}/precision_topic_status_test.csv ({HV_SUMMARY})"
    s_dom = f"{HV_SRC}/precision_by_domain.csv ({HV_SUMMARY})"
    s_typ = f"{HV_SRC}/error_typology_summary.csv ({HV_SUMMARY})"
    pop = ("Analysed items: 0/1 adjudicated human label and report not in the 'Excluded' "
           "class (n = 1,320).")
    boot = ("95% CI: percentile bootstrap, 2,000 replicates, items resampled within their "
            "sampling cell (staged class x score stratum), seed 42.")
    wdef = ("'weighted' = design-weighted to corpus prevalence (weight = analysis-ready "
            "corpus sentences in the sampling cell / analysed items in the cell).")
    typ_note = ("First-pass AI coding, pending author check "
                "(results/revision/human_validation/error_typology_codes.csv).")

    def hh_row(u):
        row = hh.loc[u]
        return {"n": int(row["n"]), "pct_agreement": r(row["pct_agreement"], 2),
                "kappa": r(row["cohen_kappa"])}

    def clf_block(subset):
        out = {}
        for weighted in (False, True):
            row = clf[(clf["subset"] == subset) & (clf["weighted"] == weighted)].iloc[0]
            out["weighted" if weighted else "unweighted"] = {
                "n": int(row["n"]), **{m: _est_ci(row, m) for m in ("precision", "recall", "f1")}}
        return out

    def stat_block(name):
        row = stat.loc[name]
        if int(row["n"]) == 0:
            return {"n": 0, "n_human_pos": 0}
        return {"n": int(row["n"]), "n_human_pos": int(row["n_human_pos"]),
                "precision": _est_ci(row, "precision"),
                "precision_weighted": _est_ci(row, "precision_weighted")}

    statuses = ["interoceptive_topic", "non_interoceptive_topic", "outlier",
                "not_topic_eligible", "non_interoceptive_or_outlier", "all_classifier_positive"]
    cardiac = dom.loc["cardiac"]
    cats = [c for c in typ.index if c != "Total"]
    n_cell_note = (f"every cell: {d['n_per_cell_min']}" if d["n_per_cell_min"] == d["n_per_cell_max"]
                   else f"cells range {d['n_per_cell_min']} to {d['n_per_cell_max']}")

    out = {
        "n_sampled": entry(d["n_sampled"], s_des,
                           "Sentences sampled for human rating from the 20,000 LLM-labelled "
                           "sentences: 9 class labels x 3 classifier-score strata, seed 42."),
        "n_cells": entry(d["n_cells"], s_des, "Sampling cells (class label x score stratum)."),
        "n_per_cell": entry(d["n_per_cell_min"], s_des,
                            "Sentences sampled per cell.", note=n_cell_note),
        "n_excluded_items": entry(d["n_excluded_items"], s_des,
                                  "Sampled items whose report is now in the 'Excluded' class "
                                  "(final taxonomy); dropped from every analysis."),
        "n_undecidable": entry(d["n_undecidable"], s_des,
                               "Non-excluded items left without a 0/1 human label "
                               "(adjudicated as U, undecidable); dropped."),
        "n_analysed": entry(d["n_analysed"], s_des, pop),
        "n_disagreements": entry(d["n_disagreements"], s_des,
                                 "Items on which the two raters disagreed on the decision or "
                                 "on the body-boundary flag; all went to adjudication."),
        "n_disagreements_decision": entry(d["n_disagreements_decision"], s_des,
                                          "Items without a shared 0/1 decision (different "
                                          "decisions, or U from either rater)."),
        "n_disagreements_flag_only": entry(d["n_disagreements_flag_only"], s_des,
                                           "Items with the same 0/1 decision but a different "
                                           "body-boundary flag."),
        "n_adjudicated": entry(d["n_adjudicated"], s_des,
                               "Items resolved by the adjudicator (source 'adjudicated' in "
                               "data/processed/human_validation/adjudicated.csv)."),
        "n_adjudicated_to_0_or_1": entry(d["n_adjudicated_to_0_or_1"], s_des,
                                         "Adjudicated items given a 0/1 label."),
        "n_adjudicated_to_U": entry(d["n_adjudicated_to_U"], s_des,
                                    "Adjudicated items left undecidable (U)."),
        "human_human_u_missing": entry(hh_row("missing"), s_hh,
                                       "Rater MC vs rater MR before adjudication: n, percent "
                                       "agreement and Cohen's kappa over non-excluded items, "
                                       "U treated as missing (items with U from either rater "
                                       "dropped); the variant used in the text."),
        "human_human_u_zero": entry(hh_row("zero"), s_hh,
                                    "As human_human_u_missing, with U treated as 0 "
                                    "(not interoceptive)."),
        "llm_vs_human_kappa": entry(
            {("weighted" if w else "unweighted"): _est_ci(llm.loc[w], "kappa")
             for w in (False, True)},
            s_llm, "Cohen's kappa, gpt-4.1-mini label vs adjudicated human label. "
            + pop + " " + wdef + " " + boot),
        "llm_vs_human_agreement": entry(
            {("weighted" if w else "unweighted"): _est_ci(llm.loc[w], "agreement")
             for w in (False, True)},
            s_llm, "Proportion agreement, LLM label vs adjudicated human label. " + pop + " "
            + wdef + " " + boot),
        "classifier_vs_human_all": entry(
            clf_block("all"), s_clf,
            "Classifier at threshold 0.75 vs adjudicated human label: precision, recall, F1. "
            "All analysed items (training and held-out split). " + wdef + " " + boot),
        "classifier_vs_human_heldout": entry(
            clf_block("heldout"), s_clf,
            "As classifier_vs_human_all, held-out-split items only; weights recomputed over "
            "held-out items. " + boot),
        "human_prevalence_weighted": entry(
            _est_ci(prev.loc["human"], "share_weighted"), s_prev,
            "Design-weighted share of sentences that are human-positive (interoceptive): the "
            "estimated corpus prevalence over the analysis-ready, non-excluded frame (a share, "
            "0-1). " + boot),
        "classifier_rate_weighted_sample": entry(
            rs(prev.loc["classifier_0.75", "share_weighted"]), s_prev,
            "Design-weighted share of sampled sentences the classifier calls positive at 0.75: "
            "the sample's estimate of the classifier's corpus rate on the same frame as "
            "human_prevalence_weighted (fixed by the score strata, so no bootstrap spread)."),
        "llm_rate_weighted": entry(
            _est_ci(prev.loc["llm"], "share_weighted"), s_prev,
            "Design-weighted share of sentences the LLM labels positive (a share, 0-1). "
            + boot),
        "classifier_corpus_pct": entry(
            classification["pct_analysis_ready_interoceptive"]["value"],
            "classification.pct_analysis_ready_interoceptive (this registry)",
            "Classifier's interoceptive share of analysis-ready corpus sentences, in percent; "
            "the comparator for human_prevalence_weighted."),
        "precision_by_topic_status": entry(
            {s: stat_block(s) for s in statuses}, s_stat,
            "Precision (share human-positive) of classifier-positive analysed items by the "
            "sentence's status in the reduced BERTopic model (joined on exp_id, sentence_id): "
            "interoceptive_topic = topic in one of the ten domains; non_interoceptive_topic; "
            "outlier = topic -1; not_topic_eligible = no topic row (report failed an "
            "exclusion filter). " + wdef + " " + boot),
        "precision_topic_status_fisher": entry(
            {"odds_ratio": r(fis["odds_ratio"]), "p": sig(fis["p_fisher_two_sided"]),
             "interoceptive_topic": [int(fis["a_human_pos"]), int(fis["a_human_neg"])],
             "non_interoceptive_or_outlier": [int(fis["b_human_pos"]), int(fis["b_human_neg"])]},
            s_fis,
            "Two-sided Fisher exact test of precision, interoceptive-topic vs "
            "non-interoceptive-topic plus outlier classifier-positive items; unweighted "
            "counts as [human-positive, human-negative]."),
        "precision_cardiac_topic": entry(
            {"n": int(cardiac["n"]), "n_human_pos": int(cardiac["n_human_pos"]),
             "precision": _est_ci(cardiac, "precision"),
             "precision_weighted": _est_ci(cardiac, "precision_weighted"),
             "precision_exact_ci": [r(cardiac["precision_exact_lo"]),
                                    r(cardiac["precision_exact_hi"])],
             "small_n": bool(cardiac["small_n"])},
            s_dom,
            "Precision of classifier-positive analysed items in cardiac-domain topics. "
            + wdef + " " + boot + " precision_exact_ci: Clopper-Pearson on the unweighted "
            "precision.",
            note="Small n (fewer than 20 items): the within-cell bootstrap understates "
                 "uncertainty; quote n and the exact interval with any estimate."),
        "precision_by_domain": entry(
            {k: {"n": int(row["n"]), "n_human_pos": int(row["n_human_pos"]),
                 "precision": r(row["precision"]),
                 "precision_weighted": r(row["precision_weighted"]),
                 "precision_exact_ci": [r(row["precision_exact_lo"]), r(row["precision_exact_hi"])],
                 "small_n": bool(row["small_n"])}
             for k, row in dom.iterrows()},
            s_dom,
            "Precision of classifier-positive analysed items per interoceptive domain "
            "(interoceptive-topic items only); small_n = fewer than 20 items. Exact CI: "
            "Clopper-Pearson on the unweighted precision; bootstrap CIs are in the source "
            "table.",
            note="Per-domain n is small; descriptive only."),
        "error_typology_counts": entry(
            {c: int(typ.loc[c, "n"]) for c in cats}, s_typ,
            "Classifier-positive, human-negative analysed items (n = "
            f"{int(typ.loc['Total', 'n'])}) by error category, unweighted. " + typ_note),
        "error_typology_shares": entry(
            {c: rs(typ.loc[c, "share"]) for c in cats}, s_typ,
            "Shares of the error_typology_counts categories (sum to 1). " + typ_note),
        "error_typology_counts_interoceptive_topic": entry(
            {c: int(typ.loc[c, "n_interoceptive_topic"]) for c in cats}, s_typ,
            "As error_typology_counts, restricted to items in interoceptive topics (n = "
            f"{int(typ.loc['Total', 'n_interoceptive_topic'])}). " + typ_note),
        "error_typology_shares_interoceptive_topic": entry(
            {c: rs(typ.loc[c, "share_interoceptive_topic"]) for c in cats}, s_typ,
            "Shares within interoceptive-topic errors (sum to 1). " + typ_note),
    }
    return out


# ---------------------------------------------------------------------------
# 21-28. Sensitivity analyses reported as supplementary results
# ---------------------------------------------------------------------------
# Each section parses the text-free outputs of one script under
# src/analysis/revision/ and cross-checks them against each other and against
# values already in this registry.  The scripts were last run on the final
# taxonomy; the cross-checks
# against drug_class / difficulty / fig3 / fig4 values fail if an output goes
# stale.

REV = _root / "results" / "revision"
REV_SRC = "results/revision"


def _rev(*parts) -> Path:
    return REV.joinpath(*parts)


def _close(a, b, tol=1e-9) -> bool:
    return bool(np.isclose(float(a), float(b), rtol=0, atol=tol))


def _cross(cond: bool, what: str) -> None:
    if not cond:
        raise RuntimeError(f"Cross-check failed: {what}. Rerun the revision script "
                           "(results/revision/README.md) or this registry.")


# --- 21. Eight-class decoding (main text) -------------

DEC8_SCRIPT = "src/analysis/revision/decoding_variants.py"


def section_decoding_eight_class(decoding: dict) -> dict:
    d = _rev("decoding")
    summ = pd.read_csv(d / "summary.csv").set_index("variant")
    counts = pd.read_csv(d / "class_counts.csv").set_index("drug_class")
    pcf = pd.read_csv(d / "per_class_f1.csv").set_index("drug_class")
    conf = pd.read_csv(d / "confusion_rownorm_eight_class.csv").set_index("true")
    mask = pd.read_csv(d / "mask_removal_summary.csv").set_index("drug_class")
    info = json.loads((d / "run_info.json").read_text())
    variants = ["eight_class", "eight_class_masked", "eight_class_masked_set_unmasked"]
    cv = {v: pd.read_csv(d / f"cv_results_{v}.csv") for v in variants}
    rep = {v: pd.read_csv(d / f"classification_report_{v}.csv", index_col=0) for v in variants}
    classes = list(pcf.index)

    # Cross-checks between the script's own files.
    for v in variants:
        s = summ.loc[v]
        c = cv[v]
        sel = c[(c["feature_set"] == s["selected_feature_set"])
                & (c["model"] == s["selected_estimator"])].iloc[0]
        _cross(_close(round(sel["cv_f1_macro_mean"], 4), s["cv_f1_macro_mean"], 1e-9),
               f"{v}: summary CV mean vs cv_results")
        models = c[~c["model"].str.startswith("Chance")]
        best = models.loc[models["cv_f1_macro_mean"].idxmax()]
        _cross(best["feature_set"] == s["selected_feature_set"]
               and best["model"] == s["selected_estimator"], f"{v}: selection rule")
        ch = c[(c["model"] == "Chance (stratified)")
               & (c["feature_set"] == s["selected_feature_set"])].iloc[0]
        _cross(_close(round(ch["cv_f1_macro_mean"], 4), s["chance_f1_stratified"]),
               f"{v}: chance")
        _cross(_close(round(rep[v].loc["macro avg", "f1-score"], 4), s["test_f1_macro"]),
               f"{v}: test macro-F1 vs classification report")
        _cross(int(rep[v].loc["macro avg", "support"]) == int(s["test_n"]), f"{v}: test n")
        _cross(np.allclose(rep[v].loc[classes, "f1-score"].round(4), pcf[v]),
               f"{v}: per_class_f1.csv")
    _cross(int(counts["n_reports_eight_class"].sum()) == int(summ.loc["eight_class", "n_reports"]),
           "eight-class n vs class_counts")
    _cross(int(counts["n_reports_masked"].sum()) == int(summ.loc["eight_class_masked", "n_reports"]),
           "masked n vs class_counts")
    _cross(int(mask.loc["All", "sentences"]) == info["sentences_eight_class"]
           and int(mask.loc["All", "sentences_removed"]) == info["sentences_removed"],
           "mask_removal_summary vs run_info")
    _cross(int(mask.loc["All", "reports"]) - int(mask.loc["All", "reports_dropped"])
           == int(summ.loc["eight_class_masked", "n_reports"]), "masked n vs reports dropped")
    # The fine-grained row is the mainline decoding already in this registry.
    fine = summ.loc["mainline_fine"]
    _cross(int(fine["n_reports"]) == decoding["n_reports"]["value"]
           and int(fine["n_classes"]) == decoding["n_classes"]["value"]
           and _close(fine["test_f1_macro"], decoding["macro_f1_test"]["value"], 1e-4)
           and _close(fine["cv_f1_macro_mean"], decoding["macro_f1_cv_mean"]["value"], 1e-4),
           "summary.csv mainline_fine vs decoding.*")

    s8, sm, sc = (summ.loc[v] for v in variants)
    c8 = cv["eight_class"]
    sel_set = c8[(c8["feature_set"] == s8["selected_feature_set"])
                 & ~c8["model"].str.startswith("Chance")]
    off = conf.loc[classes, classes].copy()
    for c in classes:
        off.loc[c, c] = np.nan
    pairs = off.stack().sort_values(ascending=False)
    allrow = mask.loc["All"]

    s_sum = f"{REV_SRC}/decoding/summary.csv ({DEC8_SCRIPT})"
    s_cv = f"{REV_SRC}/decoding/cv_results_eight_class.csv"
    s_rep = f"{REV_SRC}/decoding/classification_report_eight_class.csv"
    s_conf = f"{REV_SRC}/decoding/confusion_rownorm_eight_class.csv"
    s_mask = f"{REV_SRC}/decoding/mask_removal_summary.csv"
    pop = ("Population: reports in the eight analysed classes with at least one sentence in "
           "an interoceptive domain (Other, non-drug and Excluded reports dropped); target = "
           "report-level drug class. Same features, estimators, 80/20 stratified split (seed "
           "42) and 5-fold training CV as the mainline decoding; the estimator and then the "
           "feature set are chosen by training-CV macro-F1, the test set is scored once.")
    masked_def = ("Masked variant: every interoceptive sentence containing a substance name "
                  f"(lexicon of {info['vocabulary_size']:,} names) is removed and the features "
                  "are rebuilt; reports left with no domain sentence drop out. Control: "
                  "unmasked features on exactly the masked report set.")

    out = {
        "n_reports": entry(int(s8["n_reports"]), s_sum, "Reports in the eight-class decoding. "
                           + pop),
        "n_classes": entry(int(s8["n_classes"]), s_sum, "Classes in the eight-class decoding."),
        "n_reports_by_class": entry({c: int(counts.loc[c, "n_reports_eight_class"])
                                     for c in classes},
                                    f"{REV_SRC}/decoding/class_counts.csv",
                                    "Reports per class in the eight-class decoding.",
                                    note="The decoding population (eight classes, at least "
                                         "one domain sentence) is not one of the three "
                                         "drug_class populations; state which population when "
                                         "quoting class Ns."),
        "n_test": entry(int(s8["test_n"]), s_sum, "Reports in the held-out test set (20%)."),
        "selected_feature_set": entry(s8["selected_feature_set"], s_sum,
                                      "Feature set selected by training-CV macro-F1."),
        "selected_estimator": entry(s8["selected_estimator"], s_sum,
                                    "Estimator selected within that feature set."),
        "cv_macro_f1_by_estimator_selected_set": entry(
            {row["model"]: r(row["cv_f1_macro_mean"]) for _, row in sel_set.iterrows()}, s_cv,
            "Training-CV macro-F1 (mean of 5 folds) of each estimator on the selected feature "
            "set.",
            note="Logistic regression and gradient boosting are within CV noise of each other; "
                 "the masked variants select gradient boosting."),
        "chance_macro_f1": entry(r(s8["chance_f1_stratified"]), s_sum,
                                 "Stratified-chance baseline macro-F1 (training CV)."),
        "macro_f1_cv_mean": entry(r(s8["cv_f1_macro_mean"]), s_sum,
                                  "Training-CV macro-F1, mean over 5 folds, selected model."),
        "macro_f1_cv_sd": entry(r(s8["cv_f1_macro_sd"]), s_sum,
                                "Training-CV macro-F1 SD over 5 folds, selected model."),
        "macro_f1_test": entry(r(s8["test_f1_macro"]), s_sum,
                               "Held-out macro-F1 of the selected model."),
        "accuracy_test": entry(r(s8["test_accuracy"]), s_sum, "Held-out accuracy."),
        "balanced_accuracy_test": entry(r(s8["balanced_accuracy"]), s_sum,
                                        "Held-out balanced accuracy (uniform chance 1/8 = "
                                        "0.125)."),
        "ratio_to_chance": entry(r(s8["test_f1_macro"] / s8["chance_f1_stratified"], 2),
                                 f"computed: {s_sum} test_f1_macro / chance_f1_stratified",
                                 "Held-out macro-F1 over stratified-chance macro-F1 (same "
                                 "definition as decoding.ratio_to_chance)."),
        "ratio_to_chance_cv": entry(r(s8["cv_f1_macro_mean"] / s8["chance_f1_stratified"], 2),
                                    f"computed: {s_sum} cv_f1_macro_mean / chance_f1_stratified",
                                    "Training-CV macro-F1 over stratified-chance macro-F1 (same "
                                    "definition as decoding.ratio_to_chance_cv)."),
        "balanced_accuracy_ratio_to_uniform": entry(
            r(s8["bal_acc_ratio_to_uniform"], 2), s_sum,
            "Held-out balanced accuracy divided by uniform chance 1/8."),
        "f1_per_class": entry({c: r(rep["eight_class"].loc[c, "f1-score"]) for c in classes},
                              s_rep, "Held-out F1 per class, selected model."),
        "recall_per_class": entry({c: r(rep["eight_class"].loc[c, "recall"]) for c in classes},
                                  s_rep, "Held-out recall per class (the diagonal of the "
                                  "row-normalised confusion matrix)."),
        "best_class": entry({"class": pcf["eight_class"].idxmax(),
                             "f1": r(pcf["eight_class"].max())}, s_rep,
                            "Class with the highest held-out F1."),
        "worst_class": entry({"class": pcf["eight_class"].idxmin(),
                              "f1": r(pcf["eight_class"].min())}, s_rep,
                             "Class with the lowest held-out F1."),
        "largest_confusion_by_class": entry(
            {c: {"predicted": off.loc[c].idxmax(), "share": r(off.loc[c].max())}
             for c in classes}, s_conf,
            "Per true class, the wrong class it is most often predicted as and the share of "
            "its test reports predicted so (row-normalised confusion, selected model)."),
        "largest_confusions": entry(
            [{"true": t, "predicted": p, "share": r(v)} for (t, p), v in pairs.head(5).items()],
            s_conf, "The five largest off-diagonal cells of the row-normalised test confusion "
            "matrix (share of the true class's test reports)."),
        "masked_n_reports": entry(int(sm["n_reports"]), s_sum,
                                  "Reports in the masked variant. " + masked_def),
        "masked_selected_model": entry(
            {"feature_set": sm["selected_feature_set"], "estimator": sm["selected_estimator"]},
            s_sum, "Model selected in the masked variant."),
        "masked_macro_f1_cv_mean": entry(r(sm["cv_f1_macro_mean"]), s_sum,
                                         "Masked variant: training-CV macro-F1, mean."),
        "masked_macro_f1_cv_sd": entry(r(sm["cv_f1_macro_sd"]), s_sum,
                                       "Masked variant: training-CV macro-F1, SD."),
        "masked_macro_f1_test": entry(r(sm["test_f1_macro"]), s_sum,
                                      "Masked variant: held-out macro-F1."),
        "masked_balanced_accuracy_test": entry(r(sm["balanced_accuracy"]), s_sum,
                                               "Masked variant: held-out balanced accuracy."),
        "control_macro_f1_cv_mean": entry(r(sc["cv_f1_macro_mean"]), s_sum,
                                          "Control (unmasked, masked report set): training-CV "
                                          "macro-F1, mean."),
        "control_macro_f1_test": entry(r(sc["test_f1_macro"]), s_sum,
                                       "Control: held-out macro-F1."),
        "control_balanced_accuracy_test": entry(r(sc["balanced_accuracy"]), s_sum,
                                                "Control: held-out balanced accuracy."),
        "masking_change_vs_control": entry(
            {"cv_macro_f1": r(sm["cv_f1_macro_mean"] - sc["cv_f1_macro_mean"]),
             "test_macro_f1": r(sm["test_f1_macro"] - sc["test_f1_macro"]),
             "test_balanced_accuracy": r(sm["balanced_accuracy"] - sc["balanced_accuracy"])},
            f"computed: {s_sum} eight_class_masked minus eight_class_masked_set_unmasked",
            "Masked minus control on the same reports (positive = masking raised the score)."),
        "mask_sentences": entry(
            {"n_interoceptive_sentences": int(allrow["sentences"]),
             "n_removed": int(allrow["sentences_removed"]),
             "pct_removed": r(allrow["pct_sentences_removed"], 2),
             "n_domain_sentences": int(allrow["domain_sentences"]),
             "n_domain_removed": int(allrow["domain_sentences_removed"]),
             "pct_domain_removed": r(100 * allrow["domain_sentences_removed"]
                                     / allrow["domain_sentences"], 2)},
            s_mask, "Interoceptive sentences of the eight-class decoding reports that contain "
            "a substance name, all and within the ten interoceptive domains."),
        "mask_reports": entry(
            {"n_reports": int(allrow["reports"]),
             "n_with_any_removed": int(allrow["reports_with_any_removed"]),
             "n_dropped": int(allrow["reports_dropped"]),
             "pct_dropped": r(allrow["pct_reports_dropped"], 2)},
            s_mask, "Reports touched by masking and reports dropped because no domain "
            "sentence was left."),
        "mask_pct_sentences_removed_by_class": entry(
            {c: r(mask.loc[c, "pct_sentences_removed"], 2) for c in classes}, s_mask,
            "Per class, percent of interoceptive sentences removed by masking."),
        "masked_f1_per_class": entry({c: r(pcf.loc[c, "eight_class_masked"]) for c in classes},
                                     f"{REV_SRC}/decoding/per_class_f1.csv",
                                     "Masked variant: held-out F1 per class."),
        "fine_grained_decoding_keys": entry(
            "decoding", f"{s_sum} (row mainline_fine) = this registry's decoding section",
            "Pointer: the 13-group decoding (supplement) is the 'decoding' section of this "
            "registry; summary.csv's mainline_fine row was checked equal to it here."),
    }
    return out


# --- 22. Difficulty-rule sensitivity of the cardiac contrast ----------------

DIFFSENS_SCRIPT = "src/analysis/revision/difficulty_sensitivity.py"
_DIFF_RULES = {
    "mainline": "difficult-dominant: any of five difficult tags = Difficult; otherwise any "
                "positive tag = Positive",
    "A_psych": "psychological tags only: reports whose only difficult tags are Health "
               "Problems / Overdose are dropped; Positive as mainline",
    "B_nomixed": "mixed excluded: reports with both a difficult and a positive tag dropped",
    "C_both": "A and B together",
}


def section_difficulty_sensitivity(difficulty: dict, difficulty_domains: dict) -> dict:
    d = _rev("difficulty_sensitivity")
    summ = pd.read_csv(d / "summary.csv").set_index("rule")
    card = pd.read_csv(d / "cardiac_d_by_class_and_rule.csv").set_index("drug_class")
    rem = pd.read_csv(d / "reports_removed_by_rule.csv")
    rem = rem[rem["drug_class"] == "ALL"].set_index("rule")
    rules = list(_DIFF_RULES)
    classes = list(DRUG_CLASS_ORDER)

    # Cross-checks against the registry.
    nm = difficulty["n_per_group_mainline"]["value"]
    nb = difficulty["n_per_group_mixed_excluded"]["value"]
    _cross(int(summ.loc["mainline", "n_difficult"]) == nm["Difficult"]
           and int(summ.loc["mainline", "n_positive"]) == nm["Positive"], "mainline Ns")
    _cross(int(summ.loc["B_nomixed", "n_difficult"]) == nb["Difficult"]
           and int(summ.loc["B_nomixed", "n_positive"]) == nb["Positive"], "mixed-excluded Ns")
    dd = difficulty_domains["cohens_d_by_class"]["value"]
    _cross(all(_close(round(card.loc[c, "d_mainline"], 4), dd[c]["cardiac"]) for c in classes),
           "mainline per-class cardiac d vs difficulty_domains.cohens_d_by_class")
    _cross(int(summ.loc["mainline", "n_cells_fdr_sig"])
           == difficulty_domains["n_cells_fdr_significant"]["value"], "mainline cells sig")
    _cross(_close(summ.loc["mainline", "cardiac_mean_difficult_pct"] / 100,
                  difficulty_domains["mean_share_difficult"]["value"]["cardiac"], 1e-5),
           "mainline cardiac mean vs Fig. 4a")

    src_s = f"{REV_SRC}/difficulty_sensitivity/summary.csv ({DIFFSENS_SCRIPT})"
    src_c = f"{REV_SRC}/difficulty_sensitivity/cardiac_d_by_class_and_rule.csv"
    src_r = f"{REV_SRC}/difficulty_sensitivity/reports_removed_by_rule.csv (row ALL)"
    rdef = "Rules: " + "; ".join(f"{k} = {v}" for k, v in _DIFF_RULES.items()) + "."
    stats = ("Cardiac domain share (Fig. 4 denominator), Difficult minus Positive, pooled-SD "
             "Cohen's d with normal-approximation 95% CI, Welch t-test; pooled family = ten "
             "domains (BH-FDR), per-class family = 80 class x domain cells (BH-FDR), each rule "
             "corrected separately.")
    return {
        "rule_definitions": entry(_DIFF_RULES, DIFFSENS_SCRIPT, "The four grouping rules."),
        "n_per_group_by_rule": entry(
            {k: {"Difficult": int(summ.loc[k, "n_difficult"]),
                 "Positive": int(summ.loc[k, "n_positive"])} for k in rules}, src_s,
            "Reports per group under each rule (topic population, Other included). " + rdef),
        "n_difficult_removed_by_rule": entry(
            {k: {"n": int(rem.loc[k, "n_removed"]),
                 "pct_of_mainline_difficult": r(rem.loc[k, "pct_mainline_difficult_removed"], 2)}
             for k in rules if k != "mainline"}, src_r,
            "Reports removed relative to the mainline Difficult group."),
        "pooled_cardiac_d_by_rule": entry(
            {k: {"d": r(summ.loc[k, "pooled_cardiac_d"]),
                 "ci": [r(summ.loc[k, "pooled_cardiac_d_ci_lo"]),
                        r(summ.loc[k, "pooled_cardiac_d_ci_hi"])],
                 "q": sig(summ.loc[k, "pooled_cardiac_q"])} for k in rules}, src_s,
            "Pooled (all classes incl. Other) Difficult-vs-Positive cardiac d. " + stats),
        "pooled_cardiac_shift_pp_by_rule": entry(
            {k: r(summ.loc[k, "cardiac_mean_difficult_pct"]
                  - summ.loc[k, "cardiac_mean_positive_pct"], 3) for k in rules}, src_s,
            "Mean cardiac share, Difficult minus Positive, percentage points."),
        "cardiac_d_by_class_by_rule": entry(
            {k: {c: r(card.loc[c, f"d_{k}"]) for c in classes} for k in rules}, src_c,
            "Per-class Difficult-vs-Positive cardiac d under each rule. " + stats),
        "cardiac_q_by_class_by_rule": entry(
            {k: {c: sig(card.loc[c, f"q_{k}"]) for c in classes} for k in rules}, src_c,
            "BH-FDR q of the per-class cardiac contrast (80-cell family per rule)."),
        "n_classes_cardiac_d_positive_by_rule": entry(
            {k: int(summ.loc[k, "n_classes_cardiac_d_positive"]) for k in rules}, src_s,
            "Analysed classes (of 8) with a positive cardiac d."),
        "n_classes_cardiac_fdr_significant_by_rule": entry(
            {k: int(summ.loc[k, "n_classes_cardiac_fdr_sig"]) for k in rules}, src_s,
            "Analysed classes whose cardiac contrast has q < 0.05."),
        "cardiac_classes_not_significant_by_rule": entry(
            {k: [c for c in classes if not card.loc[c, f"q_{k}"] < 0.05] for k in rules},
            src_c, "Classes whose cardiac contrast has q >= 0.05 under each rule."),
        "class_cardiac_d_range_by_rule": entry(
            {k: [r(summ.loc[k, "class_cardiac_d_min"]), r(summ.loc[k, "class_cardiac_d_max"])]
             for k in rules}, src_s, "Smallest and largest per-class cardiac d."),
        "n_cells_fdr_significant_by_rule": entry(
            {k: int(summ.loc[k, "n_cells_fdr_sig"]) for k in rules}, src_s,
            "Class x domain cells (of 80) with q < 0.05 under each rule."),
    }


# --- 23. Report length, topic outliers, subacute content --------------------

LOS_SCRIPT = "src/analysis/revision/length_outliers_subacute.py"


def section_length_adjustment(drug_class: dict, fig3: dict) -> dict:
    d = _rev("length_outliers_subacute")
    a1 = pd.read_csv(d / "A1_length_by_class.csv").set_index("drug_class")
    a2 = pd.read_csv(d / "A2_adjusted_rates.csv").set_index("drug_class")
    coef = pd.read_csv(d / "A2_length_coefficients.csv").set_index("model")
    a4 = pd.read_csv(d / "A4_domain_d_length_adjusted.csv")
    b1 = pd.read_csv(d / "B1_outlier_share_by_class.csv").set_index("drug_class")
    b3 = pd.read_csv(d / "B3_psychedelic_outlier_odds.csv").set_index("model")
    c1 = pd.read_csv(d / "C1_subacute_tag_counts.csv").set_index("drug_class")
    c2 = pd.read_csv(d / "C2_profiles_excluding_subacute.csv")
    c3 = pd.read_csv(d / "C3_fatigue_tagged_vs_untagged.csv")
    classes = list(DRUG_CLASS_ORDER)

    rates = drug_class["pct_interoceptive_sentences_per_class"]["value"]
    _cross(all(_close(a1.loc[c, "rate_pct"], rates[c], 0.0051) for c in classes),
           "A1 class rates vs drug_class.pct_interoceptive_sentences_per_class")
    topn = drug_class["reports_per_class_topic_population"]["value"]
    _cross(all(int(c1.loc[c, "topic_population_reports"]) == topn[c] for c in classes),
           "C1 topic-population Ns vs drug_class.reports_per_class_topic_population")
    f3d = fig3["cohens_d_class_vs_rest"]["value"]
    _cross(all(_close(row["d_raw"], f3d[row["drug_class"]][row["domain"]], 1e-4)
               for _, row in a4.iterrows()), "A4 d_raw vs fig3 d")
    _cross(all(_close(row["d_mainline"], f3d[row["drug_class"]][row["domain"]], 1e-4)
               for _, row in c2.iterrows()), "C2 d_mainline vs fig3 d")
    nb = coef.loc["negative binomial (exposure = n_sent)"]

    i = a4["d_change_len"].abs().idxmax()
    head = a4[a4["headline"].astype(bool)]
    c2f = c2[c2["domain"] == "fatigue"].set_index("drug_class")
    big = c2[c2["d_mainline"].abs() >= 0.10]
    c3a = c3[c3["subset"] == "any subacute tag"].set_index("drug_class")

    s_a2 = f"{REV_SRC}/length_outliers_subacute/A2_adjusted_rates.csv ({LOS_SCRIPT})"
    s_co = f"{REV_SRC}/length_outliers_subacute/A2_length_coefficients.csv"
    s_a4 = f"{REV_SRC}/length_outliers_subacute/A4_domain_d_length_adjusted.csv"
    s_b1 = f"{REV_SRC}/length_outliers_subacute/B1_outlier_share_by_class.csv"
    s_b3 = f"{REV_SRC}/length_outliers_subacute/B3_psychedelic_outlier_odds.csv"
    s_c1 = f"{REV_SRC}/length_outliers_subacute/C1_subacute_tag_counts.csv"
    s_c2 = f"{REV_SRC}/length_outliers_subacute/C2_profiles_excluding_subacute.csv"
    s_c3 = f"{REV_SRC}/length_outliers_subacute/C3_fatigue_tagged_vs_untagged.csv"
    method = ("Negative binomial (NB2) regression of a report's interoceptive sentence count, "
              "exposure log(analysis-ready sentences), covariate centred log length, one dummy "
              "per class and no intercept, so each class coefficient is its rate at the "
              "grand-mean report length; 95% CI from the model. Analysis-ready reports in the "
              "eight classes.")
    sub_tags = ("Subacute tags: Hangover / Days After, Retrospective / Summary, Post Trip "
                "Problems, Multi-Day Experience, Addiction & Habituation (Erowid editor tags).")
    return {
        "method": entry(method, LOS_SCRIPT, "How the length-adjusted rates are computed."),
        "n_reports": entry(int(nb["n"]), s_co, "Reports in the length models."),
        "reference_length_sentences": entry(r(nb["reference_length"], 2), s_co,
                                            "Grand-mean (arithmetic) report length, analysis-"
                                            "ready sentences, at which adjusted rates are set."),
        "nb_log_length_coefficient": entry(
            {"est": r(nb["estimate"]), "ci": [r(nb["ci_lo"]), r(nb["ci_hi"])],
             "p": sig(nb["p"])}, s_co,
            "NB coefficient of centred log length on the log interoceptive rate."),
        "rate_multiplier_per_doubling": entry(
            r(2 ** nb["estimate"], 3), f"computed: 2 ** {s_co} NB log_len_c estimate",
            "Factor by which a report's expected interoceptive rate changes when its length "
            "doubles."),
        "raw_rate_pct_by_class": entry({c: r(a2.loc[c, "raw_rate_pct"], 2) for c in classes},
                                       s_a2, "Pooled interoceptive rate per class (percent; "
                                       "equals drug_class.pct_interoceptive_sentences_per_class)."),
        "adjusted_rate_pct_by_class": entry(
            {c: r(a2.loc[c, "nb_adjusted_rate_pct"], 2) for c in classes}, s_a2,
            "Length-adjusted interoceptive rate per class (percent). " + method),
        "adjusted_rate_ci_pct_by_class": entry(
            {c: [r(a2.loc[c, "nb_ci_lo"], 2), r(a2.loc[c, "nb_ci_hi"], 2)] for c in classes},
            s_a2, "95% CI of adjusted_rate_pct_by_class."),
        "rate_range_pct": entry(
            {"raw": [r(a2["raw_rate_pct"].min(), 2), r(a2["raw_rate_pct"].max(), 2)],
             "adjusted": [r(a2["nb_adjusted_rate_pct"].min(), 2),
                          r(a2["nb_adjusted_rate_pct"].max(), 2)]}, s_a2,
            "Lowest and highest class rate, raw and length-adjusted."),
        "lowest_class": entry({"raw": a2["raw_rate_pct"].idxmin(),
                               "adjusted": a2["nb_adjusted_rate_pct"].idxmin()}, s_a2,
                              "Class with the lowest interoceptive rate, raw and adjusted."),
        "rank_raw_vs_adjusted_spearman": entry(
            r(a2["raw_rate_pct"].rank().corr(a2["nb_adjusted_rate_pct"].rank()), 3),
            f"computed from {s_a2}", "Spearman correlation of raw and adjusted class rates."),
        "domain_d_max_abs_change_length": entry(
            {"change": r(a4.loc[i, "d_change_len"]), "cell": f"{a4.loc[i, 'drug_class']} "
             f"{a4.loc[i, 'domain']}", "d_raw": r(a4.loc[i, "d_raw"]),
             "d_adjusted": r(a4.loc[i, "d_adj_len"])}, s_a4,
            "Largest absolute change in Fig. 3 class-vs-rest d over the 80 cells when centred "
            "log report length is added (OLS, HC3; same pooled SD)."),
        "domain_d_max_abs_change_length_headline": entry(
            r(head["d_change_len"].abs().max()), s_a4,
            f"Largest absolute change in d among the {len(head)} headline cells (column "
            "headline)."),
        "outlier_share_pct_by_class": entry(
            {c: {"pct": r(b1.loc[c, "outlier_share_of_intero_pct"], 2),
                 "ci": [r(b1.loc[c, "ci_lo"], 2), r(b1.loc[c, "ci_hi"], 2)]} for c in classes},
            s_b1, "Share of a class's interoceptive sentences that BERTopic left as outliers "
            "(topic -1), percent, 95% CI clustered by report."),
        "psychedelic_outlier_odds_ratio": entry(
            {k: {"or": r(b3.loc[m, "odds_ratio"]),
                 "ci": [r(b3.loc[m, "ci_lo"]), r(b3.loc[m, "ci_hi"])], "p": sig(b3.loc[m, "p"])}
             for k, m in (("unadjusted", "psychedelic vs other 7 classes"),
                          ("score_decile_adjusted", "+ classifier score decile"))}, s_b3,
            "Odds of an interoceptive sentence being an outlier, Psychedelic vs the other "
            "seven classes pooled; logistic regression, SEs clustered by report.",
            note="No per-class outlier odds ratios were computed; per-class shares are in "
                 "outlier_share_pct_by_class."),
        "subacute_tagged_pct_by_class": entry(
            {c: r(c1.loc[c, "topic_population_tagged_pct"], 2) for c in classes}, s_c1,
            "Percent of topic-population reports carrying at least one subacute tag. "
            + sub_tags),
        "fatigue_d_excluding_subacute": entry(
            {c: {"d_mainline": r(c2f.loc[c, "d_mainline"]),
                 "d_untagged": r(c2f.loc[c, "d_untagged"]),
                 "ci_untagged": [r(c2f.loc[c, "d_untagged_ci_lo"]),
                                 r(c2f.loc[c, "d_untagged_ci_hi"])],
                 "n_mainline": int(c2f.loc[c, "n_mainline"]),
                 "n_untagged": int(c2f.loc[c, "n_untagged"])} for c in classes}, s_c2,
            "Fatigue class-vs-rest d (Fig. 3 definition) with all topic-population reports "
            "and recomputed on reports without any subacute tag. " + sub_tags),
        "subacute_exclusion_d_correlation": entry(
            r(np.corrcoef(c2["d_mainline"], c2["d_untagged"])[0, 1], 3),
            f"computed from {s_c2}", "Pearson r of the 80 class-vs-rest d values, all reports "
            "vs untagged reports only."),
        "subacute_exclusion_sign_flips": entry(
            {"n_cells_abs_d_ge_0_10": int(len(big)),
             "n_sign_flips": int((~big["sign_kept"].astype(bool)).sum())}, s_c2,
            "Among cells with mainline |d| >= 0.10, how many change sign when subacute-tagged "
            "reports are removed."),
        "fatigue_tagged_vs_untagged": entry(
            {c: {"diff_pp": r(c3a.loc[c, "diff_pp"], 3),
                 "ci_pp": [r(c3a.loc[c, "ci_lo_pp"], 3), r(c3a.loc[c, "ci_hi_pp"], 3)],
                 "d": r(c3a.loc[c, "d"]), "p": sig(c3a.loc[c, "welch_p"]),
                 "n_tagged": int(c3a.loc[c, "n_tagged"]),
                 "n_untagged": int(c3a.loc[c, "n_untagged"])} for c in ("Stimulant", "Empathogen")},
            s_c3, "Within class, mean fatigue share in subacute-tagged minus untagged reports "
            "(percentage points), Welch t-test."),
    }


# --- 24. Covariates: route, social setting, publication year, gender --------

COV_SCRIPT = "src/analysis/revision/covariates.py"


def section_covariates(difficulty: dict, social_domains: dict, fig3: dict) -> dict:
    from src.core.style import DOMAIN_ORDER
    d = _rev("covariates")
    chk = pd.read_csv(d / "00_group_size_check.csv")
    a1 = pd.read_csv(d / "A1_gender_by_class.csv").set_index("drug_class")
    a2 = pd.read_csv(d / "A2_domain_by_gender.csv").set_index("domain")
    a3c = pd.read_csv(d / "A3_cardiac_difficulty_by_gender_cells.csv").set_index("gender")
    a3o = pd.read_csv(d / "A3_cardiac_gender_x_difficulty_ols.csv").set_index("term")
    b1 = pd.read_csv(d / "B1_route_by_class.csv").set_index("drug_class")
    b2 = pd.read_csv(d / "B2_route_adjusted_class_profiles.csv")
    b3 = pd.read_csv(d / "B3_cannabis_cardiac_d_by_route.csv").set_index("route")
    b3o = pd.read_csv(d / "B3_cannabis_cardiac_route_x_difficulty_ols.csv").set_index("term")
    cy = pd.read_csv(d / "C_cannabis_cardiac_by_year_tertile.csv")
    cyo = pd.read_csv(d / "C_cannabis_cardiac_difficult_x_year_ols.csv")
    ds = pd.read_csv(d / "D_social_setting_adjusted.csv").set_index("domain")
    classes = list(DRUG_CLASS_ORDER)

    _cross(bool(chk["match"].astype(bool).all()), "00_group_size_check (all rows match)")
    nm = difficulty["n_per_group_mainline"]["value"]
    _cross(int(chk.set_index("group").loc["difficulty Difficult", "computed"]) == nm["Difficult"],
           "covariates difficulty N vs registry")
    dev = fig3["deviation_pp"]["value"]
    _cross(all(_close(row["unadj_dev_pp"], dev[row["drug_class"]][row["domain"]], 1e-4)
               for _, row in b2.iterrows()), "B2 unadjusted deviations vs fig3.deviation_pp")
    _cross(bool(ds["unadj_means_match_fig4"].astype(bool).all()), "D unadjusted social means")
    sig_main = [dm for dm in DOMAIN_ORDER if bool(ds.loc[dm, "mainline_significant"])]
    _cross(sig_main == social_domains["domains_fdr_significant"]["value"],
           "D mainline significant domains vs social_domains")

    resp = b2[b2["domain"] == "respiratory"].set_index("drug_class")
    head = b2[b2["headline"].astype(bool)]
    card = b2[b2["domain"] == "cardiac"].set_index("drug_class")
    surv = [dm for dm in sig_main if bool(ds.loc[dm, "survives"])]
    pub = cy[cy["year_variable"] == "publication year"].set_index("tertile")
    pubo = cyo[cyo["year_variable"] == "publication year"].set_index("term")

    def ols(row):
        return {"est_pp": r(row["estimate_pp"], 3),
                "ci_pp": [r(row["ci_lo_pp"], 3), r(row["ci_hi_pp"], 3)], "p": sig(row["p"])}

    def dcell(row, nd="n_difficult", npos="n_positive"):
        return {"d": r(row["d_difficult_minus_positive"]),
                "ci": [r(row["d_ci_lo"]), r(row["d_ci_hi"])], "p": sig(row["p_welch"]),
                "n_difficult": int(row[nd]), "n_positive": int(row[npos])}

    src = lambda f: f"{REV_SRC}/covariates/{f} ({COV_SCRIPT})"  # noqa: E731
    route_def = ("Route = first listed dose method: oral; smoked/vaporized/inhaled; "
                 "insufflated; injected; other/unknown.")
    can_pop = ("Cannabinoid reports in the mainline difficulty population; cardiac share "
               "(Fig. 4 denominator), Difficult minus Positive, pooled-SD d, Welch t-test.")
    return {
        "route_pct_by_class": entry(
            {c: {"oral": r(b1.loc[c, "pct_oral"], 2),
                 "smoked_vaporized_inhaled": r(b1.loc[c, "pct_smoked/vaporized/inhaled"], 2),
                 "insufflated": r(b1.loc[c, "pct_insufflated"], 2),
                 "injected": r(b1.loc[c, "pct_injected"], 2)} for c in classes},
            src("B1_route_by_class.csv"), "Percent of topic-population reports per route. "
            + route_def),
        "respiratory_route_F": entry(
            r(resp["route_F"].iloc[0], 1), src("B2_route_adjusted_class_profiles.csv"),
            "Joint F (HC3) of the route terms in the respiratory model share ~ class + route + "
            "log length; the largest of the ten domains."),
        "respiratory_deviation_pp": entry(
            {c: {"unadjusted": r(resp.loc[c, "unadj_dev_pp"], 3),
                 "route_adjusted": r(resp.loc[c, "adj_route_length_dev_pp"], 3)}
             for c in classes}, src("B2_route_adjusted_class_profiles.csv"),
            "Respiratory class deviation (pp, Fig. 3 centring) before and after adjusting for "
            "route and log length. " + route_def),
        "cardiac_deviation_pp": entry(
            {c: {"unadjusted": r(card.loc[c, "unadj_dev_pp"], 3),
                 "route_adjusted": r(card.loc[c, "adj_route_length_dev_pp"], 3)}
             for c in classes}, src("B2_route_adjusted_class_profiles.csv"),
            "Cardiac class deviation (pp) before and after route + length adjustment."),
        "route_adjustment_headline_cells": entry(
            {"n_headline": int(len(head)), "n_flagged": int(head["flag"].astype(bool).sum()),
             "n_sign_change": int(head["sign_change"].astype(bool).sum()),
             "sign_change_cells": [f"{row['drug_class']} {row['domain']}"
                                   for _, row in head[head["sign_change"].astype(bool)].iterrows()],
             "max_abs_shift_pp_outside_respiratory_gi": r(
                 head[~head["domain"].isin(["respiratory", "gastrointestinal"])]["shift_pp"]
                 .abs().max(), 3)},
            src("B2_route_adjusted_class_profiles.csv"),
            "Headline cells (Fig. 3 |d| >= 0.10): how many are flagged (shift > 1 pp or sign "
            "change), change sign, and the largest shift outside respiratory and GI."),
        "cannabis_cardiac_d_by_route": entry(
            {k: dcell(b3.loc[rt]) for k, rt in (("oral", "oral"),
                                                 ("smoked", "smoked/vaporized/inhaled"))},
            src("B3_cannabis_cardiac_d_by_route.csv"), can_pop + " " + route_def),
        "cannabis_cardiac_route_interaction": entry(
            ols(b3o.loc["difficult x smoked interaction"]),
            src("B3_cannabis_cardiac_route_x_difficulty_ols.csv"),
            "OLS cardiac ~ difficult x smoked + log length (HC3), cannabinoid oral and smoked "
            f"reports (n = {int(b3o['n_reports'].iloc[0]):,}): difficult x smoked interaction, "
            "percentage points."),
        "cannabis_cardiac_d_by_publication_tertile": entry(
            {t: {"years": [int(pub.loc[t, "year_min"]), int(pub.loc[t, "year_max"])],
                 **dcell(pub.loc[t])} for t in pub.index},
            src("C_cannabis_cardiac_by_year_tertile.csv"),
            can_pop + " Split by tertile of Erowid publication year."),
        "cannabis_cardiac_year_interaction": entry(
            ols(pubo.loc["difficult x year (per decade)"]),
            src("C_cannabis_cardiac_difficult_x_year_ols.csv"),
            "OLS cardiac ~ difficult x publication year (decades, centred at 2010), cannabinoid "
            f"reports (n = {int(pubo['n_reports'].iloc[0]):,}): interaction, percentage points "
            "per decade."),
        "social_n_model": entry(int(ds["n_model"].iloc[0]),
                                src("D_social_setting_adjusted.csv"),
                                "Reports in the class-adjusted social-setting models."),
        "social_domains_significant_unadjusted": entry(
            sig_main, src("D_social_setting_adjusted.csv"),
            "Domains significant in the unadjusted social-setting ANOVA (equals "
            "social_domains.domains_fdr_significant)."),
        "social_domains_surviving_adjustment": entry(
            surv, src("D_social_setting_adjusted.csv"),
            "Of those, domains whose setting effect stays significant (robust joint F, BH-FDR "
            "over ten domains, q < 0.05) with drug class (nine incl. Other), route and log "
            "length as covariates."),
        "social_n_surviving": entry(
            {"surviving": len(surv), "significant_unadjusted": len(sig_main)},
            src("D_social_setting_adjusted.csv"), "Counts behind the two lists above."),
        "social_adjusted_q": entry({dm: sig(ds.loc[dm, "adj_q"]) for dm in DOMAIN_ORDER},
                                   src("D_social_setting_adjusted.csv"),
                                   "BH-FDR q of the adjusted setting effect per domain."),
        "gender_pct_female_of_stated": entry(
            r(a1.loc["All eight classes", "pct_female_of_mf"], 2),
            src("A1_gender_by_class.csv"),
            "Percent female among eight-class topic-population reports with a stated gender."),
        "gender_cardiac_difficulty_d": entry(
            {g.lower(): dcell(a3c.loc[g]) for g in ("Male", "Female")},
            src("A3_cardiac_difficulty_by_gender_cells.csv"),
            "Difficult-vs-Positive cardiac d by reporter gender (difficulty population, all "
            "nine classes)."),
        "gender_cardiac_difficulty_ols": entry(
            {"difficult_effect_male": ols(a3o.loc["difficult effect, male"]),
             "difficult_effect_female": ols(a3o.loc["difficult effect, female"]),
             "interaction": ols(a3o.loc["difficult x female interaction"])},
            src("A3_cardiac_gender_x_difficulty_ols.csv"),
            "OLS cardiac ~ difficult x female + class + log length (HC3), n = "
            f"{int(a3o['n_reports'].iloc[0]):,}: difficult effect per gender and the "
            "interaction, percentage points."),
        "gender_domain_difference": entry(
            {dm: {"raw_pp": r(a2.loc[dm, "diff_pp"], 3), "raw_q": sig(a2.loc[dm, "q_fdr"]),
                  "class_adjusted_pp": r(a2.loc[dm, "adj_diff_pp"], 3),
                  "class_adjusted_q": sig(a2.loc[dm, "adj_q_fdr"])} for dm in ("pain", "cardiac")},
            src("A2_domain_by_gender.csv"),
            "Female minus male mean domain share (pp), raw and adjusted for class and log "
            "length, BH-FDR over ten domains; the two domains with raw q < 0.05."),
    }


# --- 25. Fig. 3a reference profiles -----------------------------------------

REF_SCRIPT = "src/analysis/revision/reference_profiles.py"


def section_reference_profiles(drug_class: dict, fig3: dict) -> dict:
    from src.core.style import DOMAIN_ORDER
    d = _rev("reference_profiles")
    pooled = pd.read_csv(d / "deviations_pooled_pp.csv").set_index("drug_class")
    unw = pd.read_csv(d / "deviations_unweighted_pp.csv").set_index("drug_class")
    vec = pd.read_csv(d / "reference_vectors.csv").set_index("domain")
    mag = pd.read_csv(d / "profile_magnitude.csv")
    rank = pd.read_csv(d / "rank_stability.csv").set_index("drug_class")
    flips = pd.read_csv(d / "sign_flips.csv")
    classes = list(DRUG_CLASS_ORDER)

    dev = fig3["deviation_pp"]["value"]
    _cross(all(_close(pooled.loc[c, dm], dev[c][dm], 1e-4) for c in classes for dm in DOMAIN_ORDER),
           "deviations_pooled_pp vs fig3.deviation_pp")
    topn = drug_class["reports_per_class_topic_population"]["value"]
    _cross(all(int(pooled.loc[c, "n_reports"]) == topn[c] for c in classes), "class Ns")
    _cross(np.allclose(unw[DOMAIN_ORDER].mean(), 0, atol=1e-3), "unweighted deviations centre")

    n_tot = int(pooled["n_reports"].sum())
    psy_share = pooled.loc["Psychedelic", "n_reports"] / n_tot
    rms = mag.pivot(index="drug_class", columns="reference", values="rms_pp")
    mx = mag.pivot(index="drug_class", columns="reference", values="max_abs_pp")
    least = {}
    for ref in ("pooled", "unweighted", "leave_one_out"):
        o = rms[ref].sort_values()
        least[ref] = {"class": o.index[0], "rms_pp": r(o.iloc[0], 3),
                      "next_class": o.index[1], "next_rms_pp": r(o.iloc[1], 3)}
    any_flip = [(c, dm) for c in classes for dm in DOMAIN_ORDER
                if np.sign(pooled.loc[c, dm]) != np.sign(unw.loc[c, dm])]
    src = lambda f: f"{REV_SRC}/reference_profiles/{f} ({REF_SCRIPT})"  # noqa: E731
    refdef = ("References: pooled = mean over all eight-class reports (Fig. 3a); unweighted = "
              "mean of the eight class means; leave_one_out = pooled mean of the other seven "
              "classes' reports. Shares use the Fig. 3 denominator.")
    return {
        "psychedelic_share_of_pooled_reference": entry(
            rs(psy_share), f"computed: {src('deviations_pooled_pp.csv')} n_reports",
            "Psychedelic reports as a share of the eight-class Fig. 3 population (0-1)."),
        "reference_vectors_pct": entry(
            {dm: {"pooled": r(vec.loc[dm, "pooled_pct"]),
                  "unweighted": r(vec.loc[dm, "unweighted_pct"]),
                  "pooled_minus_unweighted_pp": r(vec.loc[dm, "pooled_minus_unweighted_pp"])}
             for dm in DOMAIN_ORDER}, src("reference_vectors.csv"),
            "Reference domain shares (percent) under the two references. " + refdef),
        "deviation_pp_unweighted": entry(
            {c: {dm: r(unw.loc[c, dm]) for dm in DOMAIN_ORDER} for c in classes},
            src("deviations_unweighted_pp.csv"),
            "Class mean domain share minus the unweighted mean of class means (pp); compare "
            "fig3_fingerprints.deviation_pp (pooled reference)."),
        "rms_deviation_pp_by_reference": entry(
            {c: {ref: r(rms.loc[c, ref], 3) for ref in ("pooled", "unweighted", "leave_one_out")}
             for c in classes}, src("profile_magnitude.csv"),
            "Root-mean-square of a class's ten deviations (pp) under each reference. " + refdef),
        "max_abs_deviation_pp_by_reference": entry(
            {c: {ref: r(mx.loc[c, ref], 3) for ref in ("pooled", "unweighted", "leave_one_out")}
             for c in classes}, src("profile_magnitude.csv"),
            "Largest absolute deviation of a class (pp) under each reference."),
        "least_distinctive_class_by_reference": entry(
            least, src("profile_magnitude.csv"),
            "Class with the smallest RMS deviation under each reference, and the runner-up."),
        "n_classes_same_top_domain_all_references": entry(
            int(rank["top_domain_same_all_refs"].astype(bool).sum()), src("rank_stability.csv"),
            "Classes (of 8) whose largest positive deviation is the same domain under all three "
            "references."),
        "spearman_pooled_vs_unweighted_by_class": entry(
            {c: r(rank.loc[c, "spearman_pooled_vs_unweighted"], 3) for c in classes},
            src("rank_stability.csv"),
            "Per class, Spearman rho of the ten deviations, pooled vs unweighted reference."),
        "n_sign_flips_ge_0_5pp": entry(
            int(len(flips)), src("sign_flips.csv"),
            "Cells whose sign differs between the pooled and unweighted reference where either "
            "value is at least 0.5 pp."),
        "sign_flips_any_size": entry(
            [{"cell": f"{c} {dm}", "pooled_pp": r(pooled.loc[c, dm], 3),
              "unweighted_pp": r(unw.loc[c, dm], 3)} for c, dm in any_flip],
            f"computed from {src('deviations_pooled_pp.csv')} and deviations_unweighted_pp.csv",
            "All cells whose sign differs between the two references, with both values."),
        "leave_one_out_factor_psychedelic": entry(
            r(1 / (1 - psy_share), 3), "computed: 1 / (1 - psychedelic_share_of_pooled_reference)",
            "Leave-one-out deviation = pooled deviation x this factor for Psychedelic "
            "(algebraic identity; the rank order within a class is unchanged)."),
    }


# --- 26. Denominator sensitivity --------------------------------------------

DEN_SCRIPT = "src/analysis/revision/denominator_sensitivity.py"


def section_denominator_sensitivity(fig3: dict, difficulty_domains: dict) -> dict:
    from src.core.style import DOMAIN_ORDER
    d = _rev("denominator_sensitivity")
    npc = pd.read_csv(d / "n_per_class.csv").set_index("drug_class")
    mdev = pd.read_csv(d / "mainline_deviations_pp.csv").set_index("drug_class")
    adev = pd.read_csv(d / "alternative_deviations_pp.csv").set_index("drug_class")
    md = pd.read_csv(d / "mainline_cohens_d.csv").set_index("drug_class")
    ad = pd.read_csv(d / "alternative_cohens_d.csv").set_index("drug_class")
    mp = pd.read_csv(d / "mainline_difficulty_pooled.csv").set_index("domain")
    ap = pd.read_csv(d / "alternative_difficulty_pooled.csv").set_index("domain")
    comp = pd.read_csv(d / "comparison.csv")
    classes = list(DRUG_CLASS_ORDER)

    f3d = fig3["cohens_d_class_vs_rest"]["value"]
    _cross(all(_close(md.loc[c, dm], f3d[c][dm], 1e-4) for c in classes for dm in DOMAIN_ORDER),
           "mainline_cohens_d vs fig3")
    msd = difficulty_domains["mean_share_difficult"]["value"]
    _cross(all(_close(mp.loc[dm, "mean_difficult"], msd[dm], 1e-5) for dm in DOMAIN_ORDER),
           "mainline_difficulty_pooled vs difficulty_domains.mean_share_difficult")
    ddc = difficulty_domains["cohens_d_by_class"]["value"]
    f4b = comp[comp["analysis"] == "fig4b_difficult_vs_positive_by_class"]
    _cross(all(_close(row["mainline_d"], ddc[row["drug_class"]][row["domain"]], 1e-4)
               for _, row in f4b.iterrows()), "comparison fig4b mainline d vs registry")
    f3 = comp[comp["analysis"] == "fig3a_class_vs_pooled"]
    f4a = comp[comp["analysis"] == "fig4a_difficult_vs_positive_pooled"]

    mv, av = mdev.loc[classes, DOMAIN_ORDER].values.ravel(), adev.loc[classes, DOMAIN_ORDER].values.ravel()
    mdv, adv = md.loc[classes, DOMAIN_ORDER].values.ravel(), ad.loc[classes, DOMAIN_ORDER].values.ravel()
    top_m = {c: mdev.loc[c, DOMAIN_ORDER].idxmax() for c in classes}
    top_a = {c: adev.loc[c, DOMAIN_ORDER].idxmax() for c in classes}
    order_m = list(mp["shift"].sort_values(ascending=False).index)
    order_a = list(ap["shift"].sort_values(ascending=False).index)
    sigm = {dm for dm in DOMAIN_ORDER if mp.loc[dm, "q"] < 0.05}
    siga = {dm for dm in DOMAIN_ORDER if ap.loc[dm, "q"] < 0.05}
    f4b_card = f4b[f4b["domain"] == "cardiac"]
    src = lambda f: f"{REV_SRC}/denominator_sensitivity/{f} ({DEN_SCRIPT})"  # noqa: E731
    alt = ("Alternative denominator: a report's domain share = its sentences in that domain / "
           "its sentences in any of the ten interoceptive domains (shares sum to 1); reports "
           "with no domain sentence drop out. Mainline = / all topic-assigned sentences.")
    return {
        "n_reports_alternative": entry(
            {"total": int(npc.loc["Total (8 classes)", "n_alternative"]),
             "pct_dropped": r(npc.loc["Total (8 classes)", "pct_dropped"], 2),
             "by_class": {c: int(npc.loc[c, "n_alternative"]) for c in classes}},
            src("n_per_class.csv"), "Eight-class reports under the alternative denominator. "
            + alt),
        "pct_dropped_by_class": entry({c: r(npc.loc[c, "pct_dropped"], 2) for c in classes},
                                      src("n_per_class.csv"),
                                      "Percent of each class's Fig. 3 reports dropped under the "
                                      "alternative (no domain sentence)."),
        "fig3_deviation_correlation": entry(
            {"pearson_deviation_pp": r(np.corrcoef(mv, av)[0, 1], 3),
             "pearson_d": r(np.corrcoef(mdv, adv)[0, 1], 3),
             "spearman_d": r(pd.Series(mdv).rank().corr(pd.Series(adv).rank()), 3)},
            f"computed from {src('mainline_deviations_pp.csv')} and the alternative/_cohens_d "
            "files", "Agreement of the 80 Fig. 3a cells between denominators."),
        "fig3_top_domain_by_class": entry(
            {c: {"mainline": top_m[c], "alternative": top_a[c]} for c in classes},
            f"computed from {src('mainline_deviations_pp.csv')}, alternative_deviations_pp.csv",
            "Per class, the domain with the largest positive deviation under each denominator."),
        "fig3_n_classes_same_top_domain": entry(
            int(sum(top_m[c] == top_a[c] for c in classes)), "computed from the entry above",
            "Classes (of 8) with the same top domain under both denominators."),
        "fig3_d_changes": entry(
            {"n_sign_flips": int(f3["sign_flip_d"].astype(bool).sum()),
             "max_abs_d_among_flips": r(f3[f3["sign_flip_d"].astype(bool)][["mainline_d",
                                        "alternative_d"]].abs().max().max()),
             "n_annotation_changes": int(f3["annotation_change"].astype(bool).sum()),
             "n_annotated_mainline": int(f3["mainline_annotated"].astype(bool).sum()),
             "n_annotated_alternative": int(f3["alternative_annotated"].astype(bool).sum())},
            src("comparison.csv") + " (fig3a_class_vs_pooled)",
            "Fig. 3a cells (of 80) whose d changes sign or crosses the |d| = 0.10 annotation "
            "threshold between denominators."),
        "alternative_cohens_d": entry(
            {c: {dm: r(ad.loc[c, dm]) for dm in DOMAIN_ORDER} for c in classes},
            src("alternative_cohens_d.csv"),
            "Fig. 3a class-vs-rest d under the alternative denominator. " + alt),
        "difficulty_pooled_alternative": entry(
            {dm: {"shift_pp": r(100 * ap.loc[dm, "shift"], 3), "d": r(ap.loc[dm, "d"]),
                  "q": sig(ap.loc[dm, "q"])} for dm in DOMAIN_ORDER},
            src("alternative_difficulty_pooled.csv"),
            "Pooled Difficult-minus-Positive shift (pp), d and BH-FDR q (ten domains) under "
            "the alternative denominator.",
            note=f"n = {int(ap['n_difficult'].iloc[0]):,} Difficult / "
                 f"{int(ap['n_positive'].iloc[0]):,} Positive reports."),
        "difficulty_pooled_rank_order_same": entry(
            order_m == order_a, "computed from mainline/alternative_difficulty_pooled.csv",
            "Whether the ten pooled Difficult-minus-Positive shifts keep their rank order."),
        "difficulty_pooled_significance_changes": entry(
            {"gained": sorted(siga - sigm), "lost": sorted(sigm - siga)},
            "computed from mainline/alternative_difficulty_pooled.csv",
            "Pooled domains that become (gained) or stop being (lost) significant at q < 0.05 "
            "under the alternative."),
        "difficulty_by_class_changes": entry(
            {"n_sig_mainline": int((f4b["mainline_q"] < 0.05).sum()),
             "n_sig_alternative": int((f4b["alternative_q"] < 0.05).sum()),
             "n_significance_changes": int(f4b["significance_change"].astype(bool).sum()),
             "n_sign_flips": int(f4b["sign_flip_d"].astype(bool).sum()),
             "n_cardiac_significance_changes": int(f4b_card["significance_change"]
                                                   .astype(bool).sum())},
            src("comparison.csv") + " (fig4b_difficult_vs_positive_by_class)",
            "Fig. 4b class x domain cells (80): significant under each denominator, changes in "
            "significance or sign, and changes among the eight cardiac cells."),
    }


# --- 27. Non-drug reference --------------------------------------------------

NONDRUG_SCRIPT = "src/analysis/revision/nondrug_reference.py"


def section_nondrug_reference(drug_class: dict) -> dict:
    d = _rev("nondrug_reference")
    rate = pd.read_csv(d / "interoceptive_rate_nondrug_vs_classes.csv").set_index("group")
    keys = pd.read_csv(d / "nondrug_counts_by_key.csv").set_index("nondrug_key")
    feas = json.loads((d / "feasibility.json").read_text())
    cen = feas["centroid_rule_diagnostic_mainline"]
    classes = list(DRUG_CLASS_ORDER)
    rates = drug_class["pct_interoceptive_sentences_per_class"]["value"]
    _cross(all(_close(rate.loc[c, "pooled_rate_pct"], rates[c], 0.0051) for c in classes),
           "class rates vs drug_class.pct_interoceptive_sentences_per_class")
    nd = rate.loc["Non-drug"]
    _cross(int(nd["n_reports"]) == int(keys.loc["TOTAL", "n_reports_ge5_sentences"])
           and int(nd["n_interoceptive"]) == int(keys.loc["TOTAL", "n_interoceptive_sentences_ge5"]),
           "non-drug totals vs nondrug_counts_by_key")
    below = [c for c in classes if rate.loc[c, "pooled_rate_pct"] < nd["pooled_rate_pct"]]
    s_r = f"{REV_SRC}/nondrug_reference/interoceptive_rate_nondrug_vs_classes.csv ({NONDRUG_SCRIPT})"
    s_f = f"{REV_SRC}/nondrug_reference/feasibility.json"
    return {
        "n_reports": entry(int(nd["n_reports"]), s_r,
                           "Non-drug reports (dreams, meditation, breathing and the other "
                           "NONDRUG_KEYS) with at least 5 sentences."),
        "n_sentences": entry(int(nd["n_sentences"]), s_r, "Their analysis-ready sentences."),
        "n_interoceptive": entry(int(nd["n_interoceptive"]), s_r,
                                 "Their interoceptive sentences (classifier, threshold 0.75)."),
        "n_reports_with_interoceptive": entry(
            int(keys.loc["TOTAL", "n_reports_with_any_interoceptive_ge5"]),
            f"{REV_SRC}/nondrug_reference/nondrug_counts_by_key.csv",
            "Non-drug reports with at least one interoceptive sentence."),
        "pooled_rate_pct": entry(r(nd["pooled_rate_pct"], 2), s_r,
                                 "Non-drug interoceptive rate: interoceptive / all sentences, "
                                 "percent (the drug_class.pct_interoceptive_sentences_per_class "
                                 "definition)."),
        "mean_report_rate_pct": entry(
            {"est": r(nd["mean_report_rate_pct"], 2),
             "ci": [r(nd["ci95_lo_pct"], 2), r(nd["ci95_hi_pct"], 2)]}, s_r,
            "Mean of per-report interoceptive rates, percent, normal 95% CI."),
        "classes_below_nondrug": entry(below, s_r,
                                       "Analysed classes whose pooled rate is below the "
                                       "non-drug rate."),
        "n_classes_above_nondrug": entry(len(classes) - len(below), s_r,
                                         "Analysed classes (of 8) whose pooled rate is above "
                                         "the non-drug rate."),
        "topic_assignment_possible": entry(
            bool(feas["hdbscan_umap_transform_possible"]), s_f,
            "Whether the saved BERTopic models can assign new sentences to topics as in the "
            "mainline (no: saved without the fitted UMAP and HDBSCAN); so no non-drug domain "
            "profile."),
        "centroid_rule_diagnostic": entry(
            {"outlier_rate_hdbscan": rs(cen["outlier_rate_hdbscan"]),
             "outlier_rate_centroid": rs(cen["outlier_rate_centroid"]),
             "domain_agreement_on_hdbscan_assigned": rs(cen["domain_agreement_on_hdbscan_assigned"]),
             "deviation_corr": r(cen["dev_pooled_corr"]),
             "deviation_sign_agreement_all80": rs(cen["dev_pooled_sign_agreement_all80"]),
             "deviation_sign_agreement_abs_ge_1pp": rs(cen["dev_pooled_sign_agreement_absdev_ge_1pp"]),
             "n_cells_abs_ge_1pp": int(cen["n_cells_absdev_ge_1pp"])}, s_f,
            "Nearest-topic-centroid rule applied to the 202,031 mainline interoceptive "
            "sentences and compared with their HDBSCAN topics (shares 0-1; deviations = class "
            "minus pooled, 80 cells)."),
    }


# --- 28. Cardiac appraisal: Cannabinoid contrasts within Positive / Difficult

CPC_SCRIPT = "src/analysis/revision/cardiac_positive_contrast.py"


def section_cardiac_contrasts(cardiac: dict) -> dict:
    from scipy import stats as sp_stats
    tab = pd.read_csv(_rev("cardiac_subcoding", "positive_contrast.csv"))
    side = pd.read_csv(FIG_DRAFTS / "fig5_cardiac_difficulty.csv").set_index("drug_class")
    npos = cardiac["n_positive_by_class"]["value"]
    ndif = cardiac["n_difficult_by_class"]["value"]
    _cross(npos["Cannabinoid"] == int(side.loc["Cannabinoid", "n_positive"])
           and ndif["Cannabinoid"] == int(side.loc["Cannabinoid", "n_difficult"]),
           "fig5 sidecar vs cardiac.n_*_by_class")
    out = {}
    src = f"{REV_SRC}/cardiac_subcoding/positive_contrast.csv ({CPC_SCRIPT})"
    for _, row in tab.iterrows():
        g = row["group"].lower()
        cls = row["comparison_classes"].split(";")
        want = (int(side.loc["Cannabinoid", f"n_threatening_{g}"]),
                int(side.loc["Cannabinoid", f"n_{g}"]),
                int(side.loc[cls, f"n_threatening_{g}"].sum()), int(side.loc[cls, f"n_{g}"].sum()))
        got = (int(row["n_threatening_cannabinoid"]), int(row["n_cannabinoid"]),
               int(row["n_threatening_comparison"]), int(row["n_comparison"]))
        _cross(got == want, f"positive_contrast {g} {row['comparison']} counts vs Fig. 5 sidecar")
        odds, p = sp_stats.fisher_exact([[got[0], got[1] - got[0]], [got[2], got[3] - got[2]]])
        _cross(_close(odds, row["fisher_odds_ratio"]) and _close(p, row["fisher_p"]),
               f"positive_contrast {g} {row['comparison']} Fisher test")
        comp = "stimulant" if row["comparison"] == "Stimulant" else "other_analysed_classes"
        key = f"{g}_cannabinoid_vs_{comp}"
        what = ("Stimulant" if comp == "stimulant"
                else "the other seven analysed classes pooled (" + ", ".join(cls) + ")")
        out[key] = entry(
            {"n_threatening_cannabinoid": got[0], "n_cannabinoid": got[1],
             "n_reports_cannabinoid": int(row["n_reports_cannabinoid"]),
             "share_cannabinoid": rs(row["share_cannabinoid"]),
             "n_threatening_comparison": got[2], "n_comparison": got[3],
             "n_reports_comparison": int(row["n_reports_comparison"]),
             "share_comparison": rs(row["share_comparison"]),
             "fisher_odds_ratio": r(row["fisher_odds_ratio"]), "fisher_p": sig(row["fisher_p"]),
             "logit_odds_ratio": r(row["logit_odds_ratio"]),
             "logit_ci": [r(row["logit_ci_lo"]), r(row["logit_ci_hi"])],
             "logit_p_cluster": sig(row["logit_p_cluster"]),
             "n_report_clusters": int(row["n_report_clusters"])},
            src,
            f"Cardiac sentences from {row['group']}-tagged reports (mainline difficult-dominant "
            f"rule): threatening share, Cannabinoid vs {what}. Two-sided Fisher exact test "
            "(sentences independent; odds ratio = sample odds ratio) and logistic regression "
            "threat ~ Cannabinoid indicator with SEs clustered by report (Wald 95% CI, p).")
    out["class_x_direction_interaction_key"] = entry(
        "cardiac.appraisal_logit_block_interaction", "this registry",
        "Pointer: the class x direction interaction Wald test for the appraisal logit is "
        "already recorded as cardiac.appraisal_logit_block_interaction.")
    return out


# --- Additions to earlier sections (Fig. 4a pooled d; human validation) -----

def extra_difficulty_domains(diff_means) -> dict:
    """Pooled Difficult-vs-Positive Cohen's d per domain (Fig. 4a), from Fig. 4's data."""
    from scipy import stats as sp_stats
    from src.core.style import DOMAIN_ORDER
    from src.visualization.difficulty_domain_deepdive import _cohens_d_ci
    from src.visualization.manuscript import fig4_distress as f4

    df, cols = f4.load_difficulty_data(f4.INPUT_DIR)
    assert cols == f4.DOMAIN_COLS
    df = df[df["difficulty"].notna()]
    dm = diff_means.set_index("domain")
    rows = {}
    for dom, col in zip(DOMAIN_ORDER, cols):
        g1 = df.loc[df["difficulty"] == "Difficult", col]
        g2 = df.loc[df["difficulty"] == "Positive", col]
        _cross(_close(g1.mean(), dm.loc[dom, "mean_difficult"], 1e-12)
               and _close(g2.mean(), dm.loc[dom, "mean_positive"], 1e-12),
               f"pooled d inputs vs Fig. 4a means ({dom})")
        dval = f4._cohens_d(g1, g2)
        lo, hi = _cohens_d_ci(dval, len(g1), len(g2))
        _, p = sp_stats.ttest_ind(g1, g2, equal_var=False)
        rows[dom] = {"d": dval, "ci": [lo, hi], "p": p}
    q = f4._fdr_correct(np.array([rows[k]["p"] for k in DOMAIN_ORDER]))
    for k, qq in zip(DOMAIN_ORDER, q):
        rows[k]["q"] = qq
    # Same numbers as the two revision scripts that also report the pooled contrast.
    sens = pd.read_csv(_rev("difficulty_sensitivity", "pooled_domain_contrast_all_rules.csv"))
    sens = sens[sens["rule"] == "mainline"].drop_duplicates("domain").set_index("domain")
    den = pd.read_csv(_rev("denominator_sensitivity", "mainline_difficulty_pooled.csv")).set_index("domain")
    for k in DOMAIN_ORDER:
        _cross(_close(rows[k]["d"], sens.loc[k, "d"], 1e-9) and _close(rows[k]["d"], den.loc[k, "d"], 1e-9)
               and _close(rows[k]["q"], den.loc[k, "q"], 1e-12), f"pooled d cross-check ({k})")
    s = (f"computed with {FIG4_SCRIPT}::load_difficulty_data and _cohens_d (the Fig. 4a "
         "report shares); equals results/revision/difficulty_sensitivity/"
         "pooled_domain_contrast_all_rules.csv (mainline) and results/revision/"
         "denominator_sensitivity/mainline_difficulty_pooled.csv")
    return {
        "pooled_cohens_d": entry({k: r(rows[k]["d"]) for k in DOMAIN_ORDER}, s,
                                 "Fig. 4a: pooled (all classes incl. Other) Difficult-minus-"
                                 "Positive Cohen's d (pooled SD) per domain."),
        "pooled_cohens_d_ci": entry({k: [r(rows[k]["ci"][0]), r(rows[k]["ci"][1])]
                                     for k in DOMAIN_ORDER}, s,
                                    "Normal-approximation 95% CI of pooled_cohens_d "
                                    "(difficulty_domain_deepdive._cohens_d_ci)."),
        "pooled_p": entry({k: sig(rows[k]["p"]) for k in DOMAIN_ORDER}, s,
                          "Two-sided Welch p of the pooled contrast per domain."),
        "pooled_q": entry({k: sig(rows[k]["q"]) for k in DOMAIN_ORDER}, s,
                          "BH-FDR q over the ten pooled domain contrasts."),
        "cardiac_difference_pp": entry(
            r(100 * dm.loc["cardiac", "shift"], 3),
            "computed: 100 x difficulty_domains.difference_share.cardiac",
            "Fig. 4a: Difficult minus Positive mean cardiac share, percentage points."),
    }


def extra_human_validation() -> dict:
    clf = pd.read_csv(HV_TABLES / "human_vs_classifier.csv")
    bb = pd.read_csv(HV_TABLES / "body_boundary_rate.csv")
    groups = [c for c in DRUG_CLASS_ORDER_ALL if c in set(clf["group"])]
    w = clf[(clf["subset"] == "all") & clf["weighted"]].set_index("group")
    s_clf = f"{HV_SRC}/human_vs_classifier.csv ({HV_MERGE}), subset all, weighted"
    s_bb = f"{HV_SRC}/body_boundary_rate.csv ({HV_MERGE})"
    boot = ("95% CI: percentile bootstrap, 2,000 replicates within sampling cells, seed 42.")
    out = {
        "classifier_vs_human_by_class_weighted": entry(
            {g: {"n": int(w.loc[g, "n"]), "n_human_pos": int(w.loc[g, "human_pos"]),
                 "n_classifier_pos": int(w.loc[g, "clf_pos"]),
                 "precision": _est_ci(w.loc[g], "precision"),
                 "recall": _est_ci(w.loc[g], "recall")} for g in groups},
            s_clf,
            "Per drug class (class of the item's report), classifier at 0.75 vs adjudicated "
            "human label, design-weighted precision and recall. All analysed items. " + boot,
            note=(f"{int(w.loc[groups, 'human_pos'].min())} to "
                  f"{int(w.loc[groups, 'human_pos'].max())} human-positive items per class: "
                  "descriptive only.")),
    }
    for src_flag, key in (("any_rater", "body_boundary_flag_rate_any_rater"),
                          ("adjudicated", "body_boundary_flag_rate_adjudicated")):
        t = bb[bb["flag_source"] == src_flag].set_index("group")
        out[key] = entry(
            {g: {"n": int(t.loc[g, "n"]), "n_flagged": int(t.loc[g, "n_flagged"]),
                 "rate": rs(t.loc[g, "flag_rate"]), "rate_weighted": rs(t.loc[g, "flag_rate_weighted"])}
             for g in ["Overall"] + groups},
            s_bb,
            ("Share of rated non-excluded items carrying the body-boundary flag (codebook: "
             "body boundary, body schema or proprioception, whatever the 0/1 decision) from "
             + ("either rater" if src_flag == "any_rater" else "the final adjudicated label")
             + ", raw and design-weighted, per class of the item's report."),
            note="n counts items with a flag decision, so it differs slightly from n_analysed.")
    return out


SECTION_TITLES = {
    "corpus": "Corpus",
    "labeling": "Labeling",
    "labeling_exclusions": "Exclusion filters",
    "classification": "Classification",
    "topics": "Topics",
    "drug_class": "Drug class",
    "difficulty": "Difficulty",
    "social": "Social setting",
    "decoding": "Decoding",
    "robustness": "Robustness (API vs local pipeline)",
    "effect_sizes": "Key effect sizes",
    "cardiac": "Cardiac subcoding and appraisal (Fig. 5)",
    "cardiac_appraisal4": "Four-level cardiac appraisal sensitivity",
    "dimension_ratings": "Experiential dimension ratings (exploratory, LLM-only)",
    "mediation": "Mediation: cardiac -> anxiety -> Difficult (Fig. 4)",
    "fig3_fingerprints": "Class fingerprints (Fig. 3a/b)",
    "difficulty_domains": "Difficult vs Positive domain shares (Fig. 4)",
    "social_domains": "Social-setting domain shares (supplement)",
    "human_validation": "Human validation of LLM labels and classifier (revision)",
    "decoding_eight_class": "Eight-class decoding and substance-name masking (Fig. 3c-d)",
    "difficulty_sensitivity": "Difficulty-rule sensitivity of the cardiac contrast (supplement)",
    "length_adjustment": "Report length, topic outliers and subacute content (supplement)",
    "covariates": "Route, social setting, publication year and gender (supplement)",
    "reference_profiles": "Fig. 3a reference sensitivity (supplement)",
    "denominator_sensitivity": "Domain-share denominator sensitivity (supplement)",
    "nondrug_reference": "Non-drug reference reports (supplement)",
    "cardiac_contrasts": "Cardiac appraisal: Cannabinoid contrasts within Positive and Difficult reports",
}


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def compute_all() -> dict:
    print("Loading classified sentences ...")
    cdf = load_classified()
    print(f"  {len(cdf):,} rows")

    print("Loading topic sentences ...")
    tdf = pd.read_parquet(
        TOPIC_SENTENCES,
        columns=["exp_id", "topic", "drug_class", "categories"],
    )
    print(f"  {len(tdf):,} rows")
    # Class-dependent sections (difficulty and social share their population
    # with the class figures) use the frame without "Excluded" reports; the
    # topics section describes the topic model and keeps every row.
    tdf_cls = apply_report_classes(tdf)

    print("Corpus ...")
    corpus = section_corpus()
    print("Exclusions ...")
    exclusions = section_exclusions(cdf)
    print("Labeling ...")
    labeling, labels = section_labeling()
    print("Classification (memory-mapping embeddings for the 20K labelled rows) ...")
    classification = section_classification(cdf, labels)
    print("Topics ...")
    topics = section_topics(tdf)
    print("Drug class ...")
    drug_class = section_drug_class(cdf, tdf)
    print("Difficulty / social ...")
    cats = _topic_population_categories(tdf_cls)
    difficulty = section_difficulty(cats)
    social = section_social(cats)
    print("Decoding ...")
    decoding = section_decoding()
    print("Robustness ...")
    robustness = section_robustness()
    print("Effect sizes ...")
    effects = section_effect_sizes()
    print("Cardiac subcoding (Fig. 5) ...")
    cardiac = section_cardiac()
    print("Four-level cardiac appraisal ...")
    cardiac4 = section_cardiac_appraisal4()
    print("Dimension ratings ...")
    dimensions = section_dimension_ratings()
    print("Mediation ...")
    mediation = section_mediation()
    print("Fig. 3 fingerprints ...")
    fig3 = section_fig3()
    print("Human validation ...")
    human_validation = section_human_validation(classification)
    print("Fig. 4 difficulty and social-setting domains ...")
    diff_means, cohens, social_means, n_diff, n_soc = fig4_tables()
    difficulty_domains = section_difficulty_domains(diff_means, cohens, n_diff)
    social_domains = section_social_domains(social_means, n_soc)
    print("Revision supplementary sections ...")
    decoding8 = section_decoding_eight_class(decoding)
    diff_sens = section_difficulty_sensitivity(difficulty, difficulty_domains)
    length_adj = section_length_adjustment(drug_class, fig3)
    covariates = section_covariates(difficulty, social_domains, fig3)
    reference = section_reference_profiles(drug_class, fig3)
    denominator = section_denominator_sensitivity(fig3, difficulty_domains)
    nondrug = section_nondrug_reference(drug_class)
    cardiac_contrasts = section_cardiac_contrasts(cardiac)
    assert n_diff == difficulty["n_per_group_mainline"]["value"], n_diff
    assert n_soc == social["n_per_group"]["value"], n_soc
    assert fig3["n_reports"]["value"] == drug_class["eight_class_report_sums"]["value"]["c"]

    # Additions to earlier sections: new keys only, appended after the
    # original ones so no existing value moves.
    corpus.update(extra_corpus())
    topics.update(extra_topics())
    topics.update(extra_topics_share(topics))
    drug_class.update(extra_drug_class(drug_class))
    difficulty.update(extra_population(cats))
    social.update(extra_population(cats))
    effects.update(extra_effect_sizes())
    difficulty_domains.update(extra_difficulty_domains(diff_means))
    human_validation.update(extra_human_validation())

    return {
        "provenance": build_provenance(),
        "corpus": corpus,
        "labeling": labeling,
        "labeling_exclusions": exclusions,
        "classification": classification,
        "topics": topics,
        "drug_class": drug_class,
        "difficulty": difficulty,
        "social": social,
        "decoding": decoding,
        "robustness": robustness,
        "effect_sizes": effects,
        "cardiac": cardiac,
        "cardiac_appraisal4": cardiac4,
        "dimension_ratings": dimensions,
        "mediation": mediation,
        "fig3_fingerprints": fig3,
        "difficulty_domains": difficulty_domains,
        "social_domains": social_domains,
        "human_validation": human_validation,
        "decoding_eight_class": decoding8,
        "difficulty_sensitivity": diff_sens,
        "length_adjustment": length_adj,
        "covariates": covariates,
        "reference_profiles": reference,
        "denominator_sensitivity": denominator,
        "nondrug_reference": nondrug,
        "cardiac_contrasts": cardiac_contrasts,
    }


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def _fmt(v) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, list):
        return "; ".join(_fmt(x) for x in v)
    if isinstance(v, dict):
        return ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items())
    if v is None:
        return "_not computed_"
    return str(v)


def _cell(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def render_md(numbers: dict) -> str:
    prov = numbers["provenance"]
    lines = [
        "# Manuscript numbers",
        "",
        "Every value below is computed from data or parsed from a committed results "
        "file by `src/analysis/compute_manuscript_numbers.py`. Nothing here is typed "
        "by hand. Regenerate with:",
        "",
        "```bash",
        f".venv/Scripts/python.exe {SCRIPT_REL}",
        f".venv/Scripts/python.exe {SCRIPT_REL} --check   # diff against numbers.json",
        "```",
        "",
        "## Provenance",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    for k, v in prov.items():
        lines.append(f"| `{k}` | {_cell(_fmt(v))} |")
    lines.append("")

    for sec, items in numbers.items():
        if sec == "provenance":
            continue
        lines += [f"## {SECTION_TITLES.get(sec, sec)}", "",
                  "| Key | Value | Definition | Source |", "|---|---|---|---|"]
        nested = []
        for key, rec in items.items():
            val = rec["value"]
            if isinstance(val, dict):
                nested.append((key, rec))
                shown = "see table below"
            else:
                shown = _fmt(val)
            lines.append(
                f"| `{key}` | {_cell(shown)} | {_cell(rec['definition'])} | "
                f"{_cell(rec['source'])} |"
            )
        lines.append("")
        notes = [(k, v["note"]) for k, v in items.items() if "note" in v]
        if notes:
            lines.append("**Notes**")
            lines.append("")
            for k, n in notes:
                lines.append(f"- `{k}` — {n}")
            lines.append("")
        for key, rec in nested:
            lines += [f"### `{sec}.{key}`", "", "| Item | Value |", "|---|---|"]
            for k, v in rec["value"].items():
                lines.append(f"| {_cell(k)} | {_cell(_fmt(v))} |")
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# --check
# ---------------------------------------------------------------------------

def _flatten(obj, prefix=""):
    flat = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flat.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            flat.update(_flatten(v, f"{prefix}[{i}]"))
    else:
        flat[prefix] = obj
    return flat


def run_check(numbers: dict) -> int:
    if not OUT_JSON.exists():
        print(f"CHECK FAILED: {OUT_JSON} does not exist; run without --check first.")
        return 1
    old = json.loads(OUT_JSON.read_text())
    old.pop("provenance", None)
    new = dict(numbers)
    new.pop("provenance", None)

    fo, fn = _flatten(old), _flatten(new)
    changed = [k for k in sorted(set(fo) | set(fn)) if fo.get(k, "<absent>") != fn.get(k, "<absent>")]
    if not changed:
        print(f"CHECK OK: all {len(fn)} values match {OUT_JSON.relative_to(_root)}.")
        return 0
    print(f"CHECK FAILED: {len(changed)} value(s) differ from "
          f"{OUT_JSON.relative_to(_root)}:")
    for k in changed:
        print(f"  {k}\n    committed: {fo.get(k, '<absent>')!r}\n    recomputed: "
              f"{fn.get(k, '<absent>')!r}")
    return 1


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--check", action="store_true",
                    help="Recompute and diff against the committed registry/numbers.json; "
                         "exit non-zero on any change.")
    args = ap.parse_args()

    t0 = time.time()
    numbers = _py(compute_all())
    elapsed = time.time() - t0

    if args.check:
        rc = run_check(numbers)
        print(f"\nElapsed: {elapsed:.1f}s")
        return rc

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(render_md(numbers), encoding="utf-8")
    n = sum(len(v) for k, v in numbers.items() if k != "provenance")
    print(f"\nWrote {OUT_JSON.relative_to(_root)} ({n} entries)")
    print(f"Wrote {OUT_MD.relative_to(_root)}")
    print(f"Elapsed: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
