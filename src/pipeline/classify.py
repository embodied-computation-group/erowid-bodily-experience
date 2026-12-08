"""
Train a logistic-regression classifier on LLM-labeled embeddings and
apply it to all 2.1M sentences.

Usage:
    .venv/Scripts/python.exe src/pipeline/classify.py
    .venv/Scripts/python.exe src/pipeline/classify.py --train-only
    .venv/Scripts/python.exe src/pipeline/classify.py --classify-only

    # robustness variant: Qwen3.5-27B labels + Qwen3-Embedding-8B embeddings,
    # writing classifier_qwen35.pkl and classified_sentences_qwen35.parquet
    .venv/Scripts/python.exe src/pipeline/classify.py --variant qwen35
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from tqdm import tqdm

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.pipeline.pipeline_config import (  # noqa: E402
    CLASSIFICATION_THRESHOLD,
    CLASSIFIED_PATH,
    CLASSIFIER_PATH,
    EMBEDDINGS_PATH,
    LABELS_PATH,
    MIN_SENTENCES_PER_REPORT,
    SENTENCES_PATH,
    VARIANT_EMBEDDING_DIRS,
    is_nondrug,
    apply_report_classes,
    variant_paths,
)

PREDICT_CHUNK = 100_000


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def load_embeddings(path: str) -> np.ndarray:
    print(f"Loading embeddings from {path} ...")
    arr = np.load(path, mmap_mode="r")
    print(f"  shape={arr.shape}  dtype={arr.dtype}")
    return arr


def load_labels(path: str) -> pd.DataFrame:
    print(f"Loading labels from {path} ...")
    df = pd.read_parquet(path)
    total = len(df)
    df = df[df["label"].isin([0, 1])]
    dropped = total - len(df)
    pos = df["label"].sum()
    print(f"  {len(df):,} valid labels  (dropped {dropped} invalid)")
    print(f"  positive: {pos:,}  ({pos / len(df) * 100:.1f}%)")
    return df


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_classifier(
    embeddings: np.ndarray, labels_df: pd.DataFrame, save_path: str
) -> LogisticRegression:
    """Train, evaluate, and save a logistic-regression classifier."""
    indices = labels_df["idx"].values
    X = np.array(embeddings[indices])  # copy from mmap into RAM
    y = labels_df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # undersample majority class in training set
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    n_minority = len(pos_idx)
    if len(neg_idx) > n_minority:
        rng = np.random.RandomState(42)
        neg_sampled = rng.choice(neg_idx, size=n_minority, replace=False)
        train_idx = np.concatenate([pos_idx, neg_sampled])
        rng.shuffle(train_idx)
        X_train_bal = X_train[train_idx]
        y_train_bal = y_train[train_idx]
    else:
        X_train_bal = X_train
        y_train_bal = y_train

    print(f"\nTraining set: {len(y_train_bal):,}  (balanced)")
    print(f"Test set:     {len(y_test):,}")

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_bal, y_train_bal)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc:.3f}")
    print(classification_report(y_test, y_pred, target_names=["Not intero", "Interoceptive"]))

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(clf, f)
    print(f"Classifier saved to {save_path}")

    return clf


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def apply_classifier(
    clf: LogisticRegression, embeddings: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities, boolean predictions) over the full embedding matrix."""
    n = embeddings.shape[0]
    probs = np.empty(n, dtype=np.float32)

    for start in tqdm(range(0, n, PREDICT_CHUNK), desc="Classifying"):
        end = min(start + PREDICT_CHUNK, n)
        chunk = np.array(embeddings[start:end])  # copy from mmap
        probs[start:end] = clf.predict_proba(chunk)[:, 1]

    preds = probs >= threshold
    return probs, preds


# ---------------------------------------------------------------------------
# Exclusion metadata
# ---------------------------------------------------------------------------

def add_exclusion_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add boolean flags for common exclusion criteria."""
    df["exclude_nondrug"] = is_nondrug(df["drug_key"])

    sent_per_report = df.groupby("exp_id")["sentence"].transform("count")
    df["exclude_few_sentences"] = sent_per_report < MIN_SENTENCES_PER_REPORT

    return df


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame, threshold: float) -> None:
    total = len(df)
    n_intero = df["is_interoceptive"].sum()

    print("\n" + "=" * 60)
    print("CLASSIFICATION SUMMARY")
    print("=" * 60)
    print(f"Total sentences:       {total:>12,}")
    print(f"Interoceptive:         {n_intero:>12,}  ({n_intero / total * 100:.1f}%)")
    print(f"Threshold:             {threshold:>12.2f}")

    # drug class breakdown
    df_dc = df.copy()
    df_dc = apply_report_classes(df_dc, drop_excluded=False)

    print(f"\n{'Drug class':<16} {'Total':>10} {'Intero':>10} {'Rate':>8}")
    print("-" * 46)
    for cls in sorted(df_dc["drug_class"].unique()):
        sub = df_dc[df_dc["drug_class"] == cls]
        ni = sub["is_interoceptive"].sum()
        print(f"{cls:<16} {len(sub):>10,} {ni:>10,} {ni / len(sub) * 100:>7.1f}%")

    # exclusion filters
    print(f"\nExclusion flags:")
    for col in ("exclude_nondrug", "exclude_few_sentences"):
        n_ex = df[col].sum()
        print(f"  {col:<28} {n_ex:>10,}  ({n_ex / total * 100:.2f}%)")

    both = (df["exclude_nondrug"] | df["exclude_few_sentences"]).sum()
    analysis_ready = total - both
    intero_ready = df.loc[~(df["exclude_nondrug"] | df["exclude_few_sentences"]), "is_interoceptive"].sum()
    print(f"\n  analysis-ready sentences:   {analysis_ready:>10,}")
    print(f"  analysis-ready intero:      {intero_ready:>10,}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # --variant is read first so it can supply the defaults for the path
    # options below; anything given explicitly on the command line still wins.
    variant_parser = argparse.ArgumentParser(add_help=False)
    variant_parser.add_argument(
        "--variant", type=str, choices=sorted(VARIANT_EMBEDDING_DIRS), default=None,
        help="Model-swap variant: use llm_labels_<variant>.parquet with that "
             "variant's embeddings and write classifier_<variant>.pkl and "
             "classified_sentences_<variant>.parquet. Default: mainline paths.",
    )
    variant_args, _ = variant_parser.parse_known_args()

    if variant_args.variant:
        vp = variant_paths(variant_args.variant)
        default_embeddings, default_labels = vp["embeddings"], vp["labels"]
        default_classifier, default_output = vp["classifier"], vp["classified"]
    else:
        default_embeddings, default_labels = EMBEDDINGS_PATH, LABELS_PATH
        default_classifier, default_output = CLASSIFIER_PATH, CLASSIFIED_PATH

    parser = argparse.ArgumentParser(
        description="Train and apply interoception classifier", parents=[variant_parser]
    )
    parser.add_argument("--embeddings", type=str, default=str(default_embeddings))
    parser.add_argument("--labels", type=str, default=str(default_labels))
    parser.add_argument("--sentences", type=str, default=str(SENTENCES_PATH))
    parser.add_argument("--output", type=str, default=str(default_output))
    parser.add_argument("--threshold", type=float, default=CLASSIFICATION_THRESHOLD)
    parser.add_argument("--classifier", type=str, default=str(default_classifier),
                        help="Path to save/load the classifier pickle")
    parser.add_argument("--train-only", action="store_true", help="Train without classifying")
    parser.add_argument("--classify-only", action="store_true", help="Use existing classifier.pkl")
    args = parser.parse_args()

    if args.variant:
        print(f"Variant: {args.variant}")

    embeddings = load_embeddings(args.embeddings)

    # ── train ──
    if not args.classify_only:
        labels_df = load_labels(args.labels)
        clf = train_classifier(embeddings, labels_df, args.classifier)
    else:
        print(f"Loading classifier from {args.classifier} ...")
        with open(args.classifier, "rb") as f:
            clf = pickle.load(f)

    if args.train_only:
        return

    # ── classify ──
    probs, preds = apply_classifier(clf, embeddings, args.threshold)

    # ── build output ──
    print(f"\nLoading sentence metadata from {args.sentences} ...")
    df = pd.read_parquet(args.sentences)
    df["interoceptive_prob"] = probs
    df["is_interoceptive"] = preds
    df = add_exclusion_columns(df)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    print(f"\nSaved {len(df):,} rows to {args.output}")

    print_summary(df, args.threshold)


if __name__ == "__main__":
    main()
