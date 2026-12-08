"""
BERTopic analysis of interoceptive sentences.

Fits a BERTopic model on classified interoceptive sentences using
pre-computed embeddings, then exports topic assignments, summaries,
and drug-class cross-tabulations.

Usage:
    .venv/Scripts/python.exe src/analysis/topic_analysis.py
    .venv/Scripts/python.exe src/analysis/topic_analysis.py --sample 5000
    .venv/Scripts/python.exe src/analysis/topic_analysis.py --min-topic-size 200 --nr-topics 30
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.pipeline.pipeline_config import EXCLUDED_CLASS, apply_report_classes  # noqa: E402


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_interoceptive_sentences(
    path: str, sample: int = 0, seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load classified sentences, filter to interoceptive + analysis-ready.

    Returns:
        (df, global_indices) — the filtered DataFrame and the row indices
        into the original parquet / embedding array.
    """
    print(f"Loading classified sentences from {path} ...")
    df = pd.read_parquet(path)
    print(f"  Total sentences: {len(df):,}")

    mask = (
        df["is_interoceptive"]
        & ~df["exclude_nondrug"]
        & ~df["exclude_few_sentences"]
    )
    global_indices = np.where(mask.values)[0]
    df = df[mask].reset_index(drop=True)
    print(f"  Interoceptive + analysis-ready: {len(df):,}")

    # Add drug_class from the report-level table.  Excluded reports are kept:
    # the topic model is class-independent; class analyses drop them later.
    df = apply_report_classes(df, drop_excluded=False)

    if sample > 0 and sample < len(df):
        rng = np.random.RandomState(seed)
        chosen = rng.choice(len(df), size=sample, replace=False)
        chosen.sort()
        df = df.iloc[chosen].reset_index(drop=True)
        global_indices = global_indices[chosen]
        print(f"  Subsampled to: {len(df):,}")

    return df, global_indices


def load_embeddings_by_indices(
    embeddings_path: str, indices: np.ndarray,
) -> np.ndarray:
    """Load specific rows from an mmap'd embedding file into a dense array."""
    print(f"Loading embeddings from {embeddings_path} ...")
    all_emb = np.load(embeddings_path, mmap_mode="r")
    print(f"  Full shape: {all_emb.shape}  dtype: {all_emb.dtype}")

    print(f"  Extracting {len(indices):,} rows into dense array ...")
    emb = np.array(all_emb[indices], dtype=np.float32)
    print(f"  Extracted shape: {emb.shape}  ({emb.nbytes / 1e9:.1f} GB)")
    return emb


# ---------------------------------------------------------------------------
# BERTopic pipeline
# ---------------------------------------------------------------------------

def build_bertopic_model(args):
    """Construct BERTopic with configured sub-models.

    Architecture notes:
    - UMAP reduces from embedding-dim to n_components using cosine metric.
    - HDBSCAN clusters in this reduced space using euclidean metric.
      This is standard practice: UMAP's output is a low-dimensional
      Euclidean space where distances approximate the original manifold.
    - PartOfSpeech filters c-TF-IDF words by spaCy POS tags, keeping
      nouns and adjectives while dropping verbs/adverbs.  This suppresses
      narrative scaffolding ("felt", "started", "really") and surfaces
      body-specific terms ("nausea", "heart", "chest").
      Note: KeyBERTInspired would be ideal but requires the document
      embedding model at inference time, which conflicts with our
      pre-computed Qwen3 embeddings.
    """
    from bertopic import BERTopic
    from bertopic.representation import PartOfSpeech
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    umap_model = UMAP(
        n_neighbors=args.n_neighbors,
        n_components=args.n_components,
        min_dist=args.min_dist,
        metric="cosine",
        random_state=args.seed,
    )

    hdbscan_model = HDBSCAN(
        min_cluster_size=args.min_topic_size,
        min_samples=args.min_samples,
        metric="euclidean",
        prediction_data=True,
    )

    # BERTopic's c-TF-IDF creates one doc per topic, so min_df is
    # relative to the number of topics, not the number of sentences.
    # Cap min_df to avoid "max_df < min_df" errors with small corpora.
    min_df = min(args.min_df, 2)
    vectorizer = CountVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=min_df,
    )

    # POS filtering: keep nouns, adjectives, and noun phrases.
    # Suppresses narrative verbs ("felt", "started") in topic labels.
    representation_model = None
    if not args.no_pos:
        representation_model = PartOfSpeech("en_core_web_sm")

    model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        representation_model=representation_model,
        calculate_probabilities=False,
        verbose=True,
    )

    return model


def fit_topics(model, sentences: list[str], embeddings: np.ndarray, nr_topics: int):
    """Fit BERTopic and optionally reduce topics."""
    print("\nFitting BERTopic ...")
    t0 = time.time()
    topics, _ = model.fit_transform(sentences, embeddings)
    elapsed = time.time() - t0
    n_topics = len(set(topics)) - (1 if -1 in topics else 0)
    n_outliers = sum(1 for t in topics if t == -1)
    print(f"  Fit complete in {elapsed:.0f}s")
    print(f"  Topics found: {n_topics}")
    print(f"  Outlier sentences: {n_outliers:,} ({n_outliers / len(topics) * 100:.1f}%)")

    if nr_topics > 0 and nr_topics < n_topics:
        print(f"\nReducing from {n_topics} to {nr_topics} topics ...")
        # reduce_topics modifies the model in place
        model.reduce_topics(sentences, nr_topics=nr_topics)
        topics = model.topics_
        n_topics = len(set(topics)) - (1 if -1 in topics else 0)
        print(f"  Topics after reduction: {n_topics}")

    return topics


def compute_umap_2d(embeddings: np.ndarray, seed: int = 42) -> np.ndarray:
    """Separate UMAP 2D reduction for scatter plots."""
    from umap import UMAP

    print("\nComputing 2D UMAP for visualization ...")
    t0 = time.time()
    reducer = UMAP(
        n_neighbors=15,
        n_components=2,
        min_dist=0.3,
        metric="cosine",
        random_state=seed,
    )
    coords = reducer.fit_transform(embeddings)
    print(f"  2D UMAP done in {time.time() - t0:.0f}s  shape={coords.shape}")
    return coords.astype(np.float32)


# ---------------------------------------------------------------------------
# Summaries & cross-tabulations
# ---------------------------------------------------------------------------

def build_topic_summary(model) -> pd.DataFrame:
    """Build a summary table of topics with top words and counts."""
    topic_info = model.get_topic_info()

    rows = []
    for _, row in topic_info.iterrows():
        tid = row["Topic"]
        if tid == -1:
            rows.append({
                "topic_id": -1,
                "name": "Outlier",
                "count": row["Count"],
                "top_words": "",
                "word_scores": "",
            })
            continue

        words_scores = model.get_topic(tid)
        if words_scores:
            words = [w for w, _ in words_scores[:10]]
            scores = [round(s, 4) for _, s in words_scores[:10]]
        else:
            words, scores = [], []

        rows.append({
            "topic_id": tid,
            "name": row.get("Name", f"Topic_{tid}"),
            "count": row["Count"],
            "top_words": ", ".join(words),
            "word_scores": ", ".join(str(s) for s in scores),
        })

    return pd.DataFrame(rows).sort_values("topic_id").reset_index(drop=True)


def build_drug_class_crosstabs(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build drug_class x topic cross-tabulations (counts and proportions).

    Rows with drug_class "Excluded" are left out (they enter no class analysis).
    Also used by topic_reduce_llm.py and src/pipeline/refresh_drug_class.py.
    """
    df = df[df["drug_class"] != EXCLUDED_CLASS]
    counts = pd.crosstab(df["drug_class"], df["topic"])
    # Normalize within each drug class (row-wise proportions)
    proportions = counts.div(counts.sum(axis=1), axis=0)
    return counts, proportions


# ---------------------------------------------------------------------------
# Save artifacts
# ---------------------------------------------------------------------------

def save_outputs(
    output_dir: Path,
    model,
    df: pd.DataFrame,
    embeddings_2d: np.ndarray,
    topic_summary: pd.DataFrame,
    drug_counts: pd.DataFrame,
    drug_proportions: pd.DataFrame,
    config: dict,
):
    """Save all outputs to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Serialized model
    model_dir = output_dir / "topic_model"
    model_dir.mkdir(exist_ok=True)
    model.save(str(model_dir), serialization="safetensors", save_ctfidf=True)
    print(f"  Saved model to {model_dir}")

    # 2. Sentences with topics
    out_path = output_dir / "sentences_with_topics.parquet"
    df.to_parquet(out_path, index=False)
    print(f"  Saved {len(df):,} rows to {out_path}")

    # 3. 2D embeddings
    emb_path = output_dir / "embeddings_2d.npy"
    np.save(emb_path, embeddings_2d)
    print(f"  Saved 2D embeddings to {emb_path}")

    # 4. Topic summary
    summary_path = output_dir / "topic_summary.csv"
    topic_summary.to_csv(summary_path, index=False)
    print(f"  Saved topic summary to {summary_path}")

    # 5. Drug-class cross-tabs
    counts_path = output_dir / "drug_class_topic_counts.csv"
    drug_counts.to_csv(counts_path)
    print(f"  Saved drug-class counts to {counts_path}")

    props_path = output_dir / "drug_class_topic_proportions.csv"
    drug_proportions.to_csv(props_path)
    print(f"  Saved drug-class proportions to {props_path}")

    # 6. Run config
    config_path = output_dir / "run_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, default=str)
    print(f"  Saved run config to {config_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="BERTopic analysis of interoceptive sentences"
    )
    parser.add_argument(
        "--classified", type=str,
        default="data/processed/classified_sentences.parquet",
        help="Path to classified sentences parquet",
    )
    parser.add_argument(
        "--embeddings", type=str,
        default="data/processed/embeddings/qwen3-embedding-4b/embeddings.npy",
        help="Path to embeddings .npy file",
    )
    parser.add_argument(
        "--output", type=str,
        default=None,
        help="Output directory (default: results/topic_analysis/<model_name>/)",
    )
    parser.add_argument("--run-name", type=str, default=None,
                        help="Custom output subdirectory name")
    parser.add_argument("--min-topic-size", type=int, default=100,
                        help="HDBSCAN min_cluster_size (default: 100)")
    parser.add_argument("--n-neighbors", type=int, default=15,
                        help="UMAP n_neighbors (default: 15)")
    parser.add_argument("--n-components", type=int, default=10,
                        help="UMAP internal components (default: 10)")
    parser.add_argument("--min-dist", type=float, default=0.0,
                        help="UMAP min_dist (default: 0.0)")
    parser.add_argument("--min-samples", type=int, default=10,
                        help="HDBSCAN min_samples (default: 10)")
    parser.add_argument("--min-df", type=int, default=10,
                        help="CountVectorizer min_df (default: 10)")
    parser.add_argument("--nr-topics", type=int, default=0,
                        help="Reduce to N topics, 0=no reduction (default: 0)")
    parser.add_argument("--sample", type=int, default=0,
                        help="Subsample N sentences for dev, 0=all (default: 0)")
    parser.add_argument("--no-pos", action="store_true",
                        help="Disable POS filtering (use raw c-TF-IDF)")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # Resolve output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        model_name = Path(args.embeddings).parent.name
        subdir = args.run_name if args.run_name else model_name
        output_dir = Path("results/topic_analysis") / subdir

    print("=" * 60)
    print("BERTOPIC ANALYSIS — INTEROCEPTIVE SENTENCES")
    print("=" * 60)
    print(f"  Classified:      {args.classified}")
    print(f"  Embeddings:      {args.embeddings}")
    print(f"  Output:          {output_dir}")
    print(f"  min_topic_size:  {args.min_topic_size}")
    print(f"  n_neighbors:     {args.n_neighbors}")
    print(f"  n_components:    {args.n_components}")
    print(f"  min_dist:        {args.min_dist}")
    print(f"  min_samples:     {args.min_samples}")
    print(f"  min_df:          {args.min_df}")
    print(f"  nr_topics:       {args.nr_topics}")
    print(f"  sample:          {args.sample}")
    print(f"  seed:            {args.seed}")
    print()

    t_start = time.time()

    # Step 1: Load sentences (returns global indices into the full parquet)
    df, global_indices = load_interoceptive_sentences(
        args.classified, sample=args.sample, seed=args.seed,
    )
    sentences = df["sentence"].tolist()

    # Step 2: Load matching embeddings (global_indices maps into the .npy file)
    embeddings = load_embeddings_by_indices(args.embeddings, global_indices)

    assert len(df) == embeddings.shape[0], (
        f"Mismatch: {len(df)} sentences vs {embeddings.shape[0]} embeddings"
    )

    # Step 3: Build and fit BERTopic
    model = build_bertopic_model(args)
    topics = fit_topics(model, sentences, embeddings, args.nr_topics)
    df["topic"] = topics

    # Step 4: 2D UMAP for visualization
    embeddings_2d = compute_umap_2d(embeddings, seed=args.seed)
    df["umap_x"] = embeddings_2d[:, 0]
    df["umap_y"] = embeddings_2d[:, 1]

    # Step 5: Summaries
    print("\nBuilding topic summary ...")
    topic_summary = build_topic_summary(model)
    print(f"  {len(topic_summary)} topics (including outlier)")

    print("Building drug-class cross-tabulations ...")
    drug_counts, drug_proportions = build_drug_class_crosstabs(df)

    # Step 6: Save
    elapsed = time.time() - t_start
    config = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "output_dir": str(output_dir),
        "n_sentences": len(df),
        "n_topics": len(set(topics)) - (1 if -1 in topics else 0),
        "n_outliers": sum(1 for t in topics if t == -1),
        "embedding_dim": int(embeddings.shape[1]),
        "elapsed_seconds": round(elapsed, 1),
    }

    print(f"\nSaving outputs to {output_dir} ...")
    save_outputs(
        output_dir, model, df, embeddings_2d,
        topic_summary, drug_counts, drug_proportions, config,
    )

    # Print summary
    print()
    print("=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"  Sentences:  {len(df):,}")
    print(f"  Topics:     {config['n_topics']}")
    print(f"  Outliers:   {config['n_outliers']:,} ({config['n_outliers'] / len(df) * 100:.1f}%)")
    print(f"  Elapsed:    {elapsed:.0f}s")
    print(f"  Output:     {output_dir}")
    print()
    print("Top 10 topics:")
    top10 = topic_summary[topic_summary["topic_id"] != -1].head(10)
    for _, r in top10.iterrows():
        words = r["top_words"][:60]
        print(f"  #{r['topic_id']:<4} ({r['count']:>6,}) {words}")


if __name__ == "__main__":
    main()
