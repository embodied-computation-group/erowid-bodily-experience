"""
Convert trip reports to sentence-level data with metadata.

Transforms 40k+ reports into 2M+ sentences while retaining all metadata.
Uses multiprocessing for efficient parallel processing.

Usage:
    python src/pipeline/reports_to_sentences.py [options]

    Options:
        --input PATH      Path to reports parquet (default: data/reports.parquet)
        --output PATH     Output path for sentences parquet
        --workers N       Number of parallel workers (default: CPU count)
        --sample N        Process only N reports (for testing)
        --chunk-size N    Rows per processing chunk (default: 1000)
"""

import argparse
import multiprocessing as mp
import re
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm
import nltk
from nltk.tokenize import sent_tokenize

# Ensure punkt tokenizer is available
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


def clean_text(text: str) -> str:
    """Clean and normalize report text."""
    if not text or not isinstance(text, str):
        return ""

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove excessive punctuation
    text = re.sub(r'([.!?]){3,}', r'\1\1\1', text)
    return text.strip()


def split_sentences(text: str, min_length: int = 10, max_length: int = 2000) -> list[str]:
    """
    Split text into sentences using NLTK's sent_tokenize.

    Args:
        text: Input text to split
        min_length: Minimum sentence length (chars)
        max_length: Maximum sentence length (chars)

    Returns:
        List of cleaned sentences
    """
    if not text:
        return []

    text = clean_text(text)

    # Use NLTK's sentence tokenizer (handles abbreviations, etc.)
    sentences = sent_tokenize(text)

    # Clean and filter
    result = []
    for sent in sentences:
        sent = sent.strip()
        if len(sent) < min_length:
            continue
        # Truncate very long "sentences" (likely parsing errors)
        if len(sent) > max_length:
            sent = sent[:max_length] + "..."
        result.append(sent)

    return result


def process_single_report(args: tuple) -> list[dict]:
    """
    Process a single report into sentences.

    Args:
        args: Tuple of (row_dict, metadata_cols)

    Returns:
        List of sentence dicts with metadata
    """
    row, metadata_cols = args

    text = row.get('text', '')
    sentences = split_sentences(text)

    if not sentences:
        return []

    # Build metadata dict (excluding text)
    metadata = {col: row.get(col) for col in metadata_cols if col != 'text'}

    # Create sentence records
    records = []
    for idx, sentence in enumerate(sentences):
        record = {
            'sentence_id': idx,
            'sentence': sentence,
            'sentence_length': len(sentence),
            **metadata
        }
        records.append(record)

    return records


def init_worker():
    """Initialize worker process."""
    pass


def process_chunk(chunk_df: pd.DataFrame, metadata_cols: list, n_workers: int) -> list[dict]:
    """Process a chunk of reports in parallel."""
    # Prepare data as list of tuples
    data = [(row.to_dict(), metadata_cols) for _, row in chunk_df.iterrows()]

    # Process in parallel
    with mp.Pool(processes=n_workers, initializer=init_worker) as pool:
        results = pool.map(process_single_report, data, chunksize=50)

    # Flatten results
    all_records = []
    for records in results:
        all_records.extend(records)

    return all_records


def reports_to_sentences(
    input_path: str,
    output_path: str,
    n_workers: Optional[int] = None,
    sample: Optional[int] = None,
    chunk_size: int = 1000
) -> pd.DataFrame:
    """
    Convert reports to sentence-level data.

    Args:
        input_path: Path to reports parquet
        output_path: Path for output sentences parquet
        n_workers: Number of parallel workers
        sample: Optional sample size for testing
        chunk_size: Number of reports per processing chunk

    Returns:
        DataFrame with sentence-level data
    """
    if n_workers is None:
        n_workers = mp.cpu_count()

    # Load reports
    print(f"Loading reports from {input_path}...")
    df = pd.read_parquet(input_path)
    print(f"Loaded {len(df):,} reports")

    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=42)
        print(f"Sampled {len(df):,} reports for testing")

    # Determine metadata columns
    metadata_cols = [col for col in df.columns if col != 'text']
    print(f"Metadata columns: {len(metadata_cols)}")

    # Process in chunks to manage memory
    n_chunks = (len(df) + chunk_size - 1) // chunk_size
    all_sentences = []

    print(f"\nProcessing {len(df):,} reports in {n_chunks} chunks with {n_workers} workers...")

    for i in tqdm(range(n_chunks), desc="Chunks"):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, len(df))
        chunk = df.iloc[start_idx:end_idx]

        chunk_sentences = process_chunk(chunk, metadata_cols, n_workers)
        all_sentences.extend(chunk_sentences)

    # Create DataFrame
    print(f"\nCreating DataFrame with {len(all_sentences):,} sentences...")
    sentences_df = pd.DataFrame(all_sentences)

    # Reorder columns
    col_order = ['exp_id', 'sentence_id', 'sentence', 'sentence_length'] + \
                [c for c in metadata_cols if c not in ['exp_id']]
    col_order = [c for c in col_order if c in sentences_df.columns]
    sentences_df = sentences_df[col_order]

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sentences_df.to_parquet(output_path, index=False)
    print(f"Saved to {output_path}")

    # Also save a smaller CSV sample for inspection
    csv_sample_path = output_path.with_suffix('.sample.csv')
    sentences_df.head(10000).to_csv(csv_sample_path, index=False)
    print(f"Saved sample to {csv_sample_path}")

    # Print stats
    print(f"\n=== Statistics ===")
    print(f"Total reports: {df['exp_id'].nunique():,}")
    print(f"Total sentences: {len(sentences_df):,}")
    print(f"Mean sentences/report: {len(sentences_df) / df['exp_id'].nunique():.1f}")
    print(f"Mean sentence length: {sentences_df['sentence_length'].mean():.1f} chars")
    print(f"Median sentence length: {sentences_df['sentence_length'].median():.1f} chars")

    return sentences_df


def main():
    parser = argparse.ArgumentParser(
        description="Convert trip reports to sentence-level data"
    )
    parser.add_argument(
        "--input", type=str,
        default="data/reports.parquet",
        help="Path to reports parquet file"
    )
    parser.add_argument(
        "--output", type=str,
        default="data/processed/sentences.parquet",
        help="Output path for sentences parquet"
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Number of parallel workers (default: CPU count)"
    )
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Process only N reports (for testing)"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=1000,
        help="Reports per processing chunk (default: 1000)"
    )

    args = parser.parse_args()

    reports_to_sentences(
        input_path=args.input,
        output_path=args.output,
        n_workers=args.workers,
        sample=args.sample,
        chunk_size=args.chunk_size
    )


if __name__ == "__main__":
    mp.freeze_support()  # Required for Windows
    main()
