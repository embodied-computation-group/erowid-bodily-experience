"""
Text preprocessing module for Erowid trip reports.
Based on methodology from Noah et al. (2024) - adapted for interoceptive analysis.
"""

import os
import re
from pathlib import Path
from bs4 import BeautifulSoup
import pandas as pd
from tqdm import tqdm


def clean_html(text: str) -> str:
    """Remove HTML markup from text using BeautifulSoup."""
    soup = BeautifulSoup(text, 'html.parser')
    return soup.get_text()


def split_into_sentences(text: str) -> list[str]:
    """
    Split text into sentences at period characters.

    Exceptions (following Noah et al. 2024):
    - Period between two numerals (assumed decimal point)
    - Adjacent periods (assumed ellipsis)
    """
    # Replace decimal points with placeholder
    text = re.sub(r'(\d)\.(\d)', r'\1<DECIMAL>\2', text)

    # Replace ellipsis with placeholder
    text = re.sub(r'\.{2,}', '<ELLIPSIS>', text)

    # Split on periods followed by space and capital letter, or end of string
    sentences = re.split(r'\.(?:\s+|$)', text)

    # Restore decimal points and ellipsis
    sentences = [s.replace('<DECIMAL>', '.').replace('<ELLIPSIS>', '...').strip()
                 for s in sentences if s.strip()]

    return sentences


def load_report(file_path: str) -> str:
    """Load a single report from a text file."""
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return ""


def process_reports_directory(base_dir: str, min_reports_per_substance: int = 30) -> pd.DataFrame:
    """
    Process all reports from a directory structure.

    Expected structure:
    base_dir/
        substance1/
            report1.txt
            report2.txt
        substance2/
            ...

    Args:
        base_dir: Path to directory containing substance folders
        min_reports_per_substance: Minimum number of reports to include a substance

    Returns:
        DataFrame with columns: substance, report_id, sentence_id, sentence, report_text
    """
    base_path = Path(base_dir)
    records = []

    # Get all substance directories
    substance_dirs = [d for d in base_path.iterdir() if d.is_dir()]

    # Filter by minimum report count
    valid_substances = []
    for subst_dir in substance_dirs:
        report_files = list(subst_dir.glob('*.txt'))
        if len(report_files) >= min_reports_per_substance:
            valid_substances.append((subst_dir, report_files))

    print(f"Found {len(valid_substances)} substances with >= {min_reports_per_substance} reports")

    for subst_dir, report_files in tqdm(valid_substances, desc="Processing substances"):
        substance = subst_dir.name

        for report_file in report_files:
            report_id = report_file.stem

            # Load and clean report
            raw_text = load_report(report_file)
            clean_text = clean_html(raw_text)

            # Split into sentences
            sentences = split_into_sentences(clean_text)

            # Create records for each sentence
            for sent_idx, sentence in enumerate(sentences):
                if len(sentence) > 5:  # Filter very short sentences
                    records.append({
                        'substance': substance,
                        'report_id': report_id,
                        'sentence_id': sent_idx,
                        'sentence': sentence,
                        'report_file': str(report_file)
                    })

    df = pd.DataFrame(records)
    print(f"Created dataset with {len(df)} sentences from {df['report_id'].nunique()} reports")

    return df


def get_dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Generate summary statistics by substance (similar to Noah et al. Table 1)."""
    summary = df.groupby('substance').agg(
        num_reports=('report_id', 'nunique'),
        total_sentences=('sentence_id', 'count'),
        mean_sentences_per_report=('sentence_id', lambda x: len(x) / df.loc[x.index, 'report_id'].nunique()),
    ).reset_index()

    # Calculate per-report stats
    report_stats = df.groupby(['substance', 'report_id']).size().reset_index(name='sentences')
    summary_stats = report_stats.groupby('substance')['sentences'].agg(['std', 'min', 'median', 'max'])

    summary = summary.merge(summary_stats, on='substance')
    summary.columns = ['substance', 'num_reports', 'total_sentences', 'mean_sentences_per_report',
                       'std_sentences', 'min_sentences', 'median_sentences', 'max_sentences']

    return summary.sort_values('num_reports', ascending=False)


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = "./erowid-lsa/experiences"

    df = process_reports_directory(data_dir)
    print("\nDataset Summary:")
    print(get_dataset_summary(df))
