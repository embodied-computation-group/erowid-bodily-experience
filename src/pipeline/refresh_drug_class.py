"""
Refresh the materialized `drug_class` column in stored analysis artifacts.

Some artifacts carry `drug_class` as a stored column (`sentences_with_topics.parquet`
and the `drug_class x topic` cross-tabs written beside it).  When the class
rules change (DRUG_CLASS_MAP or the report-level rules in pipeline_config.py),
rebuild `data/processed/report_classes.parquet` with
`src/pipeline/build_report_classes.py` first, then run this script.

This script sets `drug_class` from the report-level table (join on exp_id,
`pipeline_config.apply_report_classes`, Excluded rows KEPT with the class
"Excluded") and rewrites the column in place.  Nothing is backed up: the
parquet is regenerable (`topic_analysis.py` / `topic_reduce_llm.py`) and the
table is deterministic, so the operation is idempotent.  The two
`drug_class_topic_*.csv` cross-tabs in each directory are rebuilt with
`topic_analysis.build_drug_class_crosstabs` (which leaves out "Excluded").

Every class-level reader also calls `apply_report_classes` itself, so the
stored column is a convenience cache, never the definition.  Not touched:
`data/processed/classified_sentences*.parquet` (no drug_class column) and the
frozen labeling samples / `llm_labels*.parquet`, whose stored `drug_class` is
display-only and whose SHA-256 digests are recorded in data/README.md.

Usage:
    .venv/Scripts/python.exe src/pipeline/refresh_drug_class.py
    .venv/Scripts/python.exe src/pipeline/refresh_drug_class.py --dry-run
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.analysis.topic_analysis import build_drug_class_crosstabs  # noqa: E402
from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402

# Directories holding a sentences_with_topics.parquet with a stored drug_class.
TARGET_DIRS = [
    _root / "results" / "topic_analysis" / "pos-repr" / "llm_reduced",
    _root / "results" / "topic_analysis" / "pos-repr",
    _root / "results" / "topic_analysis" / "qwen3-embedding-4b",
]


def refresh_dir(d: Path, dry_run: bool = False) -> bool:
    parquet = d / "sentences_with_topics.parquet"
    if not parquet.exists():
        print(f"\n{parquet.relative_to(_root).as_posix()}  -- MISSING, skipped")
        return False

    print(f"\n{parquet.relative_to(_root).as_posix()}")
    df = pd.read_parquet(parquet)
    if "drug_class" not in df.columns:
        print("  no drug_class column, skipped")
        return False

    before = df["drug_class"].value_counts()
    new = apply_report_classes(df[["exp_id"]], drop_excluded=False)["drug_class"]
    after = new.value_counts()

    classes = sorted(set(before.index) | set(after.index))
    width = max(len(c) for c in classes)
    n_changed = int((df["drug_class"] != new).sum())
    print(f"  {len(df):,} rows, {n_changed:,} sentences change class")
    print(f"  {'class'.ljust(width)}  {'before':>9}  {'after':>9}  {'delta':>8}")
    for c in classes:
        b = int(before.get(c, 0))
        a = int(after.get(c, 0))
        flag = "  <--" if a != b else ""
        print(f"  {c.ljust(width)}  {b:>9,}  {a:>9,}  {a - b:>+8,}{flag}")

    if n_changed == 0:
        print("  already current, nothing written")
        return False
    if dry_run:
        print("  --dry-run: nothing written")
        return False

    df["drug_class"] = new
    df.to_parquet(parquet, index=False)
    print(f"  rewrote {parquet.name}")

    # Cross-tabs are a pure function of (drug_class, topic) on this frame.
    counts, proportions = build_drug_class_crosstabs(df)
    for name, table in (
        ("drug_class_topic_counts.csv", counts),
        ("drug_class_topic_proportions.csv", proportions),
    ):
        path = d / name
        if path.exists():
            table.to_csv(path)
            print(f"  rewrote {name}")
        else:
            print(f"  {name} absent, not created")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="report before/after counts without writing")
    args = ap.parse_args()

    print("=" * 72)
    print("  REFRESH MATERIALIZED drug_class")
    print("=" * 72)

    n = sum(refresh_dir(d, args.dry_run) for d in TARGET_DIRS)
    print(f"\nDone. {n} director{'y' if n == 1 else 'ies'} rewritten.")


if __name__ == "__main__":
    main()
