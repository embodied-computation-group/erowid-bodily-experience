"""
Materialise the report-level drug-class table.

Writes data/processed/report_classes.parquet with one row per report in
data/reports.parquet:

    exp_id      str   Erowid report id
    drug_key    str   primary Erowid substance key (as stored, mixed case)
    drug_class  str   one of the eight classes, "Other", or "Excluded"
    class_rule  str   which rule set the class (see CLASS_RULES in pipeline_config.py):
                      map | nondrug | excluded_key | harmala_cosubstance_kept |
                      harmala_excluded | manual_excluded

The table is text-free (no report or title text) and is the single source of
drug class for every analysis: readers call
`pipeline_config.apply_report_classes(df)`, which joins on exp_id.  The rules
themselves live in `pipeline_config.classify_reports` (map, harmala
co-substance rule, excluded vaults, manual exclusions).

After rebuilding, run `src/pipeline/refresh_drug_class.py` so the materialised
drug_class columns in sentences_with_topics.parquet follow.

Usage:
    .venv/Scripts/python.exe src/pipeline/build_report_classes.py
    .venv/Scripts/python.exe src/pipeline/build_report_classes.py --check
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.pipeline.pipeline_config import (  # noqa: E402
    CLASS_RULES,
    DRUG_CLASS_MAP,
    EXCLUDED_CLASS,
    MANUAL_EXCLUDED_EXP_IDS,
    REPORT_CLASSES_PATH,
    REPORTS_PATH,
    classify_reports,
)

OUT = _root / REPORT_CLASSES_PATH
COLS = ["exp_id", "drug_key", "substance", "dose_substances_unique"]


def build() -> pd.DataFrame:
    reports = pd.read_parquet(_root / REPORTS_PATH, columns=COLS)
    rc = classify_reports(reports)
    assert len(rc) == len(reports) and rc["exp_id"].is_unique
    assert set(rc["class_rule"]) <= set(CLASS_RULES), set(rc["class_rule"])
    assert list(rc.columns) == ["exp_id", "drug_key", "drug_class", "class_rule"]
    return rc


def summarise(rc: pd.DataFrame) -> None:
    print(f"  {len(rc):,} reports, {len(DRUG_CLASS_MAP)} DRUG_CLASS_MAP entries, "
          f"{len(MANUAL_EXCLUDED_EXP_IDS)} manual exclusions")
    print("\n  class_rule counts")
    print(rc["class_rule"].value_counts().to_string())
    print("\n  drug_class counts")
    print(rc["drug_class"].value_counts().to_string())
    h = rc[rc["class_rule"].str.startswith("harmala")]
    print("\n  harmala / B. caapi")
    print(pd.crosstab(h["drug_key"], h["class_rule"], margins=True).to_string())
    ex = rc[rc["drug_class"] == EXCLUDED_CLASS]
    print(f"\n  Excluded: {len(ex):,} reports")
    print(ex.groupby(["class_rule", "drug_key"]).size().to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="rebuild in memory and compare with the file on disk; write nothing")
    args = ap.parse_args()

    rc = build()
    summarise(rc)
    if args.check:
        if not OUT.exists():
            raise SystemExit(f"\nCHECK FAILED: {OUT} does not exist")
        old = pd.read_parquet(OUT)
        same = old.reset_index(drop=True).equals(rc.reset_index(drop=True))
        print(f"\nCHECK {'OK: file is current' if same else 'FAILED: file is stale'}")
        raise SystemExit(0 if same else 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rc.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT.relative_to(_root).as_posix()}")


if __name__ == "__main__":
    main()
