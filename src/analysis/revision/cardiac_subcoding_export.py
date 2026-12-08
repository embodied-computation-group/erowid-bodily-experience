"""Text-free export of the cardiac sentence coding run.

Joins the parsed model answers with the request manifest and writes a tracked
parquet with no sentence text and no raw model output, so Fig. 5 can be
regenerated without the gitignored staging folder.

Inputs (gitignored staging, written by paid_runs/stage_cardiac.py and
paid_runs/parse_results.py):
    data/processed/paid_run_staging/cardiac/parsed.parquet
    data/processed/paid_run_staging/cardiac/manifest.parquet

Output (tracked):
    results/revision/cardiac_subcoding/cardiac_codes.parquet
        exp_id, sentence_id, drug_class, staged_drug_class, topic, direction,
        appraisal, not_cardiac, parse_status
    One row per request (8,068), including parse failures and reports whose
    class is now "Excluded", so the exclusions stay auditable downstream.
    `drug_class` is the current report-level class (pipeline_config,
    data/processed/report_classes.parquet); `staged_drug_class` is the class
    the manifest stored at staging time (the taxonomy then in force), kept only so
    the request counts can be checked against the staging review note.

Usage:
    .venv/Scripts/python.exe src/analysis/revision/cardiac_subcoding_export.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402

STAGING = _root / "data" / "processed" / "paid_run_staging" / "cardiac"
OUT_DIR = _root / "results" / "revision" / "cardiac_subcoding"
OUT_PATH = OUT_DIR / "cardiac_codes.parquet"

COLUMNS = ["exp_id", "sentence_id", "drug_class", "staged_drug_class", "topic",
           "direction", "appraisal", "not_cardiac", "parse_status"]
DIRECTIONS = ["increased", "decreased", "irregular", "unspecified"]
APPRAISALS = ["threatening", "neutral", "positive"]
N_REQUESTS = 8068


def main() -> int:
    parsed = pd.read_parquet(STAGING / "parsed.parquet")
    manifest = pd.read_parquet(STAGING / "manifest.parquet")
    assert len(parsed) == N_REQUESTS and len(manifest) == N_REQUESTS
    assert parsed["custom_id"].is_unique and manifest["custom_id"].is_unique

    df = manifest[["custom_id", "exp_id", "sentence_id", "drug_class", "topic"]].merge(
        parsed[["custom_id", "exp_id", "sentence_id", "direction", "appraisal",
                "not_cardiac", "parse_status"]],
        on="custom_id", how="inner", validate="one_to_one",
        suffixes=("", "_parsed"))
    assert len(df) == N_REQUESTS
    assert (df["exp_id"] == df["exp_id_parsed"]).all()
    assert (df["sentence_id"] == df["sentence_id_parsed"]).all()

    ok = df["parse_status"] == "ok"
    assert df.loc[ok, "direction"].isin(DIRECTIONS).all()
    assert df.loc[ok, "appraisal"].isin(APPRAISALS).all()
    assert df.loc[ok, "not_cardiac"].notna().all()
    assert df.loc[~ok, ["direction", "appraisal"]].isna().all().all()

    df = df.rename(columns={"drug_class": "staged_drug_class"})
    df["exp_id"] = df["exp_id"].astype(str)
    df = apply_report_classes(df, drop_excluded=False)  # Excluded kept, flagged by class
    out = df[COLUMNS].copy()
    out["direction"] = pd.Categorical(out["direction"].astype("object"),
                                      categories=DIRECTIONS)
    out["appraisal"] = pd.Categorical(out["appraisal"].astype("object"),
                                      categories=APPRAISALS)
    out["not_cardiac"] = out["not_cardiac"].astype("boolean")
    out = out.sort_values(["exp_id", "sentence_id"]).reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)

    n_ok = int(ok.sum())
    n_card = int((ok & (df["not_cardiac"] == False)).sum())  # noqa: E712
    print(f"wrote {OUT_PATH.relative_to(_root)}")
    print(f"  rows {len(out):,}; parse ok {n_ok:,}; "
          f"ok and cardiac {n_card:,}; not_cardiac {n_ok - n_card:,}")
    print(out["parse_status"].value_counts().to_string())
    print("  staged class -> current class (rows that moved):")
    moved = out[out["staged_drug_class"] != out["drug_class"]]
    print(moved.groupby(["staged_drug_class", "drug_class"]).size().to_string()
          if len(moved) else "    none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
