"""Build the text-free model table for the cardiac -> anxiety -> Difficult mediation.

One row per report that

  * has at least one non-outlier topic sentence (the Fig. 4 population),
  * is tagged Difficult or Positive under the mainline difficult-dominant rule
    (DIFFICULTY_CATS in src/core/style.py; ties break toward Difficult, as in
    src/visualization/difficulty_domain_deepdive.py::load_data),
  * has a report-level class that is not Excluded and not Other,
  * has a masked dimension rating (version "M").

Columns (no text): exp_id, drug_class, cardiac (raw share, z-scored in R),
anxiety, paranoia (masked 0-4 ratings, raw), difficult (1 Difficult, 0 Positive).

The group Ns before dropping Other are asserted against numbers.json
(difficulty.n_per_group_mainline), and the difficulty column of the
dimension-ratings manifest is checked report by report against the mainline rule.

Run from the repo root:
    .venv/Scripts/python.exe src/analysis/mediation/prep_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.core.style import DIFFICULTY_CATS  # noqa: E402
from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402

TOPICS = ROOT / "results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet"
MANIFEST = ROOT / "data/processed/paid_run_staging/dimensions/manifest.parquet"
RATINGS = ROOT / "results/revision/dimension_ratings/ratings_full_wide.parquet"
NUMBERS = ROOT / "registry/numbers.json"
OUT = ROOT / "data/processed/mediation/model_data.csv"

DROP_CLASSES = ["Other"]  # "Excluded" is dropped by apply_report_classes


def difficulty_label(cats) -> str | None:
    """Mainline difficult-dominant rule (ties toward Difficult)."""
    c = set() if cats is None else set(cats)
    if c & set(DIFFICULTY_CATS["Difficult"]):
        return "Difficult"
    if c & set(DIFFICULTY_CATS["Positive"]):
        return "Positive"
    return None


def main() -> None:
    # --- Fig. 4 population, cardiac share, mainline difficulty ------------
    t = pd.read_parquet(TOPICS, columns=["exp_id", "topic", "intero_domain", "categories"])
    t["exp_id"] = t["exp_id"].astype(str)
    t = apply_report_classes(t)                    # report-level class; drops Excluded
    t = t[t["topic"] != -1]
    # cardiac share over all topic-assigned sentences (the Fig. 4 denominator)
    cardiac = (t["intero_domain"] == "cardiac").groupby(t["exp_id"]).mean().rename("cardiac")
    rep = t.drop_duplicates("exp_id").set_index("exp_id")[["drug_class", "categories"]]
    rep["difficulty"] = rep["categories"].map(difficulty_label)
    rep = rep.drop(columns="categories").join(cardiac)
    print(f"reports with >=1 topic sentence (Excluded dropped): {len(rep):,}")

    # --- check 1: group Ns against numbers.json ---------------------------
    want = json.loads(NUMBERS.read_text(encoding="utf-8"))["difficulty"]["n_per_group_mainline"]["value"]
    got = rep["difficulty"].value_counts().to_dict()
    for g in ("Difficult", "Positive"):
        print(f"  {g:<10} computed {got.get(g, 0):>6,}  numbers.json {want[g]:>6,}")
        assert got.get(g, 0) == want[g], f"difficulty group {g} does not match numbers.json"

    # --- check 2: manifest difficulty vs mainline rule ---------------------
    m = pd.read_parquet(MANIFEST, columns=["exp_id", "difficulty"])
    m["exp_id"] = m["exp_id"].astype(str)
    m = m.set_index("exp_id")["difficulty"].replace("Untagged", pd.NA)
    both = rep[["difficulty"]].join(m.rename("manifest"), how="outer")
    only_rep = both["manifest"].isna() & both["difficulty"].notna() & ~both.index.isin(m.index)
    common = both.index.isin(rep.index) & both.index.isin(m.index)
    mism = both[common & (both["difficulty"].fillna("none") != both["manifest"].fillna("none"))]
    print(f"  manifest check: {int(common.sum()):,} common reports, {len(mism):,} label mismatches, "
          f"{int(only_rep.sum()):,} tagged reports missing from manifest, "
          f"{int((~both.index.isin(rep.index)).sum()):,} manifest reports outside the population "
          f"(Excluded)")
    assert len(mism) == 0 and only_rep.sum() == 0, "manifest difficulty differs from the mainline rule"

    # --- ratings (masked) ---------------------------------------------------
    r = pd.read_parquet(RATINGS)
    r["exp_id"] = r["exp_id"].astype(str)
    r = (r[r["version"] == "M"].set_index("exp_id")[["anxiety", "paranoia_loss_of_control"]]
         .rename(columns={"paranoia_loss_of_control": "paranoia"}).astype(float))

    d = rep[rep["difficulty"].notna()].join(r, how="left")
    n_missing = int(d[["anxiety", "paranoia"]].isna().any(axis=1).sum())
    print(f"tagged reports: {len(d):,}; without a masked rating: {n_missing}")
    assert n_missing == 0, "tagged reports without a masked rating"
    n_other = int(d["drug_class"].isin(DROP_CLASSES).sum())
    d = d[~d["drug_class"].isin(DROP_CLASSES)]
    print(f"dropped Other: {n_other:,} reports")

    d["difficult"] = (d["difficulty"] == "Difficult").astype(int)
    d["drug_class"] = d["drug_class"].str.replace(" ", "_")
    d = d.drop(columns="difficulty").reset_index()[
        ["exp_id", "drug_class", "cardiac", "anxiety", "paranoia", "difficult"]]
    d = d.sort_values("exp_id").reset_index(drop=True)
    assert d.notna().all().all()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)}: n = {len(d):,} "
          f"(Difficult {int(d.difficult.sum()):,}, Positive {int((1 - d.difficult).sum()):,})")
    print(d["drug_class"].value_counts().to_dict())


if __name__ == "__main__":
    main()
