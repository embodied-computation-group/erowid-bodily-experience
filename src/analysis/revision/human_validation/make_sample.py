"""Draw the stratified human-validation sample from the 20,000 LLM-labelled sentences.

Design: 9 drug-class labels (8 analysed classes + Other) x 3 classifier-score
strata (>= 0.75; 0.30-0.75; < 0.30) x 50 sentences = 1,350, seed 42. Within a
cell, held-out-split sentences are preferred; the training split fills a cell
only when the held-out pool is short. Cells with fewer than 50 sentences in
total are taken whole and reported as shortfalls.

Only analysis-ready sentences are eligible (not exclude_nondrug, not
exclude_few_sentences), so the sample and the reweighting population match.

The train/held-out split is reproduced from src/pipeline/classify.py (no split
indices are saved on disk): train_test_split(test_size=0.2, random_state=42,
stratify=label) over llm_labels.parquet rows with label in {0, 1}, in file
order. The reproduction is checked against the held-out classifier metrics.

Run from the repo root:
    .venv/Scripts/python.exe src/analysis/revision/human_validation/make_sample.py

FROZEN SAMPLE.  The sample on disk was drawn on 2026-10-08 (commit e2e4459)
with the drug classes then in force, and raters have rated it.
This script now takes classes from the report-level table, so rerunning it
would draw a DIFFERENT sample; it therefore refuses to overwrite an existing
sample.parquet unless --force is given.  merge_ratings.py keeps the stored
strata for weights and bootstrap and regroups by the current class.

Writes (text-bearing, gitignored):
    data/processed/human_validation/sample.parquet
    data/processed/human_validation/sample.csv
Writes (text-free):
    results/revision/human_validation/sample_cells.csv
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

_root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_root))

from src.core.style import DRUG_CLASS_ORDER_ALL  # noqa: E402
from src.pipeline.pipeline_config import (  # noqa: E402
    CLASSIFICATION_THRESHOLD,
    CLASSIFIED_PATH,
    LABELS_PATH,
    apply_report_classes,
)

SEED = 42
PER_CELL = 50
LOW_CUT = 0.30
HIGH_CUT = CLASSIFICATION_THRESHOLD  # 0.75
STRATA = ["high", "mid", "low"]  # >=0.75 ; 0.30<=p<0.75 ; <0.30

OUT_DIR = _root / "data" / "processed" / "human_validation"
RES_DIR = _root / "results" / "revision" / "human_validation"

COLUMNS = [
    "item_id", "exp_id", "sentence_id", "sentence", "drug_class", "score_stratum",
    "interoceptive_prob", "llm_label", "split", "weight",
]


def assert_ignored(path: Path) -> None:
    """Refuse to write text-bearing files outside a gitignored location."""
    r = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=_root)
    if r.returncode != 0:
        raise SystemExit(f"Refusing to write text to a non-ignored path: {path}")


def stratum(p: pd.Series) -> pd.Series:
    return pd.Series(
        np.select([p >= HIGH_CUT, p >= LOW_CUT], ["high", "mid"], default="low"),
        index=p.index,
    )


def reproduce_split(labels: pd.DataFrame) -> np.ndarray:
    """Return a boolean held-out mask aligned to `labels` (rows with label in {0,1})."""
    pos = np.arange(len(labels))
    _, test_pos = train_test_split(
        pos, test_size=0.2, random_state=42, stratify=labels["label"].values
    )
    mask = np.zeros(len(labels), dtype=bool)
    mask[test_pos] = True
    return mask


def main() -> None:
    if (OUT_DIR / "sample.parquet").exists() and "--force" not in sys.argv[1:]:
        raise SystemExit(
            f"{OUT_DIR / 'sample.parquet'} exists and has been rated; it is frozen. "
            "Rerunning would draw a different sample under the current taxonomy. "
            "Pass --force only to deliberately replace it.")
    labels = pd.read_parquet(_root / LABELS_PATH)
    labels = labels[labels["label"].isin([0, 1])].reset_index(drop=True)
    labels["split"] = np.where(reproduce_split(labels), "heldout", "train")

    cols = ["exp_id", "sentence_id", "sentence", "drug_key", "interoceptive_prob",
            "exclude_nondrug", "exclude_few_sentences"]
    corpus = pd.read_parquet(_root / CLASSIFIED_PATH, columns=cols)
    print(f"Corpus: {len(corpus):,} sentences")

    # labels.idx is the row index into sentences/embeddings, which classify.py
    # preserves in classified_sentences.parquet.
    sub = corpus.iloc[labels["idx"].values].reset_index(drop=True)
    if not (sub["sentence"].values == labels["sentence"].values).all():
        raise SystemExit("idx join failed: sentence text mismatch")
    labels = pd.concat(
        [labels[["idx", "label", "split"]],
         sub[["exp_id", "sentence_id", "sentence", "drug_key", "interoceptive_prob",
              "exclude_nondrug", "exclude_few_sentences"]]],
        axis=1,
    )
    labels = apply_report_classes(labels, drop_excluded=False)  # Excluded is no stratum below
    labels["score_stratum"] = stratum(labels["interoceptive_prob"])

    # Check the split reproduction against the published held-out metrics.
    ho = labels[labels["split"] == "heldout"]
    pred = ho["interoceptive_prob"] >= HIGH_CUT
    y = ho["label"] == 1
    tp = (pred & y).sum()
    prec, rec = tp / pred.sum(), tp / y.sum()
    acc = (pred == y).mean()
    print(f"Held-out n={len(ho):,}  at {HIGH_CUT}: acc {acc:.3f} prec {prec:.3f} "
          f"rec {rec:.3f} F1 {2 * prec * rec / (prec + rec):.3f}")

    # Eligible pool: analysis-ready only.
    ready = ~(labels["exclude_nondrug"] | labels["exclude_few_sentences"])
    pool = labels[ready].copy()
    print(f"Labelled, analysis-ready: {len(pool):,} of {len(labels):,}")

    # Corpus counts per cell (analysis-ready) for prevalence weights.
    c_ready = corpus[~(corpus["exclude_nondrug"] | corpus["exclude_few_sentences"])]
    c_cells = (
        pd.DataFrame({"drug_class": apply_report_classes(
                          c_ready[["exp_id"]], drop_excluded=False)["drug_class"].values,
                      "score_stratum": stratum(c_ready["interoceptive_prob"]).values})
        .value_counts().rename("corpus_n")
    )
    del corpus, c_ready

    rng = np.random.default_rng(SEED)
    picks, cells = [], []
    for cls in DRUG_CLASS_ORDER_ALL:
        for st in STRATA:
            cell = pool[(pool["drug_class"] == cls) & (pool["score_stratum"] == st)]
            ho_c = cell[cell["split"] == "heldout"]
            tr_c = cell[cell["split"] == "train"]
            ho_take = ho_c.iloc[rng.permutation(len(ho_c))[:PER_CELL]]
            need = PER_CELL - len(ho_take)
            tr_take = tr_c.iloc[rng.permutation(len(tr_c))[:max(need, 0)]]
            take = pd.concat([ho_take, tr_take])
            n_corpus = int(c_cells.get((cls, st), 0))
            take = take.assign(weight=n_corpus / len(take) if len(take) else np.nan)
            picks.append(take)
            cells.append({
                "drug_class": cls, "score_stratum": st,
                "pool_heldout": len(ho_c), "pool_train": len(tr_c),
                "sampled": len(take), "sampled_heldout": len(ho_take),
                "sampled_train": len(tr_take), "shortfall": PER_CELL - len(take),
                "corpus_n": n_corpus,
                "weight": n_corpus / len(take) if len(take) else np.nan,
                "llm_pos_in_sample": int(take["label"].sum()),
            })

    sample = pd.concat(picks, ignore_index=True)
    sample = sample.iloc[np.random.default_rng(SEED).permutation(len(sample))]
    sample = sample.reset_index(drop=True)
    sample["item_id"] = np.arange(1, len(sample) + 1)
    sample = sample.rename(columns={"label": "llm_label"})[COLUMNS]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    for p in (OUT_DIR / "sample.parquet", OUT_DIR / "sample.csv"):
        assert_ignored(p)
    sample.to_parquet(OUT_DIR / "sample.parquet", index=False)
    sample.to_csv(OUT_DIR / "sample.csv", index=False, encoding="utf-8")

    cells = pd.DataFrame(cells)
    cells.to_csv(RES_DIR / "sample_cells.csv", index=False)

    pd.set_option("display.width", 160)
    print(cells.to_string(index=False))
    print(f"\nSampled {len(sample):,} sentences; from training split: "
          f"{(sample['split'] == 'train').sum()}; total shortfall: {cells['shortfall'].sum()}")


if __name__ == "__main__":
    main()
