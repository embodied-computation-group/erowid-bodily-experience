"""Merge human ratings with the validation sample and compute agreement metrics.

Stage 1 (always): human-human agreement, disagreement list, adjudication template.
Stage 2 (when an adjudicated file exists): human vs LLM label, human vs
classifier at threshold 0.75 (raw and prevalence-weighted, all items and
held-out only), with 95% bootstrap CIs (stratified by sampling cell).
Body-boundary flag rates and overlap with the classifier in both stages.

Run from the repo root:
    .venv/Scripts/python.exe src/analysis/revision/human_validation/merge_ratings.py
    .venv/Scripts/python.exe src/analysis/revision/human_validation/merge_ratings.py \
        --ratings data/processed/human_validation/ratings_AB.csv data/processed/human_validation/ratings_CD.csv \
        --adjudicated data/processed/human_validation/adjudicated.csv

Defaults: ratings = data/processed/human_validation/ratings_*.csv;
adjudicated = data/processed/human_validation/adjudicated.csv if present.

The adjudicated file is the filled-in adjudicated_template.csv: one row per
item_id with `human_label` in {0, 1} (blank or U = excluded) and optionally
`body_boundary_final` in {0, 1}.

Drug class.  The sample was stratified (2026-10-08) by the drug class then in
force; that stored class is kept as `staged_drug_class` and,
with score_stratum, still defines the sampling cells used for the design
weights and the stratified bootstrap.  Per-class reporting regroups items by
the CURRENT report-level class (pipeline_config.apply_report_classes, joined on
exp_id): a domain estimate within the original design.  Items whose report is
now "Excluded" are dropped from every group, "Overall" included; they keep
their cell for the weights, so each remaining item keeps its design weight.
`class_regrouping.csv` cross-tabulates staged against current class.

Writes text-bearing files to data/processed/human_validation/analysis/
(disagreements.csv, adjudicated_template.csv, merged_ratings.csv) and every
text-free table to both that folder and results/revision/human_validation/tables/.
Rater notes are free text and are kept out of results/.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

_root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_root))

from src.core.style import DRUG_CLASS_ORDER_ALL  # noqa: E402
from src.pipeline.pipeline_config import (  # noqa: E402
    CLASSIFICATION_THRESHOLD,
    EXCLUDED_CLASS,
    apply_report_classes,
)

HV_DIR = _root / "data" / "processed" / "human_validation"
SEED = 42
N_BOOT = 2000


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def assert_ignored(path: Path) -> None:
    if subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=_root).returncode != 0:
        raise SystemExit(f"Refusing to write text to a non-ignored path: {path}")


def rater_name(path: Path) -> str:
    m = re.match(r"ratings_(.+)\.csv$", path.name)
    return m.group(1) if m else path.stem


def load_ratings(paths: list[Path]) -> dict[str, pd.DataFrame]:
    out = {}
    for p in paths:
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        df["item_id"] = df["item_id"].astype(int)
        df["decision"] = df["decision"].str.strip().str.upper()
        df["body_boundary_flag"] = (df.get("body_boundary_flag", "0").astype(str).str.strip() == "1").astype(int)
        df = df.drop_duplicates("item_id", keep="last").set_index("item_id")
        name = rater_name(p)
        if name in out:
            raise SystemExit(f"Duplicate rater name {name}")
        out[name] = df
    return out


def safe_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return np.nan
    if len(np.unique(np.concatenate([a, b]))) < 2:
        return np.nan  # undefined when only one category is used
    return float(cohen_kappa_score(a, b))


def to_binary(dec: pd.Series, u_as: str) -> pd.Series:
    """Map decisions to 0/1; U -> NaN (u_as='missing') or 0 (u_as='zero'). Blank -> NaN."""
    m = {"1": 1.0, "0": 0.0, "U": np.nan if u_as == "missing" else 0.0}
    return dec.map(m)


def prf(y_true, y_pred, w=None) -> tuple[float, float, float, float]:
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    w = np.ones(len(y_true)) if w is None else np.asarray(w, float)
    tp = w[y_true & y_pred].sum()
    fp = w[~y_true & y_pred].sum()
    fn = w[y_true & ~y_pred].sum()
    tot = w.sum()
    prec = tp / (tp + fp) if tp + fp > 0 else np.nan
    rec = tp / (tp + fn) if tp + fn > 0 else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else np.nan
    acc = w[y_true == y_pred].sum() / tot if tot > 0 else np.nan
    return prec, rec, f1, acc


def weighted_kappa_agree(a, b, w=None) -> tuple[float, float]:
    """Cohen's kappa and agreement for binary vectors, optionally weighted by w."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    w = np.ones(len(a)) if w is None else np.asarray(w, float)
    tot = w.sum()
    if tot == 0:
        return np.nan, np.nan
    po = w[a == b].sum() / tot
    pa1, pb1 = w[a == 1].sum() / tot, w[b == 1].sum() / tot
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    k = (po - pe) / (1 - pe) if pe < 1 else np.nan
    return k, po


def strat_boot_idx(cells: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Resample row positions with replacement within each sampling cell."""
    idx = []
    for c in np.unique(cells):
        pos = np.flatnonzero(cells == c)
        idx.append(rng.choice(pos, size=len(pos), replace=True))
    return np.concatenate(idx)


def boot_ci(df: pd.DataFrame, fn, n_boot: int, rng) -> list[tuple[float, float]]:
    """95% percentile CIs for each output of fn(df), stratified by df['cell']."""
    cells = df["cell"].values
    reps = []
    for _ in range(n_boot):
        reps.append(fn(df.iloc[strat_boot_idx(cells, rng)]))
    reps = np.array(reps, dtype=float)
    return [(np.nanpercentile(reps[:, j], 2.5), np.nanpercentile(reps[:, j], 97.5))
            for j in range(reps.shape[1])]


def groups(df: pd.DataFrame):
    """Reporting groups by CURRENT class; items of Excluded reports are in none."""
    df = df[df["drug_class"] != EXCLUDED_CLASS]
    yield "Overall", df
    for cls in DRUG_CLASS_ORDER_ALL:
        sub = df[df["drug_class"] == cls]
        if len(sub):
            yield cls, sub


# ---------------------------------------------------------------------------
# stage 1: human-human
# ---------------------------------------------------------------------------

def human_agreement(merged: pd.DataFrame, raters: list[str]) -> pd.DataFrame:
    rows = []
    for r1, r2 in combinations(raters, 2):
        for u_as in ("missing", "zero"):
            a_all = to_binary(merged[f"dec_{r1}"], u_as)
            b_all = to_binary(merged[f"dec_{r2}"], u_as)
            for name, sub in groups(merged):
                a, b = a_all.loc[sub.index], b_all.loc[sub.index]
                ok = a.notna() & b.notna()
                a, b = a[ok].astype(int), b[ok].astype(int)
                rows.append({
                    "rater_a": r1, "rater_b": r2, "u_treated_as": u_as, "group": name,
                    "n": int(ok.sum()),
                    "pct_agreement": float((a == b).mean() * 100) if len(a) else np.nan,
                    "cohen_kappa": safe_kappa(a, b),
                    "a_pos_rate": float(a.mean()) if len(a) else np.nan,
                    "b_pos_rate": float(b.mean()) if len(b) else np.nan,
                })
    return pd.DataFrame(rows)


def decision_counts(merged: pd.DataFrame, raters: list[str]) -> pd.DataFrame:
    rows = []
    for r in raters:
        vc = merged[f"dec_{r}"].replace("", "missing").value_counts()
        rows.append({"rater": r, **{k: int(vc.get(k, 0)) for k in ("1", "0", "U", "missing")},
                     "body_boundary_flags": int(merged[f"bb_{r}"].sum())})
    return pd.DataFrame(rows)


def build_disagreements(merged: pd.DataFrame, raters: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    decs = merged[[f"dec_{r}" for r in raters]]
    binary = decs.isin(["0", "1"]).all(axis=1)
    same = decs.nunique(axis=1) == 1
    consensus = binary & same
    bbs = merged[[f"bb_{r}" for r in raters]]
    bb_same = bbs.nunique(axis=1) == 1

    dis = merged[~consensus | ~bb_same].copy()
    dis["reason"] = np.where(~consensus[dis.index], "decision", "body_boundary_flag_only")
    cols = ["item_id", "sentence", "reason"]
    for r in raters:
        cols += [f"dec_{r}", f"bb_{r}", f"note_{r}"]
    dis = dis[cols].assign(human_label="", body_boundary_final="", adjudicator_note="")

    tmpl = merged[["item_id"]].copy()
    tmpl["human_label"] = np.where(consensus, decs.iloc[:, 0], "")
    tmpl["body_boundary_final"] = np.where(bb_same, bbs.iloc[:, 0].astype(str), "")
    tmpl["source"] = np.where(consensus & bb_same, "consensus",
                              np.where(consensus, "consensus_label_flag_disputed", "needs_adjudication"))
    tmpl["adjudicator_note"] = ""
    return dis, tmpl


# ---------------------------------------------------------------------------
# stage 2: against LLM and classifier
# ---------------------------------------------------------------------------

def vs_llm(df: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for name, sub in groups(df):
        for weighted in (False, True):
            def fn(d, weighted=weighted):
                k, po = weighted_kappa_agree(d["human_label"], d["llm_label"],
                                             d["w_use"] if weighted else None)
                return [k, po]
            est = fn(sub)
            ci = boot_ci(sub, fn, N_BOOT, rng)
            rows.append({"group": name, "weighted": weighted, "n": len(sub),
                         "kappa": est[0], "kappa_lo": ci[0][0], "kappa_hi": ci[0][1],
                         "agreement": est[1], "agreement_lo": ci[1][0], "agreement_hi": ci[1][1],
                         "human_pos_rate": sub["human_label"].mean(),
                         "llm_pos_rate": sub["llm_label"].mean()})
    return pd.DataFrame(rows)


def vs_classifier(df: pd.DataFrame, rng, subset: str) -> pd.DataFrame:
    rows = []
    for name, sub in groups(df):
        for weighted in (False, True):
            def fn(d, weighted=weighted):
                return list(prf(d["human_label"] == 1, d["clf_pred"],
                                d["w_use"] if weighted else None))
            est = fn(sub)
            ci = boot_ci(sub, fn, N_BOOT, rng)
            row = {"subset": subset, "group": name, "weighted": weighted, "n": len(sub),
                   "human_pos": int(sub["human_label"].sum()), "clf_pos": int(sub["clf_pred"].sum())}
            for j, m in enumerate(("precision", "recall", "f1", "accuracy")):
                row[m], row[f"{m}_lo"], row[f"{m}_hi"] = est[j], ci[j][0], ci[j][1]
            rows.append(row)
    return pd.DataFrame(rows)


def flag_tables(df: pd.DataFrame, flag_col: str, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rate_rows, overlap_rows = [], []
    for name, sub in groups(df):
        s = sub[sub[flag_col].notna()]
        f = s[flag_col].astype(int) == 1
        rate_rows.append({"flag_source": label, "group": name, "n": len(s), "n_flagged": int(f.sum()),
                          "flag_rate": float(f.mean()) if len(s) else np.nan,
                          "flag_rate_weighted": float((s["weight"] * f).sum() / s["weight"].sum()) if len(s) else np.nan})
        for fv in (1, 0):
            g = s[f == bool(fv)]
            overlap_rows.append({"flag_source": label, "group": name, "flag": fv, "n": len(g),
                                 "clf_pos": int(g["clf_pred"].sum()),
                                 "clf_pos_rate": float(g["clf_pred"].mean()) if len(g) else np.nan,
                                 "llm_pos_rate": float(g["llm_label"].mean()) if len(g) else np.nan})
    return pd.DataFrame(rate_rows), pd.DataFrame(overlap_rows)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    global N_BOOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ratings", nargs="*", type=Path, default=None)
    ap.add_argument("--adjudicated", type=Path, default=HV_DIR / "adjudicated.csv")
    ap.add_argument("--sample", type=Path, default=HV_DIR / "sample.parquet")
    ap.add_argument("--data-out", type=Path, default=HV_DIR / "analysis")
    ap.add_argument("--results-out", type=Path,
                    default=_root / "results" / "revision" / "human_validation" / "tables")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    N_BOOT = args.n_boot

    paths = args.ratings if args.ratings else sorted(HV_DIR.glob("ratings_*.csv"))
    if not paths:
        raise SystemExit("No ratings_*.csv files found.")
    ratings = load_ratings(paths)
    raters = list(ratings)
    print(f"Raters: {', '.join(raters)}")

    sample = pd.read_parquet(args.sample).sort_values("item_id").reset_index(drop=True)
    # Sampling cells = staging-time class x score stratum (design; unchanged).
    sample["cell"] = sample["drug_class"] + "|" + sample["score_stratum"]
    sample = sample.rename(columns={"drug_class": "staged_drug_class"})
    # Reporting class = current report-level class (domain estimation).
    sample = apply_report_classes(sample, drop_excluded=False)
    regroup = pd.crosstab(sample["staged_drug_class"], sample["drug_class"],
                          margins=True, margins_name="Total")
    n_excl = int((sample["drug_class"] == EXCLUDED_CLASS).sum())
    n_moved = int(((sample["staged_drug_class"] != sample["drug_class"])
                   & (sample["drug_class"] != EXCLUDED_CLASS)).sum())
    print(f"Items regrouped to another class: {n_moved}; items of Excluded reports "
          f"dropped from every group (Overall included): {n_excl} of {len(sample):,}")
    sample["clf_pred"] = sample["interoceptive_prob"] >= CLASSIFICATION_THRESHOLD
    merged = sample.copy()
    for r, df in ratings.items():
        unknown = set(df.index) - set(sample["item_id"])
        if unknown:
            print(f"  warning: {r} has {len(unknown)} item_ids not in the sample; ignored")
        df = df.reindex(merged["item_id"])
        merged[f"dec_{r}"] = df["decision"].fillna("").values
        merged[f"bb_{r}"] = df["body_boundary_flag"].fillna(0).astype(int).values
        merged[f"note_{r}"] = df["note"].fillna("").values if "note" in df else ""
    merged.index = merged["item_id"].values

    args.data_out.mkdir(parents=True, exist_ok=True)
    args.results_out.mkdir(parents=True, exist_ok=True)
    for p in (args.data_out / "x.csv",):
        assert_ignored(p)

    tables: dict[str, pd.DataFrame] = {}
    tables["class_regrouping"] = regroup.rename_axis(index="staged_drug_class",
                                                     columns=None).reset_index()
    tables["decision_counts"] = decision_counts(merged, raters)
    print(tables["decision_counts"].to_string(index=False))

    if len(raters) >= 2:
        tables["human_human_agreement"] = human_agreement(merged, raters)
        dis, tmpl = build_disagreements(merged, raters)
        dis.to_csv(args.data_out / "disagreements.csv", index=False, encoding="utf-8")
        tmpl.to_csv(args.data_out / "adjudicated_template.csv", index=False, encoding="utf-8")
        print(f"Disagreements for adjudication: {(dis['reason'] == 'decision').sum()} on the decision, "
              f"{(dis['reason'] != 'decision').sum()} on the flag only")
        hh = tables["human_human_agreement"]
        print(hh[hh["group"] == "Overall"].to_string(index=False))
    else:
        print("Only one rater: skipping human-human agreement.")

    # body-boundary flag: any rater
    merged["bb_any"] = merged[[f"bb_{r}" for r in raters]].max(axis=1)
    rate, overlap = flag_tables(merged, "bb_any", "any_rater")
    tables["body_boundary_rate"], tables["body_boundary_overlap"] = rate, overlap

    # stage 2
    if args.adjudicated.exists():
        adj = pd.read_csv(args.adjudicated, dtype=str, keep_default_na=False)
        adj["item_id"] = adj["item_id"].astype(int)
        adj = adj.set_index("item_id").reindex(merged["item_id"])
        hl = adj["human_label"].fillna("").str.strip().str.upper()
        merged["human_label"] = hl.map({"1": 1, "0": 0}).values
        if "body_boundary_final" in adj:
            merged["bb_final"] = pd.to_numeric(adj["body_boundary_final"], errors="coerce").values
        n_missing = merged["human_label"].isna().sum()
        print(f"\nAdjudicated: {merged['human_label'].notna().sum()} items with a 0/1 label "
              f"({n_missing} blank/U excluded)")

        d = merged[merged["human_label"].notna()].copy()
        d["human_label"] = d["human_label"].astype(int)
        rng = np.random.default_rng(SEED)
        # Weights are computed over ALL analysed items of a cell, Excluded-report
        # items included, and groups() drops those items afterwards, so every
        # remaining item keeps its design weight (domain estimation).
        # Prevalence weights = corpus_n(cell) / items analysed in the cell, so
        # items dropped as blank/U do not shrink a cell's share of the corpus.
        corpus_n = sample.groupby("cell")["weight"].first() * sample.groupby("cell").size()
        d["w_use"] = d["cell"].map(corpus_n / d.groupby("cell").size())
        tables["human_vs_llm"] = vs_llm(d, rng)

        all_items = vs_classifier(d, rng, "all")
        ho = d[d["split"] == "heldout"].copy()
        # held-out weights: corpus_n / number of held-out items in the cell
        ho["w_use"] = ho["cell"].map(corpus_n / ho.groupby("cell").size())
        heldout = vs_classifier(ho, rng, "heldout")
        tables["human_vs_classifier"] = pd.concat([all_items, heldout], ignore_index=True)

        if "bb_final" in merged:
            r2, o2 = flag_tables(merged, "bb_final", "adjudicated")
            tables["body_boundary_rate"] = pd.concat([tables["body_boundary_rate"], r2], ignore_index=True)
            tables["body_boundary_overlap"] = pd.concat([tables["body_boundary_overlap"], o2], ignore_index=True)

        pd.set_option("display.width", 200)
        print(tables["human_vs_llm"][tables["human_vs_llm"]["group"] == "Overall"].round(3).to_string(index=False))
        hc = tables["human_vs_classifier"]
        print(hc[hc["group"] == "Overall"][["subset", "weighted", "n", "precision", "precision_lo", "precision_hi",
                                            "recall", "recall_lo", "recall_hi", "f1", "f1_lo", "f1_hi"]]
              .round(3).to_string(index=False))
    else:
        print(f"\nNo adjudicated file at {args.adjudicated}; stage 2 skipped. "
              "Fill analysis/adjudicated_template.csv and save it as adjudicated.csv.")

    # merged file (text-bearing) for the data folder only
    assert_ignored(args.data_out / "merged_ratings.csv")
    merged.drop(columns=["cell"]).to_csv(args.data_out / "merged_ratings.csv", index=False, encoding="utf-8")

    for name, t in tables.items():
        assert "sentence" not in t.columns and not any(c.startswith("note_") for c in t.columns)
        t.to_csv(args.data_out / f"{name}.csv", index=False)
        t.to_csv(args.results_out / f"{name}.csv", index=False)
    print(f"\nTables: {', '.join(tables)}\n  -> {args.data_out}\n  -> {args.results_out}")


if __name__ == "__main__":
    main()
